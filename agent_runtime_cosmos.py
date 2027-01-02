#!/usr/bin/env python3
"""
SO-101 Agent Runtime (Cosmos3-Edge): audio (Vosk) -> instruction router ->
policy backend -> arm, with full per-chunk Splunk telemetry.

This is the Cosmos3-Edge sibling of agent_runtime.py — identical audio,
router, arm and telemetry layers; only the learned-policy backend differs.
Kept as a separate script so the GR00T runtime stays untouched.

Architecture (v1 core — option B):
  - Audio thread: Vosk wake-word listener; emits audio_event telemetry; on
    wake+instruction, stamps a trigger_id and dispatches to the router.
  - Instruction router: maps instruction text to a policy backend.
      * ScriptedPolicy — hardcoded choreography (e.g. "wave"); handles its
        keywords first, everything else falls through to the learned policy.
      * Cosmos3EdgePolicyBackend — loads a LeRobot-format Cosmos3-Edge
        policy checkpoint (optional; enabled with --policy-path).
  - Arm layer: SO101Follower with clamped smooth interpolation.
  - Telemetry: per-chunk policy_step while the policy drives the arm, audio_event
    on wake/instruction, system_stats heartbeat 0.5s. All events carry trigger_id
    when part of a voice chain.

Usage:
  env -u PYTHONPATH SPLUNK_HEC_TOKEN=<token> \
    /home/vlad/miniconda3/envs/lerobot/bin/python agent_runtime_cosmos.py --dry-run
  ... --test-instruction "wave"      # inject an instruction without audio
  ... --policy-path /path/to/cosmos3_edge_so101_ckpt   # enable the Cosmos backend
  ... --policy-path <ckpt> --enable-chunk-exec --exec-chunks 2 \
        [--dry-run]                  # policy drives the arm (dry-run prints only)
  ... --policy-path <ckpt> --warmup  # pay the ~36s JIT cost at startup
        # chunk-exec guard: --max-step-delta 25 (default) halts a step whose
        # commanded pose jumps any joint further than that from its state
  ... --events-endpoint http://127.0.0.1:8765/event   # mirror events to the page
  ... # then say "follow my hand"   # hand teleop: hand_tracker.py runs on the
        # tracking machine (AGX Orin) and streams HandState over UDP;
        # --hand-source sim --dry-run exercises the mode with no tracker

Control words (before any backend): 'stop'/'freeze'/'halt' cancels in-flight
policy execution; 'home'/'rest'/'sleep' also returns the arm to its rest pose.
They work mid-execution too (polled from the audio thread). 'follow my hand'
(and friends) enters hand-following teleop mode; a stop/sleep word ends it
and the arm goes back to sleep (rest pose, gripper position preserved).

SAFETY: an untrained checkpoint produces garbage motion — keep --exec-chunks
small on first live runs. The robot config's max_relative_target=10 limits
per-tick velocity; torque drops on disconnect.

Note: --policy-path must be a LeRobot-format checkpoint of type
cosmos3_edge. The official lerobot/Cosmos3-Edge base qualifies: it loads
with its action head and returns valid 6-dim actions (proven on the Orin,
2026-12-01) — but those actions are untrained for SO-101 tasks until the
base is fine-tuned on SO-101 data, so expect garbage motion from it.
The local Cosmos3-Edge-Policy-SO101-init copy does NOT work here: it is a
different lineage (type 'cosmos3', cosmos-framework schema) and does not
load through LeRobot's cosmos3_edge class. The raw nvidia/Cosmos3-Edge
weights are not in LeRobot format at all.
"""

import argparse
import dataclasses
import json
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

logging.getLogger("lerobot").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from lerobot_splunk import (  # noqa: E402
    SplunkHECSender,
    TelemetryEvent,
    RobotObservation,
    JetsonSystemStats,
    AudioEvent,
    PolicyStepStats,
)
from camera_utils import resolve_camera, open_camera, crop_frame  # noqa: E402
from hand_source import SimHandSource, UdpHandSource  # noqa: E402
from teleop_mode import HandTeleopController, TeleopConfig  # noqa: E402

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

# Hardware normalization range (use_degrees=False -> RANGE_M100_100 body, 0..100 gripper)
SAFE_RANGES = {
    "shoulder_pan":  (-100.0, 100.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex":    (-100.0, 100.0),
    "wrist_flex":    (-100.0, 100.0),
    "wrist_roll":    (-100.0, 100.0),
    "gripper":       (0.0,    100.0),
}


def clamp_pose(pose: dict) -> dict:
    out = {}
    for motor, val in pose.items():
        lo, hi = SAFE_RANGES.get(motor, (-100.0, 100.0))
        out[motor] = max(lo, min(hi, float(val)))
    return out


def step_violations(commanded: dict, current: dict, max_delta: float) -> dict:
    """Per-joint delta check of a commanded pose against the current state.

    Returns {joint: {commanded, current, delta}} for every joint whose
    absolute delta exceeds max_delta (.pos units: -100..100 body, 0..100
    gripper). Joints missing from either dict are skipped. Pure function —
    this is the chunk-exec safety guard's decision logic."""
    out = {}
    for joint, target in commanded.items():
        if joint not in current:
            continue
        delta = abs(float(target) - float(current[joint]))
        if delta > max_delta:
            out[joint] = {"commanded": round(float(target), 3),
                          "current": round(float(current[joint]), 3),
                          "delta": round(delta, 3)}
    return out


# Mid-execution control words (exact match on the lowercased instruction).
STOP_WORDS = {"stop", "freeze", "halt", "stop moving"}
HOME_WORDS = {"home", "rest", "go home", "sleep", "go to sleep"}

# Enter hand-following teleop mode (hand_source.py + teleop_mode.py).
# The hand itself is tracked wherever the camera/models live (e.g. the
# AGX Orin running hand_tracker.py) and streamed in as HandState UDP;
# --hand-source sim exercises the whole mode with a scripted hand.
TELEOP_WORDS = {"follow my hand", "follow me", "teleop", "hand control",
                "mirror my hand", "track my hand"}

# Wake: look-up pose + face-find, then wait for a command. A bare wake
# word ('hey max' with nothing after it) lands here too.
WAKE_WORDS = {"wake", "wake up", "look at me", "look for me", "find me",
              "are you there"}


def _post_event(url: str, payload: dict):
    """Fire-and-forget event mirror for the camera page (never raises)."""
    try:
        import requests
        requests.post(url, json=payload, timeout=0.5)
    except Exception:
        pass


# ── Arm ──────────────────────────────────────────────────────────────────
class ArmController:
    """Smooth interpolated control of the SO101 follower."""

    def __init__(self, robot, rate_hz: float = 30.0):
        self.robot = robot
        self.rate = rate_hz
        self.current: dict | None = None

    def read(self) -> dict:
        obs = self.robot.get_observation()
        pose = {m: float(obs[f"{m}.pos"]) for m in MOTOR_NAMES if f"{m}.pos" in obs}
        self.current = pose
        return pose

    def send(self, pose: dict):
        pose = clamp_pose(pose)
        self.current = pose
        self.robot.send_action({f"{m}.pos": v for m, v in pose.items()})

    def move_to(self, target: dict, duration_s: float,
                settle_timeout_s: float = 2.5):
        if self.robot is None or self.current is None:
            return
        start = dict(self.current)
        steps = max(1, int(duration_s * self.rate))
        for i in range(1, steps + 1):
            a = i / steps
            pose = {m: start[m] + (target.get(m, start[m]) - start[m]) * a
                    for m in MOTOR_NAMES if m in start}
            self.send(pose)
            time.sleep(1.0 / self.rate)
        # Settle: big travels lag the interpolation (rig: wrist_flex
        # 72.9 -> -60 reached only -13.8 in 1.5s, then face-find froze
        # the lagged pose as its base). Hold the target until the arm
        # actually arrives or the timeout passes.
        full_target = {m: target.get(m, start[m])
                       for m in MOTOR_NAMES if m in start}
        deadline = time.monotonic() + settle_timeout_s
        while time.monotonic() < deadline:
            cur = self.read()
            err = max((abs(cur[m] - full_target[m]) for m in full_target
                       if m in cur), default=0.0)
            if err <= 3.0:
                break
            self.send(full_target)
            time.sleep(0.05)

    def wave(self, base_pose: dict, amplitude: float = 18.0,
             cycles: float = 3.0, freq_hz: float = 2.2):
        """Claw wave: gripper opens, wrist_roll oscillates (sign-agnostic)."""
        if self.robot is None:
            return
        duration = cycles / freq_hz
        steps = max(1, int(duration * self.rate))
        roll_amp = max(amplitude, 18.0)
        grip_open = min(100.0, base_pose.get("gripper", 0.0) + 45.0)
        for i in range(steps):
            t = i / self.rate
            phase = 2 * math.pi * freq_hz * t
            envelope = min(1.0, t / 0.4, (duration - t) / 0.4)
            pose = dict(base_pose)
            grip_env = min(1.0, t / 0.4, max(0.0, (duration - t)) / 0.4)
            pose["gripper"] = base_pose.get("gripper", 0.0) + \
                (grip_open - base_pose.get("gripper", 0.0)) * grip_env
            pose["wrist_roll"] = base_pose.get("wrist_roll", 0.0) + \
                roll_amp * envelope * math.sin(phase)
            self.send(pose)
            time.sleep(1.0 / self.rate)
        self.move_to(base_pose, duration_s=0.4)


# ── Policy backends ──────────────────────────────────────────────────────
@dataclass
class PolicyResult:
    action_vector: list          # commanded values (post-processed)
    raw_action: list             # policy output before post-processing
    backend: str
    chunk_index: int
    chunk_step: int


class ScriptedPolicy:
    """Hardcoded choreography. The only backend that drives the SO101 before
    a fine-tuned checkpoint exists."""

    name = "scripted"

    def __init__(self, arm: ArmController | None, look_up_pose: dict | None):
        self.arm = arm
        self.base_pose = look_up_pose or {m: 0.0 for m in MOTOR_NAMES}
        self.chunk_index = 0

    def handles(self, instruction: str) -> bool:
        words = instruction.strip().lower().split()
        return ("wave" in words or "hello" in words
                or instruction.strip().lower() in ("say hi", "hi"))

    def select_action(self, instruction: str,
                      base_pose: dict | None = None) -> PolicyResult:
        """Executes the full scripted gesture, returns its final pose as the
        'action' (this backend drives the arm directly, chunk = gesture).
        base_pose overrides the stored pose (e.g. the face-centred pose
        after wake-up, so the wave happens where the arm is looking)."""
        self.chunk_index += 1
        pose = base_pose or self.base_pose
        if self.arm is not None and pose:
            self.arm.wave(pose)
        return PolicyResult(
            action_vector=[pose.get(m, 0.0) for m in MOTOR_NAMES],
            raw_action=[],
            backend=self.name,
            chunk_index=self.chunk_index,
            chunk_step=0,
        )


class Cosmos3EdgePolicyBackend:
    """Cosmos3-Edge policy checkpoint (LeRobot format) driving the SO101.

    Requires --policy-path pointing at a LeRobot-format checkpoint of type
    cosmos3_edge: the official lerobot/Cosmos3-Edge base (loads and infers,
    but its actions are untrained for SO-101 until fine-tuned), or a
    checkpoint fine-tuned from it on SO-101 data. The local
    Cosmos3-Edge-Policy-SO101-init copy is a cosmos-framework lineage
    (type 'cosmos3') and does not load through this class.
    """

    name = "cosmos3_edge"

    def __init__(self, checkpoint: str, device: str = "cuda",
                 camera_indices: dict | None = None, logger=print,
                 capture_size: tuple | None = None, policy_fps: float = 30.0):
        import torch  # noqa: F401
        self.checkpoint = checkpoint
        self.device = device
        self.logger = logger
        self.policy_fps = policy_fps
        self.camera_indices = {
            name: resolve_camera(spec)
            for name, spec in (camera_indices
                               or {"top": "top", "wrist": "wrist"}).items()
        }
        # None -> derived from the checkpoint's own image config in _load
        # (configure, never hardcode); falls back to (640, 360).
        self.capture_size = capture_size
        self.policy = None
        self.pre = None
        self.post = None
        self.captures = {}
        self.chunk_index = 0
        self.chunk_size = 1
        self._queue_step = 0

    def _load(self):
        import torch
        import cv2
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.configs.types import FeatureType, PolicyFeature

        cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
        cfg.device = self.device
        if getattr(cfg, "base_model_path", None) and \
                not Path(str(cfg.base_model_path)).is_dir():
            self.logger("checkpoint references a missing base model path — "
                        "set policy.base_model_path to the local Cosmos3-Edge snapshot")
            raise FileNotFoundError(cfg.base_model_path)

        # The official base ships without fps and camera features (they are
        # dataset-defined at fine-tune time). A standalone runtime must apply
        # the SO101 contract itself: --policy-fps, capture size (from the ckpt
        # config when present, else the Cosmos3 640x360 fallback), 6-dim
        # state/action per MOTOR_NAMES.
        if getattr(cfg, "fps", None) is None:
            cfg.fps = self.policy_fps
            self.logger(f"checkpoint has no fps — using {cfg.fps}")
        size = self.capture_size or self._capture_size_from_cfg(cfg)
        if not getattr(cfg, "input_features", None):
            h, w = size[1], size[0]
            cams = [n for n in self.camera_indices]
            cfg.input_features = {
                **{f"observation.images.{n}":
                   PolicyFeature(FeatureType.VISUAL, (3, h, w)) for n in cams},
                "observation.state": PolicyFeature(FeatureType.STATE,
                                                   (len(MOTOR_NAMES),)),
            }
            cfg.output_features = {"action": PolicyFeature(
                FeatureType.ACTION, (len(MOTOR_NAMES),))}
            self.logger(f"contract set: cameras {cams} @ {w}x{h}, "
                        f"state/action dim {len(MOTOR_NAMES)}")

        # NOTE: make_policy(cfg) cannot be used here — with neither ds_meta
        # nor env_cfg it raises ValueError at the factory guard. Mirror its
        # pretrained branch instead: build via the policy class's
        # from_pretrained with the (possibly augmented) config.
        policy_cls = get_policy_class(cfg.type)
        self.policy = policy_cls.from_pretrained(
            pretrained_name_or_path=self.checkpoint, config=cfg,
            revision=getattr(cfg, "pretrained_revision", None))
        self.policy.to(self.device)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=self.checkpoint)
        # The serialized preprocessor steps carry the checkpoint-at-save-time
        # values; base checkpoints (no dataset) serialize them empty/None.
        # Patch every step to the runtime contract.
        tok_dir = Path(self.checkpoint) / "tokenizer"
        for step in self.pre.steps:
            s = step[1] if isinstance(step, tuple) else step
            if hasattr(s, "camera_keys"):
                s.camera_keys = [f"observation.images.{n}" for n in self.camera_indices]
                s.view_size = (size[1], size[0])
            if getattr(s, "fps", None) is None:
                s.fps = float(cfg.fps)
            if getattr(s, "chunk_size", None) is None:
                s.chunk_size = int(getattr(cfg, "chunk_size", 1) or 1)
            if getattr(s, "tokenizer_name", None) is None and tok_dir.is_dir():
                s.tokenizer_name = str(tok_dir)

        if self.capture_size is None:
            self.capture_size = self._capture_size_from_cfg(cfg)
            self.logger(f"capture size from checkpoint config: "
                        f"{self.capture_size[0]}x{self.capture_size[1]}")
        self.chunk_size = int(getattr(self.policy.config, "chunk_size", 1) or 1)

        self._open_cameras(cv2)

    @staticmethod
    def _capture_size_from_cfg(cfg):
        """Derive the camera capture size from the checkpoint's own image
        feature config (configure, never hardcode). Falls back to (640, 360)."""
        for attr in ("input_features", "image_features"):
            feats = getattr(cfg, attr, None) or {}
            for key, feat in feats.items():
                if "images" in str(key):
                    shape = getattr(feat, "shape", None)
                    if shape and len(shape) == 3:
                        return (int(shape[2]), int(shape[1]))  # (w, h)
        return (640, 360)

    def _open_cameras(self, cv2):
        """Open + probe every camera (shared logic lives in camera_utils).

        Roles may resolve to the SAME physical device (e.g. a one-camera rig
        or a dead second camera) — V4L2 rejects a second consumer, so open
        one capture per unique device and share it across roles."""
        self._crop = {}
        self._cap_by_dev: dict[str, object] = {}
        self._role_dev: dict[str, str] = {}
        for name, dev in self.camera_indices.items():
            if dev not in self._cap_by_dev:
                cap, crop = open_camera(dev, self.capture_size,
                                        logger=self.logger)
                self._cap_by_dev[dev] = (cap, crop)
            self._role_dev[name] = dev
            self._crop[name] = self._cap_by_dev[dev][1]
        self.captures = {dev: cap for dev, (cap, _) in self._cap_by_dev.items()}

    def handles(self, instruction: str) -> bool:
        # Cosmos handles any instruction it was trained on. Scripted keywords
        # stay with ScriptedPolicy. (The GR00T original gated this on the
        # policy already being loaded, but loading is lazy — so it could
        # never claim a first instruction. Here, being configured is enough;
        # the checkpoint loads on first select_action.)
        return instruction.strip().lower() not in (
            "wave", "wave back", "say hi", "hello")

    def select_action(self, instruction: str) -> PolicyResult:
        import torch
        if self.policy is None:
            self._load()
        # Observation from live cameras + current joint state. One physical
        # read per unique device per step; roles sharing a device reuse it.
        batch = {"task": [instruction.strip()]}
        import cv2
        frames = {}
        for dev, (cap, crop) in self._cap_by_dev.items():
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"camera {dev} returned no frame")
            frames[dev] = crop_frame(frame, crop)
        for name, dev in self._role_dev.items():
            rgb = cv2.cvtColor(frames[dev], cv2.COLOR_BGR2RGB)
            batch[f"observation.images.{name}"] = \
                torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0)
        # joints fed by the runtime via set_state() — [B, state_dim] (2-dim),
        # matching the video tensors' [B, C, H, W] batch dim
        batch["observation.state"] = torch.tensor(
            np.asarray(self._state, dtype=np.float32)).unsqueeze(0)

        t0 = time.time()
        proc = self.pre(batch)
        out = self.policy.select_action(proc)
        act = self.post(out)
        latency_ms = (time.time() - t0) * 1000.0

        if not torch.is_tensor(act):
            act = next(iter(act.values()))
        raw = np.asarray(act.cpu()).squeeze().astype(np.float32).reshape(-1)
        self._queue_step = (self._queue_step + 1) % getattr(self.policy.config, "chunk_size", 1)
        return PolicyResult(
            action_vector=raw[:6].tolist(),
            raw_action=raw.tolist(),
            backend=self.name,
            chunk_index=self.chunk_index,
            chunk_step=self._queue_step,
        )

    _state = [0.0] * 6

    def set_state(self, joints: dict):
        self._state = [float(joints.get(m, 0.0)) for m in MOTOR_NAMES]

    def reset_queue(self):
        """Clear the policy's internal action queue. LeRobot policies queue
        a whole chunk per inference; actions queued under a previous task
        string — or left over from an aborted execution — must never leak
        into the next instruction."""
        if self.policy is not None and hasattr(self.policy, "reset"):
            self.policy.reset()
        self._queue_step = 0

    def warmup(self, instruction: str = "warmup"):
        """Load the checkpoint and pay the first-inference cost (PTX JIT,
        ~36 s on the Orin) NOW, at startup, instead of inside the first
        real instruction. The warmup action is discarded and the action
        queue reset, so nothing from the warmup observation/task leaks
        into a later instruction."""
        t0 = time.time()
        self.select_action(instruction)
        self.reset_queue()
        self.logger(f"warmup done in {time.time() - t0:.1f}s "
                    f"(checkpoint loaded, JIT paid, queue reset)")


# ── Audio (Vosk wake word) ───────────────────────────────────────────────
class WakeWordAudio:
    """Vosk wake-word listener with instruction extraction. Falls back to a
    sound-level trigger if vosk/model unavailable."""

    def __init__(self, device: str, wake_word: str, model_dir: str | None,
                 emit, logger=print, refractory_s: float = 2.0,
                 debug: bool = False):
        self.debug = debug
        self.device = device
        self.wake_word = wake_word.lower().strip()
        self.keyword = self.wake_word.split()[-1]
        self.model_dir = model_dir
        self.emit = emit
        self.logger = logger
        self.refractory_s = refractory_s
        self.rate = 16000
        self.chunk_bytes = self.rate * 2 * 2 // 10  # 100ms stereo s16
        self.threshold = 120.0
        self.ambient_rms = 30.0
        self.speech = threading.Event()
        self.instruction = ""
        self.trigger_id = ""
        self.rms = 0.0
        # After a wake hit, bare commands (no wake word) are accepted
        # until this monotonic deadline: 'hey max!' ... 'wave'.
        self.command_until = 0.0
        self.command_window_s = 20.0
        self._proc = None
        self._running = False

    def open_command_window(self, seconds: float | None = None):
        self.command_until = time.monotonic() + (
            self.command_window_s if seconds is None else seconds)

    def close_command_window(self):
        self.command_until = 0.0

    def _is_gated_ok(self) -> bool:
        return self.model_dir and Path(self.model_dir).exists()

    def start(self):
        self._running = True
        self._proc = subprocess.Popen(
            ["arecord", "-D", self.device, "-f", "S16_LE", "-r", str(self.rate),
             "-c", "2", "-t", "raw", "-q"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        mode = "vosk" if self.model_dir else "sound-level"
        self._thread = threading.Thread(target=self._loop_vosk if self.model_dir
                                        else self._loop_rms, daemon=True,
                                        name=f"audio-{mode}")
        self._thread.start()
        self.logger(f"[audio] {mode} mode, wake word '{self.wake_word}'")

    def _loop_vosk(self):
        from vosk import Model, KaldiRecognizer
        import difflib
        model = Model(self.model_dir)
        rec = KaldiRecognizer(model, self.rate)
        last_hit = 0.0
        last_debug = 0.0
        last_text = ""
        while self._running:
            data = self._proc.stdout.read(self.chunk_bytes)
            if not data or len(data) < self.chunk_bytes:
                if self.debug and self._running and self._proc.poll() is not None:
                    self.logger("[audio-debug] arecord exited "
                                f"rc={self._proc.returncode} — mic device "
                                f"{self.device!r} not delivering audio")
                    time.sleep(2.0)
                time.sleep(0.01)
                continue
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) \
                .reshape(-1, 2).mean(axis=1)
            self.rms = float(np.sqrt((samples ** 2).mean()))
            is_final = rec.AcceptWaveform(samples.astype(np.int16).tobytes())
            if is_final:
                text = json.loads(rec.Result()).get("text", "")
            else:
                text = json.loads(rec.PartialResult()).get("partial", "")
            if self.debug:
                now_dbg = time.monotonic()
                if (text and text != last_text) or now_dbg - last_debug > 2.0:
                    last_debug = now_dbg
                    last_text = text
                    self.logger(f"[audio-debug] rms={self.rms:.0f} "
                                f"text={text!r}")
            if not text:
                continue
            now = time.monotonic()
            words = text.lower().split()
            hit = any(difflib.SequenceMatcher(None, w, self.keyword).ratio() >= 0.75
                      for w in words)
            # Final utterances only: firing on partials routes the
            # instruction before it is spoken ('hey max' -> '').
            if is_final and hit and now - last_hit >= self.refractory_s:
                last_hit = now
                # instruction = words after the wake keyword
                kw_idx = max((i for i, w in enumerate(words)
                              if difflib.SequenceMatcher(None, w, self.keyword).ratio() >= 0.75),
                             default=-1)
                instruction = " ".join(words[kw_idx + 1:]).strip(" ,.!?")
                self.trigger_id = str(uuid.uuid4())
                self.instruction = instruction
                self.open_command_window()
                self.emit("audio_event", AudioEvent(
                    stage="wake_word", transcript=text,
                    matched_phrase=self.wake_word, match_ratio=0.75,
                    rms=self.rms, threshold=self.threshold,
                    device=self.device), self.trigger_id)
                self.speech.set()
            elif is_final and now < self.command_until:
                # Bare command inside the window: whole utterance counts.
                self.trigger_id = str(uuid.uuid4())
                self.instruction = text.strip(" ,.!?")
                self.open_command_window()  # refresh on each command
                self.emit("audio_event", AudioEvent(
                    stage="command_window", transcript=text,
                    matched_phrase="(bare command)", match_ratio=1.0,
                    rms=self.rms, threshold=self.threshold,
                    device=self.device), self.trigger_id)
                self.speech.set()

    def _loop_rms(self):
        streak = 0
        last_hit = 0.0
        while self._running:
            data = self._proc.stdout.read(self.chunk_bytes)
            if not data or len(data) < self.chunk_bytes:
                time.sleep(0.01)
                continue
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) \
                .reshape(-1, 2).mean(axis=1)
            self.rms = float(np.sqrt((samples ** 2).mean()))
            now = time.monotonic()
            if self.rms >= self.threshold:
                streak += 1
                if streak >= 2 and now - last_hit >= self.refractory_s:
                    last_hit = now
                    streak = 0
                    self.trigger_id = str(uuid.uuid4())
                    self.instruction = ""  # sound-level has no text
                    self.emit("audio_event", AudioEvent(
                        stage="wake_word", transcript="(sound trigger)",
                        matched_phrase="(level)", rms=self.rms,
                        threshold=self.threshold, device=self.device),
                        self.trigger_id)
                    self.speech.set()
            else:
                streak = 0

    def stop(self):
        self._running = False
        if self._proc:
            self._proc.terminate()


# ── Runtime ──────────────────────────────────────────────────────────────
class AgentRuntime:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.session_id = f"agent_{int(time.time())}"
        self.host = socket.gethostname()
        self.trigger_id = None

        self.sender = SplunkHECSender()
        self._emit_lock = threading.Lock()

        self.robot = None
        self.arm = None
        self.rest_pose = None
        self.look_up_pose = None
        self.awake = False
        self.face_pan = None
        try:
            mem = json.loads((_SCRIPT_DIR / "pose_memory.json").read_text())
            self.face_pan = float(mem["face_pan"])
        except Exception:
            pass

        self.backends = []
        self.cosmos = None
        self.audio = None
        self._exec_cancel = threading.Event()

    # -- telemetry helpers -------------------------------------------------
    def _emit(self, event_type: str, *, audio: AudioEvent | None = None,
              policy: PolicyStepStats | None = None,
              robot: RobotObservation | None = None,
              system: JetsonSystemStats | None = None,
              raw_message: str | None = None):
        now = datetime.now(timezone.utc)
        ev = TelemetryEvent(
            timestamp_utc=now.isoformat(),
            epoch_ms=int(now.timestamp() * 1000),
            event_type=event_type,
            session_id=self.session_id,
            host=self.host,
            audio=audio,
            policy=policy,
            robot=robot,
            system=system,
            raw_message=raw_message,
            trigger_id=self.trigger_id,
        )
        self.sender.enqueue(ev)
        # Live event mirror for the camera page (fire-and-forget, never blocks)
        endpoint = getattr(self.args, "events_endpoint", None)
        if endpoint:
            payload = dataclasses.asdict(ev)
            threading.Thread(target=_post_event, args=(endpoint, payload),
                             daemon=True).start()

    def _system_stats_loop(self):
        import psutil
        while self.running:
            try:
                mem = psutil.virtual_memory()
                proc = psutil.Process(os.getpid())
                sys_stats = JetsonSystemStats(
                    cpu_percent=psutil.cpu_percent(interval=None),
                    cpu_per_core=psutil.cpu_percent(interval=None, percpu=True),
                    ram_used_mb=round(mem.used / 1024 ** 2, 1),
                    ram_total_mb=round(mem.total / 1024 ** 2, 1),
                    ram_percent=round(mem.percent, 1),
                    swap_used_mb=round(psutil.swap_memory().used / 1024 ** 2, 1),
                    gpu_util_percent=None, gpu_freq_mhz=None,
                    gpu_mem_used_mb=None, gpu_mem_total_mb=None,
                    cpu_temp_c=None, gpu_temp_c=None, soc_temp_c=None,
                    tj_temp_c=None, power_cpu_gpu_mw=None, power_soc_mw=None,
                    power_total_mw=None, fan_percent=None, jetson_clocks=None,
                    nvp_model=None, emc_util_percent=None, cpu_freq_mhz=None,
                    process_cpu_percent=proc.cpu_percent(interval=None),
                    process_mem_mb=round(proc.memory_info().rss / 1024 ** 2, 1),
                )
                self._emit("system_stats", system=sys_stats)
            except Exception as e:
                print(f"[stats] error: {e}")
            time.sleep(0.5)

    # -- setup --------------------------------------------------------------
    def setup(self):
        args = self.args

        if not args.dry_run:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            cfg = SO101FollowerConfig(
                port=args.port, id=args.robot_id, cameras={},
                use_degrees=False, max_relative_target=10.0,
                disable_torque_on_disconnect=True,
            )
            self.robot = SO101Follower(cfg)
            self.robot.connect(calibrate=False)
            self.arm = ArmController(self.robot)
            self.rest_pose = self.arm.read()
            print("[arm] connected, rest pose: "
                  + ", ".join(f"{m}={self.rest_pose[m]:.1f}" for m in MOTOR_NAMES
                              if m in self.rest_pose))
            # Look-up pose: absolute targets from the user-posed reference
            self.look_up_pose = clamp_pose({
                **self.rest_pose,
                "shoulder_lift": args.look_up_lift_abs,
                "elbow_flex": args.look_up_elbow_abs,
                "wrist_flex": args.look_up_wrist_abs,
            })
            print("[arm] asleep at rest — say the wake word to wake it")
        else:
            print("[dry-run] arm disabled")
            self.look_up_pose = {m: 0.0 for m in MOTOR_NAMES}

        # Backends: scripted always; Cosmos3-Edge only when a checkpoint is configured
        self.backends.append(ScriptedPolicy(self.arm, self.look_up_pose))
        if args.policy_path:
            try:
                self.cosmos = Cosmos3EdgePolicyBackend(
                    args.policy_path, device="cuda",
                    # The SO101 contract expects cameras named 'top' + 'wrist'
                    camera_indices={"top": args.camera_top, "wrist": args.camera_wrist},
                    capture_size=None,  # derived from the checkpoint config
                    policy_fps=args.policy_fps,
                    logger=lambda m: print(f"[cosmos] {m}"))
                self.backends.append(self.cosmos)
                print("[cosmos] backend enabled (loads on first instruction)")
            except Exception as e:
                print(f"[cosmos] backend unavailable: {e}")

        # Optional warmup: load the checkpoint and pay the first-inference
        # JIT cost now instead of inside the first real instruction.
        # Expects the rig (cameras open during load); failures are loud
        # but not fatal — the first instruction would hit the same error.
        if args.warmup and self.cosmos is not None:
            try:
                print("[cosmos] warmup: loading checkpoint + first inference...")
                self.cosmos.set_state(self.arm.read() if self.arm else {})
                self.cosmos.warmup(instruction=args.warmup_task or "warmup")
            except Exception as e:
                print(f"[cosmos] warmup failed: {e}")

        threading.Thread(target=self._system_stats_loop, daemon=True,
                         name="system-stats").start()

    # -- instruction handling ------------------------------------------------
    def handle_instruction(self, instruction: str, audio_event: AudioEvent | None,
                           audio=None):
        """Route instruction -> backend -> execute -> telemetry.

        Control words run BEFORE any backend: 'stop' cancels in-flight policy
        execution, 'home' additionally returns the arm to its rest pose."""
        instruction = (instruction or "").strip()
        lowered = instruction.lower()

        first = lowered.split()[0] if lowered.split() else ""
        if lowered in STOP_WORDS or first in ("stop", "freeze", "halt"):
            self._exec_cancel.set()
            print("[router] stop keyword — cancelling policy execution")
            self._emit("instruction", audio=audio_event,
                       raw_message="STOP keyword — policy execution cancelled")
            self.trigger_id = None
            return

        if lowered in HOME_WORDS or first in ("home", "rest", "sleep"):
            self._exec_cancel.set()
            self.awake = False
            if self.audio is not None:
                self.audio.close_command_window()
            print("[router] home keyword — returning to rest pose")
            if self.arm is not None and self.rest_pose:
                cur = self.arm.read()
                # Back to the startup (original) pose, gripper preserved
                # so sleeping never drops a held object.
                target = {**self.rest_pose,
                          "gripper": cur.get("gripper",
                                             self.rest_pose.get("gripper", 0.0))}
                print("[sleep] target:  " + ", ".join(
                    f"{m}={target[m]:.1f}" for m in MOTOR_NAMES if m in target))
                self.arm.move_to(target, duration_s=2.0)
                cur = self.arm.read()
                print("[sleep] reached: " + ", ".join(
                    f"{m}={cur[m]:.1f}" for m in MOTOR_NAMES if m in cur))
            self._emit("instruction", audio=audio_event,
                       raw_message="HOME keyword — returned to rest pose")
            self.trigger_id = None
            return

        if not lowered or lowered in WAKE_WORDS:
            self._wake()
            self.trigger_id = None
            return

        if lowered in TELEOP_WORDS or any(p in lowered for p in TELEOP_WORDS):
            self.trigger_id = self.trigger_id or str(uuid.uuid4())
            self._emit("instruction", audio=audio_event,
                       raw_message=f"instruction='{instruction}' "
                                   f"backend=hand_teleop")
            print(f"[router] '{instruction}' -> hand_teleop")
            self._run_teleop(instruction, audio=audio)
            self.trigger_id = None  # chain complete
            return

        chosen = None
        for backend in reversed(self.backends):  # Cosmos (if enabled) wins, except scripted keywords
            if backend.handles(instruction):
                chosen = backend
                break

        self.trigger_id = self.trigger_id or str(uuid.uuid4())
        self._emit("instruction", audio=audio_event,
                   raw_message=f"instruction='{instruction}' backend="
                               f"{chosen.name if chosen else 'none'}")

        if chosen is None:
            print(f"[router] no backend for '{instruction}' — ignoring (decision 1)")
            self.trigger_id = None
            return

        print(f"[router] '{instruction}' -> {chosen.name}")

        # Chunk execution: the policy backend drives the arm through its
        # action chunks (telemetry-only unless --enable-chunk-exec).
        if self.args.enable_chunk_exec and isinstance(chosen, Cosmos3EdgePolicyBackend):
            self._execute_policy_chunks(chosen, instruction, audio=audio)
            self.trigger_id = None  # chain complete
            return

        if isinstance(chosen, Cosmos3EdgePolicyBackend):
            chosen.set_state(self.arm.read() if self.arm else {})

        t0 = time.time()
        if isinstance(chosen, ScriptedPolicy):
            if not self.awake:
                self._wake()
            current = self.arm.read() if self.arm else None
            result = chosen.select_action(instruction, base_pose=current)
        else:
            result = chosen.select_action(instruction)
        latency_ms = round((time.time() - t0) * 1000.0, 2)

        # Per-chunk telemetry with robot observation
        joints = self.arm.read() if self.arm else {}
        robot = RobotObservation(
            episode=0, step=result.chunk_index,
            joint_positions={m: round(joints.get(m, 0.0), 4) for m in MOTOR_NAMES if m in joints},
            gripper_position=joints.get("gripper"),
            action_vector=result.action_vector,
            inference_latency_ms=latency_ms,
            policy_fps=round(1000.0 / latency_ms, 2) if latency_ms > 0 else None,
            joint_violations={},
        )
        self._emit("policy_step",
                   policy=PolicyStepStats(
                       policy_backend=result.backend,
                       checkpoint=self.args.policy_path or "scripted",
                       embodiment_tag="so101" if result.backend == "cosmos3_edge" else "",
                       task_instruction=instruction,
                       chunk_index=result.chunk_index,
                       chunk_step=result.chunk_step,
                       raw_action=result.raw_action,
                       commanded_action=result.action_vector),
                   robot=robot)
        self.trigger_id = None  # chain complete

    def _execute_policy_chunks(self, backend, instruction: str, audio=None):
        """Drive the arm from the policy's chunk queue: select_action per
        control tick, clamp+send each 6-vector, telemetry per step. Runs until
        the chunk budget is exhausted, a stop/home keyword lands mid-execution
        (polled from the audio thread), or shutdown is requested. With
        --dry-run the same path runs — full inference + camera reads — but
        commands are only printed.

        SAFETY: an untrained checkpoint (e.g. the official base before
        fine-tuning) produces garbage motion. Keep --exec-chunks small on
        first live runs; max_relative_target=10 on the robot config limits
        per-tick velocity, and the --max-step-delta guard halts execution
        (pose NOT sent, violation telemetered) if any joint's commanded
        value jumps too far from its current state in one step."""
        args = self.args
        self._exec_cancel.clear()
        backend.reset_queue()  # fresh action queue for this instruction
        chunk_size = max(1, int(getattr(backend, "chunk_size", 1)))
        total_steps = max(1, args.exec_chunks) * chunk_size
        rate = max(1.0, float(args.exec_rate_hz))
        print(f"[exec] driving arm from '{backend.name}': {args.exec_chunks} "
              f"chunk(s) x {chunk_size} steps @ {rate} Hz — say 'stop' to interrupt")
        t_start = time.time()
        executed = 0
        for step in range(total_steps):
            if not self.running or self._exec_cancel.is_set():
                print(f"[exec] cancelled after {executed} step(s)")
                break
            # Stop/home keywords can land mid-execution via the audio thread
            if audio is not None and audio.speech.is_set():
                audio.speech.clear()
                text = (audio.instruction or "").strip().lower()
                self.trigger_id = audio.trigger_id or self.trigger_id
                if text in STOP_WORDS or text.split()[:1] in (["stop"], ["freeze"], ["halt"]):
                    self._emit("instruction", audio=AudioEvent(
                        stage="stop_keyword", transcript=text,
                        matched_phrase=args.wake_word, rms=audio.rms,
                        threshold=audio.threshold, device=args.mic_device),
                        raw_message="STOP keyword mid-execution — cancelled")
                    print("[exec] stop keyword — cancelling")
                    break
                if text in HOME_WORDS or text.split()[:1] in (["home"], ["rest"], ["sleep"]):
                    self._emit("instruction", audio=AudioEvent(
                        stage="home_keyword", transcript=text,
                        matched_phrase=args.wake_word, rms=audio.rms,
                        threshold=audio.threshold, device=args.mic_device),
                        raw_message="HOME keyword mid-execution — cancelled")
                    print("[exec] home keyword — cancelling")
                    break
                print(f"[exec] ignoring mid-execution instruction: '{text}'")
            try:
                # Dry-run baseline: zeros — same values set_state() already
                # feeds the policy with an empty arm, and it gives the
                # step-delta guard a real baseline so it is exercised in
                # dry-run too (zero state + --max-step-delta 0.001 trips).
                state = self.arm.read() if self.arm else \
                    {m: 0.0 for m in MOTOR_NAMES}
                backend.set_state(state)
                t0 = time.time()
                result = backend.select_action(instruction)
                latency_ms = round((time.time() - t0) * 1000.0, 2)
            except Exception as e:
                print(f"[exec] policy error at step {step}: {e}")
                break
            pose = dict(zip(MOTOR_NAMES, result.action_vector))
            # Delta guard: compare the commanded pose against the state read
            # at the top of this step. A violation halts execution BEFORE the
            # pose is sent; the step is still telemetered (with the violation
            # recorded) so Splunk shows what the policy tried to do.
            violations = step_violations(pose, state,
                                         float(args.max_step_delta)) if state else {}
            if violations:
                print(f"[exec] step-delta guard tripped at step {step}: "
                      + ", ".join(f"{j} delta {v['delta']:.1f}"
                                  for j, v in violations.items())
                      + f" (limit {args.max_step_delta}) — halting, pose NOT sent")
            elif self.arm is not None and not args.dry_run:
                self.arm.send(pose)  # clamp_pose inside send()
                executed += 1
            else:
                print(f"[exec][dry] step {step}: "
                      + ", ".join(f"{m}={v:.1f}" for m, v in pose.items()))
                executed += 1
            joints = self.arm.read() if self.arm else {}
            robot = RobotObservation(
                episode=0, step=step // chunk_size,
                joint_positions={m: round(joints.get(m, 0.0), 4)
                                 for m in MOTOR_NAMES if m in joints},
                gripper_position=joints.get("gripper"),
                action_vector=result.action_vector,
                inference_latency_ms=latency_ms,
                policy_fps=round(1000.0 / latency_ms, 2) if latency_ms > 0 else None,
                joint_violations=violations,
            )
            self._emit("policy_step",
                       policy=PolicyStepStats(
                           policy_backend=result.backend,
                           checkpoint=args.policy_path or "scripted",
                           embodiment_tag="so101",
                           task_instruction=instruction,
                           chunk_index=step // chunk_size,
                           chunk_step=result.chunk_step,
                           raw_action=result.raw_action,
                           commanded_action=result.action_vector),
                       robot=robot)
            if violations:
                break
            time.sleep(1.0 / rate)
        backend.reset_queue()  # never leave a partial queue for the next instruction
        print(f"[exec] done: {executed} step(s) in {time.time() - t_start:.1f}s")

    # -- hand teleop ---------------------------------------------------------
    def _wake(self):
        """Wake sequence: raise to the look-up pose, face-find to centre
        on Vlad, then wait for the next command. No-op re-raise when
        already awake (still re-centres on the face)."""
        if self.arm is not None and not self.args.dry_run:
            if self.face_pan is not None:
                self.look_up_pose["shoulder_pan"] = self.face_pan
            cur = self.arm.read()
            print("[wake] current: " + ", ".join(
                f"{m}={cur[m]:.1f}" for m in MOTOR_NAMES if m in cur))
            print("[wake] target:  " + ", ".join(
                f"{m}={self.look_up_pose[m]:.1f}"
                for m in MOTOR_NAMES if m in self.look_up_pose))
            self.arm.move_to(self.look_up_pose, duration_s=1.5)
            cur = self.arm.read()
            print("[wake] reached: " + ", ".join(
                f"{m}={cur[m]:.1f}" for m in MOTOR_NAMES if m in cur))
        self._face_find()
        self.awake = True
        print("[runtime] awake — looking at you")
        self._emit("look_up", raw_message="wake: look-up + face-find")

    def _face_find(self):
        """Best-effort face-find (wave_demo's YuNet sweep): centre a face
        so the arm is looking at Vlad. Uses the WRIST camera by default
        (--face-camera): the top BRIO looks down at the table and never
        sees a face; the wrist camera rides the arm and pans with it.
        Skips — with a printed reason — in
        dry-run, when the YuNet model is absent, or when the Cosmos
        backend already owns the cameras."""
        if self.arm is None or self.args.dry_run:
            return
        if self.cosmos is not None and self.cosmos.policy is not None:
            print("[face-find] skipped — Cosmos backend owns the cameras")
            return
        model = _SCRIPT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
        if not model.exists():
            print(f"[face-find] skipped — YuNet model not at {model}")
            return
        cap = None
        try:
            from wave_demo import FaceFinder
            cap, crop = open_camera(self.args.face_camera, (640, 360),
                                    logger=lambda m: print(f"[face-find] {m}"))

            class _Cam:
                def read(self):
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        return None
                    return crop_frame(frame, crop)

            found = FaceFinder(str(model)).aim(self.arm, self.arm.read(),
                                               _Cam())
            print(f"[face-find]: "
                  f"{'face centred' if found else 'no face — continuing anyway'}")
            if found:
                self.face_pan = self.arm.read().get("shoulder_pan")
                try:
                    (_SCRIPT_DIR / "pose_memory.json").write_text(
                        json.dumps({"face_pan": self.face_pan}))
                except Exception:
                    pass
        except Exception as e:
            print(f"[face-find] unavailable: {e}")
        finally:
            if cap is not None:
                cap.release()

    def _run_teleop(self, instruction: str, audio=None):
        """Hand-following teleop mode. Entry: look-up pose, face-find,
        then the HandTeleopController drives the arm from the hand-state
        stream at --teleop-rate-hz. A stop/home/sleep word from the
        audio thread (polled like chunk execution) ends the mode; on
        exit the arm returns to its rest pose — preserving the current
        gripper position, so going to sleep never drops a held object.
        With --dry-run the same loop runs and poses are printed."""
        args = self.args
        if args.hand_source == "sim":
            source = SimHandSource()
            closer = None
        else:
            source = UdpHandSource(port=args.hand_udp_port)
            closer = source.close
        try:
            if self.arm is not None and not args.dry_run:
                self.arm.move_to(self.look_up_pose, duration_s=1.5)
            # Skip face-find when already awake (wake already centred on
            # Vlad) — also frees the wrist camera for the hand tracker,
            # which cannot share the Arducam with face-find.
            if not self.awake:
                self._face_find()
            self.awake = True

            controller = HandTeleopController(
                TeleopConfig(scale=args.teleop_scale))
            rate = max(1.0, float(args.teleop_rate_hz))
            if audio is not None:
                audio.open_command_window(3600.0)
            print(f"[teleop] hand-following active (source="
                  f"{args.hand_source}, scale={args.teleop_scale}) — "
                  f"fist pauses, 'stop'/'sleep' ends the mode")
            t_start = time.time()
            step = 0
            exit_word = None
            while self.running:
                if audio is not None and audio.speech.is_set():
                    audio.speech.clear()
                    text = (audio.instruction or "").strip().lower()
                    self.trigger_id = audio.trigger_id or self.trigger_id
                    if (text in STOP_WORDS or text in HOME_WORDS
                            or text.split()[:1] in (["stop"], ["freeze"], ["halt"],
                                                    ["home"], ["rest"], ["sleep"])):
                        exit_word = text
                        self._emit("instruction", audio=AudioEvent(
                            stage="teleop_exit_keyword", transcript=text,
                            matched_phrase=args.wake_word, rms=audio.rms,
                            threshold=audio.threshold,
                            device=args.mic_device),
                            raw_message=f"'{text}' during teleop — "
                                        f"ending mode, back to sleep")
                        print(f"[teleop] '{text}' — ending mode")
                        break
                    print(f"[teleop] ignoring mid-teleop instruction: '{text}'")
                hand = source.get()
                current = self.arm.read() if self.arm else \
                    {m: 0.0 for m in MOTOR_NAMES}
                t0 = time.time()
                pose = controller.update(hand, current)
                latency_ms = round((time.time() - t0) * 1000.0, 2)
                if pose is not None:
                    if self.arm is not None and not args.dry_run:
                        self.arm.send(pose)  # clamp_pose inside send()
                    elif step % 15 == 0:
                        print(f"[teleop][dry] step {step}: "
                              + ", ".join(f"{m}={pose[m]:.1f}"
                                          for m in MOTOR_NAMES))
                    joints = self.arm.read() if self.arm else pose
                    vector = [round(float(pose.get(m, 0.0)), 3)
                              for m in MOTOR_NAMES]
                    self._emit("policy_step",
                               policy=PolicyStepStats(
                                   policy_backend="hand_teleop",
                                   checkpoint=f"hand_source:{hand.source}",
                                   embodiment_tag="so101",
                                   task_instruction=instruction,
                                   chunk_index=0, chunk_step=step,
                                   raw_action=vector,
                                   commanded_action=vector),
                               robot=RobotObservation(
                                   episode=0, step=step,
                                   joint_positions={
                                       m: round(joints.get(m, 0.0), 4)
                                       for m in MOTOR_NAMES if m in joints},
                                   gripper_position=joints.get("gripper"),
                                   action_vector=vector,
                                   inference_latency_ms=latency_ms,
                                   joint_violations={}))
                step += 1
                time.sleep(1.0 / rate)
            print(f"[teleop] done: {step} tick(s) in "
                  f"{time.time() - t_start:.1f}s"
                  + (f" (exit word: '{exit_word}')" if exit_word else ""))
        finally:
            if closer is not None:
                closer()
        # Back to sleep: rest pose, but keep the gripper as it is.
        if self.arm is not None and self.rest_pose and not args.dry_run:
            current = self.arm.read()
            rest = {**self.rest_pose,
                    "gripper": current.get("gripper",
                                           self.rest_pose.get("gripper", 0.0))}
            self.arm.move_to(rest, duration_s=2.0)
            self.awake = False
            print("[teleop] arm at rest pose — asleep")

    # -- main loop ------------------------------------------------------------
    def run(self):
        args = self.args

        audio = None
        if not args.no_audio:
            audio = WakeWordAudio(
                device=args.mic_device, wake_word=args.wake_word,
                model_dir=(str(_SCRIPT_DIR / "models" / "vosk-model-small-en-us-0.15")
                           if not args.no_vosk else None),
                emit=lambda etype, aevt, tid: (setattr(self, "trigger_id", tid),
                                               self._emit(etype, audio=aevt,
                                                          raw_message=aevt.stage)),
                logger=print, debug=args.audio_debug)
            audio.start()
        self.audio = audio

        def shutdown(signum, _):
            self.running = False

        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)

        print(f"[runtime] live — say '{args.wake_word} <instruction>' (Ctrl+C to stop)")
        try:
            while self.running:
                if audio and audio.speech.is_set():
                    audio.speech.clear()
                    self.trigger_id = audio.trigger_id
                    aevt = AudioEvent(stage="instruction", transcript=audio.instruction,
                                      matched_phrase=args.wake_word,
                                      rms=audio.rms, threshold=audio.threshold,
                                      device=args.mic_device)
                    self.handle_instruction(audio.instruction, aevt, audio=audio)
                time.sleep(0.05)
        finally:
            print("[runtime] shutting down ...")
            if audio:
                audio.stop()
            if self.arm is not None and self.rest_pose is not None:
                try:
                    self.arm.move_to(self.rest_pose, duration_s=2.0)
                except Exception as e:
                    print(f"[arm] return-home error: {e}")
                try:
                    self.robot.disconnect()
                    print("[arm] disconnected")
                except Exception as e:
                    print(f"[arm] disconnect error: {e}")
            print(f"[splunk] stats: {self.sender.stats}")


def parse_args():
    ap = argparse.ArgumentParser(description="SO-101 agent runtime (audio -> policy -> arm)")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--robot-id", default="vlad-lerobot")
    ap.add_argument("--dry-run", action="store_true", help="no arm connection")
    ap.add_argument("--no-audio", action="store_true", help="disable mic listener")
    ap.add_argument("--no-vosk", action="store_true", help="force sound-level trigger")
    ap.add_argument("--audio-debug", action="store_true",
                    help="print mic RMS + Vosk transcripts (voice debugging)")
    ap.add_argument("--wake-word", default="hey max")
    ap.add_argument("--mic-device", default="hw:CARD=BRIO,DEV=0")
    ap.add_argument("--test-instruction", default=None,
                    help="inject one instruction at startup (no audio needed)")
    ap.add_argument("--policy-path", default=None,
                    help="LeRobot-format Cosmos3-Edge SO-101 policy checkpoint "
                         "(dir or hub id; enables the Cosmos backend)")
    ap.add_argument("--camera-top", "--camera-up", type=str, default="top",
                    dest="camera_top",
                    help="top camera: role key from camera_map.json (default), "
                         "an int /dev/videoN index, or a /dev path "
                         "(--camera-up kept as an alias)")
    ap.add_argument("--face-camera", type=str, default="wrist",
                    help="camera for wake/teleop face-find: role key from "
                         "camera_map.json (default wrist — the top BRIO "
                         "looks down at the table, never at a face), an "
                         "int /dev/videoN index, or a /dev path")
    ap.add_argument("--camera-wrist", type=str, default="wrist",
                    help="wrist camera: role key from camera_map.json (default), "
                         "an int /dev/videoN index, or a /dev path")
    # Wake/look-up pose absolutes, tuned on the rig 2027-01-02:
    # lift/elbow prop the body up, wrist_flex tilts the wrist camera
    # up toward Vlad's face (previously it only worked when rest pose
    # happened to carry a tilted wrist).
    ap.add_argument("--look-up-lift-abs", type=float, default=-75.0)
    ap.add_argument("--look-up-elbow-abs", type=float, default=45.0)
    ap.add_argument("--look-up-wrist-abs", type=float, default=15.0)
    ap.add_argument("--enable-chunk-exec", action="store_true",
                    help="let the policy backend drive the arm through its "
                         "action chunks (default: telemetry only)")
    ap.add_argument("--exec-chunks", type=int, default=2,
                    help="chunk budget per instruction when chunk-exec is on "
                         "(SAFETY: keep small on first live runs)")
    ap.add_argument("--exec-rate-hz", type=float, default=30.0,
                    help="control rate for chunk execution")
    ap.add_argument("--policy-fps", type=float, default=30.0,
                    help="fps applied when the checkpoint ships without one "
                         "(official base: dataset-defined at fine-tune time)")
    ap.add_argument("--warmup", action="store_true",
                    help="load the Cosmos checkpoint and run one throwaway "
                         "inference at startup (pays the ~36s JIT cost up "
                         "front; the action is discarded and the queue reset)")
    ap.add_argument("--warmup-task", default=None,
                    help="task string to warm up with (default: 'warmup'). "
                         "Use the instruction you actually plan to run: on-rig "
                         "observation (2026-12-02) is that the first REAL task "
                         "string after a 'warmup'-string warmup re-pays ~30s "
                         "of JIT, vs ~1.2s/step steady state")
    ap.add_argument("--max-step-delta", type=float, default=25.0,
                    help="chunk-exec safety guard: halt (pose NOT sent) if "
                         "any joint's commanded value differs from its "
                         "current state by more than this in one step "
                         "(.pos units)")
    ap.add_argument("--hand-source", choices=["udp", "sim"], default="udp",
                    help="hand-state source for teleop mode: 'udp' = "
                         "hand_tracker.py streaming from the tracking "
                         "machine (e.g. the AGX Orin); 'sim' = scripted "
                         "hand, no hardware (default udp)")
    ap.add_argument("--hand-udp-port", type=int, default=8791,
                    help="UDP port for hand-state datagrams (default 8791)")
    ap.add_argument("--teleop-rate-hz", type=float, default=30.0,
                    help="teleop control loop rate (default 30)")
    ap.add_argument("--teleop-scale", type=float, default=0.5,
                    help="hand motion -> wrist motion scale in teleop "
                         "mode (default 0.5)")
    ap.add_argument("--events-endpoint", default=None,
                    help="POST a mirror of every telemetry event to this URL, "
                         "e.g. http://127.0.0.1:8765/event (camera page)")
    return ap.parse_args()


def main():
    args = parse_args()
    runtime = AgentRuntime(args)
    runtime.setup()

    if args.test_instruction:
        threading.Thread(target=lambda: (time.sleep(2.0),
                                         runtime.handle_instruction(
                                             args.test_instruction, None)),
                         daemon=True).start()

    runtime.run()


if __name__ == "__main__":
    main()
