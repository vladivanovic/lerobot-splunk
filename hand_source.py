#!/usr/bin/env python3
"""
Hand-state sources for hand-following teleop (teleop_mode.py).

A HandState is the ONLY thing the teleop controller consumes:

    present : is a hand being tracked right now?
    palm    : palm centre, metres, in the tracker frame —
              x = right, y = away from the user (into the scene), z = up.
              The teleop mapping is RELATIVE (deltas from an anchor), so
              absolute accuracy matters far less than delta smoothness.
    pitch   : palm pitch in radians (fingers tilting up/down)
    roll    : palm roll in radians (knuckle line tilting in the image plane)
    pinch   : 0.0 (wide open) .. 1.0 (thumb tip touching index tip)
    grab    : 0.0 (open hand) .. 1.0 (full fist)
    stamp   : time.monotonic() of the measurement
    source  : who produced it ("sim", "udp", "mediapipe", "leap", ...)

Sources:
  SimHandSource   — deterministic scripted hand for off-rig testing.
  UdpHandSource   — receives HandState JSON datagrams (hand_tracker.py,
                    running wherever the camera/models live — e.g. the
                    AGX Orin — sends them here to the arm's machine).
  landmarks_to_hand_state() — pure geometry: 21 MediaPipe-style landmarks
                    -> HandState. Unit-tested with synthetic hands.

A Leap Motion source can join later behind the same shape: Leap palm
position (mm, x right / y up / z toward user) maps to this frame as
(x, -z, y) / 1000, and LeapC provides pinch/grab strengths directly.

numpy only — no camera, model, or SDK imports live in this module.
"""

import json
import math
import socket
import threading
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HandState:
    present: bool = False
    palm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pitch: float = 0.0
    roll: float = 0.0
    pinch: float = 0.0
    grab: float = 0.0
    stamp: float = 0.0
    source: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "present": self.present,
            "palm": [float(v) for v in self.palm],
            "pitch": self.pitch, "roll": self.roll,
            "pinch": self.pinch, "grab": self.grab,
            "stamp": self.stamp, "source": self.source,
        })

    @staticmethod
    def from_json(payload: str | bytes) -> "HandState":
        d = json.loads(payload)
        return HandState(
            present=bool(d.get("present", False)),
            palm=np.asarray(d.get("palm", [0.0, 0.0, 0.0]), dtype=float),
            pitch=float(d.get("pitch", 0.0)), roll=float(d.get("roll", 0.0)),
            pinch=float(d.get("pinch", 0.0)), grab=float(d.get("grab", 0.0)),
            stamp=float(d.get("stamp", 0.0)), source=str(d.get("source", "")))


class SimHandSource:
    """A scripted hand for testing the whole chain with no hardware.

    Palm traces a slow lissajous in a ~25 cm box; pinch cycles open->closed
    every ~12 s; a brief fist (grab pulse) lands every ~24 s to exercise
    the pause toggle. Deterministic in t (seconds since construction).
    """

    def __init__(self):
        self.t0 = time.monotonic()

    def get(self) -> HandState:
        t = time.monotonic() - self.t0
        palm = np.array([
            0.10 * math.sin(2 * math.pi * t / 18.0),          # x: right
            0.30 + 0.06 * math.sin(2 * math.pi * t / 26.0),   # y: depth ~0.3 m
            0.22 + 0.05 * math.sin(2 * math.pi * t / 14.0),   # z: height
        ])
        pinch = 0.5 - 0.5 * math.cos(2 * math.pi * t / 12.0)
        grab = 1.0 if (t % 24.0) > 23.0 else 0.0
        return HandState(
            present=True, palm=palm,
            pitch=0.25 * math.sin(2 * math.pi * t / 16.0),
            roll=0.20 * math.sin(2 * math.pi * t / 21.0),
            pinch=pinch, grab=grab,
            stamp=time.monotonic(), source="sim")


class UdpHandSource:
    """Latest HandState received as JSON datagrams on a UDP port.

    A background thread drains the socket; get() returns the freshest
    state, or an absent state when packets stop arriving (stale_s) —
    the controller treats that as 'hand lost' and freezes the arm.
    """

    def __init__(self, port: int = 8791, stale_s: float = 0.75):
        self.port = port
        self.stale_s = stale_s
        self._latest: HandState | None = None
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("0.0.0.0", port))
        self._sock.settimeout(0.5)
        self._closed = False
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="hand-udp")
        self._thread.start()

    def _loop(self):
        while not self._closed:
            try:
                data, _addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                state = HandState.from_json(data)
            except (ValueError, KeyError):
                continue
            state.stamp = time.monotonic()  # arrival time = freshness clock
            with self._lock:
                self._latest = state

    def get(self) -> HandState:
        with self._lock:
            latest = self._latest
        if latest is None or (time.monotonic() - latest.stamp) > self.stale_s:
            return HandState(present=False, stamp=time.monotonic(),
                             source="udp")
        return latest

    def close(self):
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass


# ── Landmark geometry (MediaPipe-style 21 landmarks) ─────────────────
# Indices: 0 wrist; 4 thumb tip; 5/9/13/17 knuckles (index..pinky);
# 8/12/16/20 fingertips; 6/10/14/18 mid (PIP) joints.
_WRIST, _THUMB_TIP = 0, 4
_KNUCKLES = (5, 9, 13, 17)
_TIPS = (8, 12, 16, 20)
_PIPS = (6, 10, 14, 18)


def landmarks_to_hand_state(landmarks, image_w: int = 640,
                            image_h: int = 360,
                            depth_ref_scale: float | None = None,
                            source: str = "mediapipe") -> HandState:
    """Convert 21 landmarks (normalised image coords, x/y in 0..1, z
    relative depth as MediaPipe reports it) into a HandState.

    Palm position: x/z from the palm centre in the image (span ~0.6 m
    across the frame), y (depth) from apparent hand size — the wrist->
    middle-knuckle distance shrinks as the hand moves away. Depth is the
    weak channel of any monocular tracker; the teleop mapping consumes
    deltas, and depth_ref_scale (the hand scale at a comfortable mid
    distance, captured once) anchors it.

    Orientation: pitch from the palm normal (knuckle plane), roll from
    the knuckle line's tilt in the image plane.
    Pinch: thumb-index tip distance relative to hand scale.
    Grab: mean fingertip distance to the wrist, relative to hand scale —
    extended fingers are far, a fist pulls every tip in close.
    """
    lm = np.asarray(landmarks, dtype=float)
    if lm.shape != (21, 3):
        raise ValueError(f"expected (21, 3) landmarks, got {lm.shape}")

    pts = lm.copy()
    pts[:, 0] *= image_w
    pts[:, 1] *= image_h

    palm_idx = (_WRIST,) + _KNUCKLES
    centre = pts[list(palm_idx)].mean(axis=0)
    scale = float(np.linalg.norm(pts[9] - pts[_WRIST]))  # wrist->middle knuckle, px
    if scale < 1e-6:
        return HandState(present=False, source=source)

    ref = depth_ref_scale if depth_ref_scale else scale
    palm = np.array([
        (centre[0] / image_w - 0.5) * 0.6,          # x: right, metres-ish
        0.30 * (ref / scale - 1.0),                  # y: + = away (smaller = farther)
        (0.5 - centre[1] / image_h) * 0.45,          # z: up
    ])

    # Palm orientation from the knuckle plane (wrist, index-k, pinky-k)
    v1 = pts[5] - pts[_WRIST]
    v2 = pts[17] - pts[_WRIST]
    normal = np.cross(v1, v2)
    n = float(np.linalg.norm(normal))
    pitch = math.asin(max(-1.0, min(1.0, normal[1] / n))) if n > 1e-9 else 0.0
    knuckle_line = pts[17] - pts[5]
    roll = math.atan2(float(knuckle_line[1]), float(knuckle_line[0]))

    pinch_ratio = float(np.linalg.norm(pts[_THUMB_TIP] - pts[8])) / scale
    pinch = max(0.0, min(1.0, (1.15 - pinch_ratio) / (1.15 - 0.25)))

    tip_dists = [float(np.linalg.norm(pts[t] - pts[_WRIST])) / scale
                 for t in _TIPS]
    grab = max(0.0, min(1.0, (1.55 - float(np.mean(tip_dists))) / 0.65))

    return HandState(present=True, palm=palm, pitch=pitch, roll=roll,
                     pinch=pinch, grab=grab, stamp=time.monotonic(),
                     source=source)
