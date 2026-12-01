#!/usr/bin/env python3
"""
Offline sanity eval for a Cosmos3-Edge SO-101 checkpoint.

Replays a recorded LeRobot dataset's observations through the policy —
open-loop: recorded frames + states in, predicted action out — and
compares each prediction against the action that was actually recorded.
Per-joint RMSE is the output. It answers one question BEFORE anything
moves: "is this checkpoint sane?" A fine-tune that learned the task sits
far below the untrained base on the same episodes; a broken one (wrong
contract, corrupted weights, mismatched cameras) stands out immediately.

This is NOT a task-success metric — open-loop replay can't measure
closed-loop behaviour. It's the cheap gate between "training finished"
and "first live chunk-exec".

How it works: it reuses the runtime's Cosmos3EdgePolicyBackend (same
_load path, same contract auto-apply, same pre/post processors), with
camera opening overridden — frames are fed from the dataset instead of
V4L devices. The action queue is reset at every episode boundary.

Usage (on the Nano, lerobot07 env):
  /home/vlad/venvs/lerobot07/bin/python eval_checkpoint.py \
    --policy-path /path/to/checkpoint \
    --dataset-root /home/vlad/datasets/<name> \
    --episodes 3
  # or --repo-id <hf dataset id> instead of --dataset-root
  # --task "..." overrides the dataset's recorded task strings
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]


class _FakeCapture:
    """A cv2.VideoCapture stand-in that serves dataset frames (BGR uint8)."""

    def __init__(self):
        self._frame = None

    def feed(self, frame_bgr):
        self._frame = frame_bgr

    def read(self):
        if self._frame is None:
            return False, None
        return True, self._frame


class _DatasetBackend:
    """Cosmos3EdgePolicyBackend with cameras fed from a dataset.

    Built lazily so this module imports without the runtime's deps.
    Camera specs are dummy /dev paths (resolve_camera passes those
    through untouched) because _open_cameras is overridden: frames come
    from the dataset via _FakeCapture, never from V4L devices.
    """

    @staticmethod
    def build(checkpoint, device, camera_names, logger=print):
        from agent_runtime_cosmos import Cosmos3EdgePolicyBackend

        class Backend(Cosmos3EdgePolicyBackend):
            def _open_cameras(self, cv2):
                # Mirror the runtime backend's camera bookkeeping
                # (_cap_by_dev / _role_dev — one capture per device, roles
                # mapped to devices) with each role as its own fake device
                # fed from the dataset. COUPLING: when the backend's camera
                # internals change, this override must change with them
                # (the shared-capture rework in 7f2b1e2d required exactly
                # that — select_action reads _cap_by_dev, not captures).
                self._crop = {name: None for name in self.camera_indices}
                self._cap_by_dev = {name: (_FakeCapture(), None)
                                    for name in self.camera_indices}
                self._role_dev = {name: name for name in self.camera_indices}
                self.captures = {name: cap for name, (cap, _crop)
                                 in self._cap_by_dev.items()}

        return Backend(checkpoint, device=device,
                       camera_indices={name: "/dev/null"
                                       for name in camera_names},
                       logger=logger)


def _frame_to_bgr(tensor) -> np.ndarray:
    """LeRobot image tensor (C,H,W float 0..1 or uint8) -> HWC uint8 BGR."""
    import cv2
    arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def main():
    ap = argparse.ArgumentParser(description="Offline open-loop sanity eval "
                                             "for a Cosmos3-Edge checkpoint")
    ap.add_argument("--policy-path", required=True,
                    help="checkpoint dir or hub id (type cosmos3_edge)")
    ap.add_argument("--dataset-root", default=None,
                    help="local LeRobotDataset directory")
    ap.add_argument("--repo-id", default=None,
                    help="HF dataset repo id (alternative to --dataset-root)")
    ap.add_argument("--episodes", type=int, default=3,
                    help="number of episodes to replay (from the start)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap total frames across episodes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--task", default=None,
                    help="override the instruction fed to the policy "
                         "(default: each frame's recorded task)")
    args = ap.parse_args()

    if not args.dataset_root and not args.repo_id:
        ap.error("one of --dataset-root or --repo-id is required")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=args.repo_id or "local",
                        root=args.dataset_root)
    features = ds.meta.features if hasattr(ds, "meta") else ds.features
    camera_names = [k.split("observation.images.", 1)[1]
                    for k in features
                    if k.startswith("observation.images.")]
    if not camera_names:
        print("FAIL: dataset has no observation.images.* features")
        return 1
    print(f"dataset: {ds.num_episodes} episode(s), {len(ds)} frame(s), "
          f"cameras {camera_names}")

    backend = _DatasetBackend.build(args.policy_path, args.device,
                                    camera_names,
                                    logger=lambda m: print(f"[cosmos] {m}"))
    # Load NOW (not lazily on first select_action): _load creates the fake
    # captures, and frames must be feedable before the first inference.
    backend._load()
    backend.reset_queue()

    # Episode boundaries: LeRobotDataset exposes per-episode frame ranges
    # via episode_data_index in 0.7.x; fall back to one pass over the set.
    try:
        starts = ds.episode_data_index["from"].tolist()
        ends = ds.episode_data_index["to"].tolist()
    except Exception:
        starts, ends = [0], [len(ds)]

    sq_err = np.zeros(len(MOTOR_NAMES), dtype=np.float64)
    worst = np.zeros(len(MOTOR_NAMES), dtype=np.float64)
    frames_done = 0
    t0 = time.time()
    for ep in range(min(args.episodes, len(starts))):
        backend.reset_queue()  # chunk queue never crosses an episode boundary
        for idx in range(int(starts[ep]), int(ends[ep])):
            if args.max_frames and frames_done >= args.max_frames:
                break
            item = ds[idx]
            for name in camera_names:
                backend.captures[name].feed(
                    _frame_to_bgr(item[f"observation.images.{name}"]))
            state = np.asarray(item["observation.state"],
                               dtype=np.float32).reshape(-1)
            backend.set_state({m: float(state[i])
                               for i, m in enumerate(MOTOR_NAMES)
                               if i < len(state)})
            task = args.task or str(item.get("task", "") or "")
            result = backend.select_action(task)
            pred = np.asarray(result.action_vector,
                              dtype=np.float64).reshape(-1)
            actual = np.asarray(item["action"],
                                dtype=np.float64).reshape(-1)
            n = min(len(pred), len(actual), len(MOTOR_NAMES))
            err = (pred[:n] - actual[:n]) ** 2
            sq_err[:n] += err
            worst[:n] = np.maximum(worst[:n], np.sqrt(err))
            frames_done += 1
        print(f"episode {ep}: replayed "
              f"{int(ends[ep]) - int(starts[ep])} frame(s)")

    if frames_done == 0:
        print("FAIL: no frames replayed")
        return 1

    rmse = np.sqrt(sq_err / frames_done)
    print(f"\nreplayed {frames_done} frame(s) in {time.time() - t0:.1f}s "
          f"against {args.policy_path}")
    print(f"{'joint':<15} {'RMSE':>8} {'worst':>8}   (.pos units)")
    for i, m in enumerate(MOTOR_NAMES):
        print(f"{m:<15} {rmse[i]:>8.2f} {worst[i]:>8.2f}")
    print(f"{'OVERALL':<15} {float(np.sqrt((sq_err / frames_done).mean())):>8.2f}")
    print("\nRead: compare checkpoints on the SAME episodes. The untrained "
          "base is the baseline — a real fine-tune should sit far below it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
