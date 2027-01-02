#!/usr/bin/env python3
"""Dataset recording rig for the SO-101 — wraps `lerobot-record` with the
rig's stable camera references.

Why a wrapper: camera indices reshuffle on reboot, so demos must always be
recorded through camera_map.json's by-id symlinks (same source the runtime
inference uses — train/serve consistency). This script resolves the roles,
builds the lerobot-record command with by-id camera paths, and optionally
produces a Cosmos3-contract copy of the dataset (center-crop 640x480 ->
640x360, the exact crop the runtime applies at inference).

Recorded fps: 30 (matches the Cosmos3 checkpoint's conditioning_fps and the
runtime's chunk-exec control rate).

Modes:
  record (default)   run lerobot-record with leader-follower teleop
  --teleop keyboard  record with keyboard teleop instead of the leader arm
  --smoke            no robot/teleop: 3s capture from both cams at 640x360
                     through camera_utils.open_camera (validates cameras,
                     crop and encode without hardware)
  --crop-contract    after a successful record, write datasets/<name>_c360/
                     with every episode video center-cropped to 640x360

Typical flow (leader NOT calibrated yet) — lerobot07 env throughout,
matching the runtime (the old conda 0.6.1 stack is GR00T fallback only):
  1. /home/vlad/venvs/lerobot07/bin/lerobot-calibrate \
       --teleop.type=so101_leader --teleop.port=/dev/ttyACM1
  2. SPLUNK_HEC_TOKEN is NOT needed here (no telemetry in this path)
     /home/vlad/venvs/lerobot07/bin/python record_dataset.py \
       --name lego-block --episodes 20 \
       --task "move the lego block" --crop-contract
  3. Validate before training:
     /home/vlad/venvs/lerobot07/bin/python validate_dataset.py \
       --dataset-root datasets/lego-block_c360

Hand tracking is NOT used for datasets (Vlad, 2026-12-02): leader-arm
teleop only. The task string must match the runtime instruction
verbatim at inference time.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from camera_utils import load_camera_map, open_camera  # noqa: E402

RECORD_BIN = "/home/vlad/venvs/lerobot07/bin/lerobot-record"
CALIBRATE_BIN = "/home/vlad/venvs/lerobot07/bin/lerobot-calibrate"
DATASETS_DIR = _SCRIPT_DIR / "datasets"


def build_record_cmd(args, cams: dict) -> list:
    repo_id = args.repo_id or f"vlad/{args.name}"
    cmd = [
        RECORD_BIN,
        "--robot.type=so101_follower",
        f"--robot.port={args.robot_port}",
        "--robot.id=vlad-lerobot",
        # 640x480 is the native mode BOTH cams deliver without silent UVC
        # fallback — record raw at 480; the Cosmos3 contract crop is applied
        # by --crop-contract afterwards (never at the driver).
        f"--robot.cameras.top.type=opencv",
        f"--robot.cameras.top.index_or_path={cams['top']}",
        "--robot.cameras.top.width=640",
        "--robot.cameras.top.height=480",
        "--robot.cameras.top.fps=30",
        f"--robot.cameras.wrist.type=opencv",
        f"--robot.cameras.wrist.index_or_path={cams['wrist']}",
        "--robot.cameras.wrist.width=640",
        "--robot.cameras.wrist.height=480",
        "--robot.cameras.wrist.fps=30",
        f"--teleop.type={args.teleop}",
        f"--teleop.port={args.leader_port}",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={DATASETS_DIR / args.name}",
        "--dataset.fps=30",
        "--dataset.video=true",
        "--dataset.push_to_hub=false",
        f"--dataset.num_episodes={args.episodes}",
        f"--dataset.episode_time_s={args.episode_time_s}",
        f"--dataset.reset_time_s={args.reset_time_s}",
        f"--dataset.single_task={args.task}",
        "--display_data=false",
    ]
    return cmd


def smoke(args) -> int:
    """Camera-only validation of the recording path (no robot, no teleop)."""
    import time

    import cv2

    cams = load_camera_map()
    out_dir = DATASETS_DIR / f"smoke_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (640, 360)
    caps = {}
    crops = {}
    writers = {}
    try:
        for role, spec in cams.items():
            cap, crop = open_camera(spec, size, logger=print)
            caps[role] = cap
            crops[role] = crop
            path = out_dir / f"{role}.mp4"
            writers[role] = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        print(f"[smoke] recording 3s from {sorted(caps)} at "
              f"{size[0]}x{size[1]} -> {out_dir}")
        t_end = time.time() + 3.0
        frames = 0
        while time.time() < t_end:
            for role, cap in caps.items():
                ok, frame = cap.read()
                if ok:
                    if crops[role]:
                        l, t, w, h = crops[role]
                        frame = frame[t:t + h, l:l + w]
                    writers[role].write(frame)
            frames += 1
            time.sleep(1.0 / 30)
        print(f"[smoke] wrote ~{frames} frames per camera")
    finally:
        for w in writers.values():
            w.release()
        for cap in caps.values():
            cap.release()
    for role in caps:
        p = out_dir / f"{role}.mp4"
        assert p.exists() and p.stat().st_size > 0, f"{p} missing/empty"
    print(f"[smoke] PASS — videos in {out_dir}")
    return 0


def crop_contract(args) -> int:
    """Write datasets/<name>_c360/: copy of the dataset with every episode
    video center-cropped 640x480 -> 640x360 (the exact crop the runtime
    applies before feeding Cosmos3 policies)."""
    import cv2
    import numpy as np

    src = DATASETS_DIR / args.name
    dst = DATASETS_DIR / f"{args.name}_c360"
    if not src.exists():
        print(f"[crop] source dataset {src} not found — record first")
        return 1
    if dst.exists():
        print(f"[crop] {dst} already exists — delete it to re-derive")
        return 1
    print(f"[crop] {src} -> {dst}")
    shutil.copytree(src, dst)
    videos = sorted(dst.rglob("*.mp4"))
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok:
            print(f"[crop] WARN could not read {vid}")
            cap.release()
            continue
        h, w = frame.shape[:2]
        if (w, h) == (640, 360):
            cap.release()
            continue  # already at contract
        assert w == 640 and h == 480, f"{vid} is {w}x{h}, expected 640x480"
        tmp = vid.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (640, 360))
        count = 0
        while ok:
            writer.write(frame[60:420, 0:640])  # center crop rows 60..420
            ok, frame = cap.read()
            count += 1
        writer.release()
        cap.release()
        tmp.replace(vid)
        print(f"[crop] {vid.relative_to(dst)}: {n}->{count} frames, 640x480->640x360")
    print(f"[crop] PASS — Cosmos3-contract copy at {dst} "
          f"({len(videos)} video(s) processed)")
    return 0


def parse_args():
    ap = argparse.ArgumentParser(
        description="SO-101 dataset recording rig (stable camera references)")
    ap.add_argument("mode", nargs="?", default="record",
                    choices=["record", "smoke", "crop"],
                    help="record: full teleop recording; smoke: camera-only "
                         "3s validation; crop: only run the --crop-contract step")
    ap.add_argument("--name", default="so101-demos",
                    help="dataset name (dir under lerobot-splunk/datasets/)")
    ap.add_argument("--repo-id", default=None,
                    help="hub repo id (default vlad/<name>; push_to_hub=false)")
    ap.add_argument("--teleop", default="so101_leader",
                    choices=["so101_leader", "keyboard"])
    ap.add_argument("--robot-port", default="/dev/ttyACM0")
    ap.add_argument("--leader-port", default="/dev/ttyACM1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--episode-time-s", type=int, default=20)
    ap.add_argument("--reset-time-s", type=int, default=5)
    ap.add_argument("--task", default="move the lego block")
    ap.add_argument("--crop-contract", action="store_true",
                    help="after recording, derive the 640x360 copy for Cosmos3")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.mode == "smoke":
        sys.exit(smoke(args))
    if args.mode == "crop":
        sys.exit(crop_contract(args))
    cams = load_camera_map()
    print(f"[record] cameras: {cams}")
    cmd = build_record_cmd(args, cams)
    print("[record] running:\n  " + " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"[record] lerobot-record exited {rc}")
        sys.exit(rc)
    if args.crop_contract:
        sys.exit(crop_contract(args))


if __name__ == "__main__":
    main()
