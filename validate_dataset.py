#!/usr/bin/env python3
"""
Dataset contract pre-flight for SO-101 training / eval.

Contract drift has bitten this project three times (GR00T-era camera
names, the SO101-init lineage mismatch, the old lego dataset matching
neither current contract). This checker validates a LeRobot dataset
against the contract a consumer expects BEFORE a training run or an
eval burns time on it:

  - expected camera keys present (default: top + wrist)
  - recorded frames can produce the inference crop (default 640x360,
    center-cropped — recorded frames must be at least that large)
  - action and observation.state dims (default 6)
  - episode count / lengths / fps summary
  - sample frames (first / middle / last of episode 0) dumped as PNGs
    for an eyeball check — catches swapped cameras and covered lenses
    that no shape check ever will

Exit code 0 = contract satisfied, 1 = at least one FAIL.
The old lego-block-2cam-2 dataset is the built-in negative test: it
should FAIL here (up/front/wrist keys, discontinued front camera).

Usage (lerobot07 env):
  /home/vlad/venvs/lerobot07/bin/python validate_dataset.py \
    --dataset-root /home/vlad/datasets/<name>
  # or --repo-id <hf dataset id>; --cameras top,wrist to override
"""

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

_failures = 0


def check(ok: bool, label: str, detail: str = ""):
    global _failures
    status = "PASS" if ok else "FAIL"
    if not ok:
        _failures += 1
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))


def info(label: str, detail: str = ""):
    print(f"[INFO] {label}" + (f" — {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser(description="Validate a LeRobot dataset "
                                             "against the SO-101 contract")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--cameras", default="top,wrist",
                    help="expected camera role keys, comma-separated")
    ap.add_argument("--target-width", type=int, default=640,
                    help="inference crop width the frames must support")
    ap.add_argument("--target-height", type=int, default=360,
                    help="inference crop height the frames must support")
    ap.add_argument("--action-dim", type=int, default=6)
    ap.add_argument("--dump-dir", default=None,
                    help="where to write sample frame PNGs "
                         "(default: ./dataset_samples/<dataset name>)")
    args = ap.parse_args()

    if not args.dataset_root and not args.repo_id:
        ap.error("one of --dataset-root or --repo-id is required")

    from lerobot.datasets.lerobot_dataset import (
        LeRobotDataset,
        LeRobotDatasetMetadata,
    )

    meta = LeRobotDatasetMetadata(repo_id=args.repo_id or "local",
                                  root=args.dataset_root)
    features = meta.features
    expected_cams = [c.strip() for c in args.cameras.split(",") if c.strip()]

    info("dataset", f"{meta.total_episodes} episode(s), "
                    f"{meta.total_frames} frame(s), fps={meta.fps}")

    # ── camera keys + frame geometry ──────────────────────────────────
    for cam in expected_cams:
        key = f"observation.images.{cam}"
        feat = features.get(key)
        check(feat is not None, f"camera '{cam}' present",
              "" if feat is not None else f"missing feature {key}; "
              f"found: {[k for k in features if 'images' in k]}")
        if feat is None:
            continue
        shape = feat.get("shape") or []
        # LeRobot image/video feature shapes are (height, width, channels)
        if len(shape) == 3:
            h, w = int(shape[0]), int(shape[1])
            check(w >= args.target_width and h >= args.target_height,
                  f"camera '{cam}' frame {w}x{h} can center-crop to "
                  f"{args.target_width}x{args.target_height}",
                  "" if (w >= args.target_width and h >= args.target_height)
                  else "recorded frames are smaller than the inference crop")
        else:
            check(False, f"camera '{cam}' shape parseable",
                  f"unexpected shape {shape}")

    # ── action / state dims ───────────────────────────────────────────
    for key, label in (("action", "action"), ("observation.state", "state")):
        feat = features.get(key)
        if feat is None:
            check(False, f"{label} feature present", f"missing {key}")
            continue
        shape = feat.get("shape") or []
        dim = int(shape[0]) if len(shape) == 1 else -1
        check(dim == args.action_dim, f"{label} dim == {args.action_dim}",
              f"got shape {shape}")

    # ── episode lengths ───────────────────────────────────────────────
    try:
        lengths = meta.episodes["length"] if meta.episodes is not None else []
        lengths = [int(x) for x in lengths]
        if lengths:
            info("episode lengths",
                 f"min {min(lengths)}, max {max(lengths)}, "
                 f"mean {sum(lengths) / len(lengths):.0f} frames")
            check(min(lengths) > 0, "no empty episodes")
    except Exception as e:
        info("episode lengths", f"unavailable ({e})")

    # ── task strings ──────────────────────────────────────────────────
    try:
        tasks = meta.tasks
        names = list(tasks.index) if hasattr(tasks, "index") else list(tasks)
        info("tasks", ", ".join(str(t) for t in names[:5])
             + (" ..." if len(names) > 5 else ""))
    except Exception:
        pass

    # ── sample frames for the eyeball check ───────────────────────────
    ds = LeRobotDataset(repo_id=args.repo_id or "local",
                        root=args.dataset_root)
    name = Path(args.dataset_root).name if args.dataset_root \
        else args.repo_id.replace("/", "_")
    dump_dir = Path(args.dump_dir) if args.dump_dir \
        else _SCRIPT_DIR / "dataset_samples" / name
    dump_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
        import numpy as np

        def to_image(tensor):
            arr = tensor.detach().cpu().numpy() \
                if hasattr(tensor, "detach") else np.asarray(tensor)
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            return Image.fromarray(arr)

        try:
            ep0_len = int(ds.episode_data_index["to"][0])
        except (AttributeError, KeyError, TypeError):
            # lerobot 0.7.0: episode bounds live on ds.meta.episodes
            row = ds.meta.episodes[0]
            ep0_len = int(row["dataset_to_index"]) - int(row["dataset_from_index"])
        picks = {"first": 0, "middle": ep0_len // 2, "last": ep0_len - 1}
        dumped = 0
        for cam in expected_cams:
            key = f"observation.images.{cam}"
            if key not in features:
                continue
            for tag, idx in picks.items():
                out = dump_dir / f"{cam}_{tag}.png"
                to_image(ds[idx][key]).save(out)
                dumped += 1
        if dumped:
            info("sample frames", f"episode 0 first/middle/last per camera "
                                  f"({dumped} pngs) written to {dump_dir} — "
                                  f"eyeball them: right camera, right way up, "
                                  f"not black")
        else:
            info("sample frames", "nothing dumped — no expected camera "
                                  "feature exists in the dataset")
    except Exception as e:
        check(False, "sample frame dump", str(e))

    print(f"\n{'CONTRACT OK' if _failures == 0 else 'CONTRACT FAILED'}"
          f" ({_failures} failure(s))")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
