#!/usr/bin/env python3
"""
One-page rig readiness check for the SO-101 / Cosmos3-Edge stack.

Bundles every "is the rig actually ready?" check that was previously
discovered the hard way, and prints a single PASS/FAIL page:

  1. LeRobot >= 0.7.0 and the cosmos3_edge policy type registered
  2. camera_map.json loads; every role resolves to an existing device
     (--with-cameras also opens each camera and reads a real frame,
     which exercises the black-stream guard)
  3. --policy-path checkpoint's config type is cosmos3_edge
  4. Splunk HEC health (SKIP if SPLUNK_HEC_TOKEN is not in the env)
  5. tests/test_rig_state.py guards, if present

Exit code 0 = ready, 1 = at least one FAIL (SKIPs don't fail the run).

Usage (lerobot07 env, from the repo root):
  /home/vlad/venvs/lerobot07/bin/python rig_check.py \
    --policy-path /path/to/checkpoint --with-cameras
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

_results = []


def report(status: str, label: str, detail: str = ""):
    _results.append(status)
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))


def check_lerobot():
    try:
        import lerobot
        version = getattr(lerobot, "__version__", "?")
        parts = tuple(int(p) for p in str(version).split(".")[:2]
                      if p.isdigit())
        if parts and parts >= (0, 7):
            report("PASS", f"LeRobot {version} >= 0.7.0")
        else:
            report("FAIL", f"LeRobot {version} >= 0.7.0",
                   "cosmos3_edge is not registered before 0.7.0 — "
                   "use the lerobot07 venv")
            return
        from lerobot.policies.factory import get_policy_class
        cls = get_policy_class("cosmos3_edge")
        report("PASS", "cosmos3_edge registered", cls.__name__)
    except Exception as e:
        report("FAIL", "LeRobot / cosmos3_edge check", str(e))


def check_cameras(open_them: bool):
    try:
        from camera_utils import load_camera_map, resolve_camera
        cmap = load_camera_map()
        if not cmap:
            report("FAIL", "camera_map.json", "no roles defined")
            return
        for role in sorted(cmap):
            try:
                path = resolve_camera(role, cmap)
            except Exception as e:
                report("FAIL", f"camera role '{role}' resolves", str(e))
                continue
            report("PASS", f"camera role '{role}' -> {path}")
            if open_them:
                try:
                    from camera_utils import open_camera
                    cap, _crop = open_camera(role, (640, 360),
                                             logger=lambda m: None)
                    cap.release()
                    report("PASS", f"camera '{role}' opens + reads a frame")
                except Exception as e:
                    report("FAIL", f"camera '{role}' opens + reads a frame",
                           str(e))
    except Exception as e:
        report("FAIL", "camera_map.json loads", str(e))


def check_checkpoint(path: str | None):
    if not path:
        report("SKIP", "checkpoint type", "no --policy-path given")
        return
    try:
        from lerobot.configs.policies import PreTrainedConfig
        cfg = PreTrainedConfig.from_pretrained(path)
        if cfg.type == "cosmos3_edge":
            report("PASS", f"checkpoint type is cosmos3_edge", path)
        else:
            report("FAIL", f"checkpoint type is cosmos3_edge",
                   f"{path} has type '{cfg.type}' — the runtime cannot "
                   f"load it (the local SO101-init copy is type 'cosmos3', "
                   f"a cosmos-framework lineage)")
    except Exception as e:
        report("FAIL", "checkpoint loads a config", str(e))


def check_hec():
    token = os.environ.get("SPLUNK_HEC_TOKEN")
    if not token:
        report("SKIP", "Splunk HEC health",
               "SPLUNK_HEC_TOKEN not set in this shell")
        return
    try:
        import requests
        from lerobot_splunk import SPLUNK_HEC_URL
        health = SPLUNK_HEC_URL.rsplit("/event", 1)[0] + "/health"
        r = requests.get(health, headers={"Authorization": f"Splunk {token}"},
                         timeout=5)
        if r.status_code == 200:
            report("PASS", "Splunk HEC health", health)
        else:
            report("FAIL", "Splunk HEC health",
                   f"{health} returned HTTP {r.status_code}")
    except Exception as e:
        report("FAIL", "Splunk HEC health", str(e))


def check_rig_tests():
    test_file = _SCRIPT_DIR / "tests" / "test_rig_state.py"
    if not test_file.exists():
        report("SKIP", "rig-state tests", "tests/test_rig_state.py not found")
        return
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(test_file), "-q"],
            capture_output=True, text=True, timeout=300,
            cwd=str(_SCRIPT_DIR))
        tail = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode == 0:
            report("PASS", "rig-state tests", tail)
        else:
            report("FAIL", "rig-state tests", tail or proc.stderr[-200:])
    except Exception as e:
        report("FAIL", "rig-state tests", str(e))


def main():
    ap = argparse.ArgumentParser(description="SO-101 rig readiness check")
    ap.add_argument("--policy-path", default=None,
                    help="also verify this checkpoint's config type")
    ap.add_argument("--with-cameras", action="store_true",
                    help="actually open each camera and read a frame "
                         "(default: resolution check only)")
    ap.add_argument("--skip-tests", action="store_true",
                    help="skip the rig-state pytest suite")
    args = ap.parse_args()

    print(f"rig check — {_SCRIPT_DIR} — python {sys.version.split()[0]}")
    check_lerobot()
    check_cameras(args.with_cameras)
    check_checkpoint(args.policy_path)
    check_hec()
    if not args.skip_tests:
        check_rig_tests()

    fails = _results.count("FAIL")
    print(f"\n{'READY' if fails == 0 else 'NOT READY'} "
          f"({_results.count('PASS')} pass, {fails} fail, "
          f"{_results.count('SKIP')} skip)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
