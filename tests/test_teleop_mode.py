#!/usr/bin/env python3
"""
Off-rig tests for hand_source.py + teleop_mode.py (pure numpy logic —
no robot, camera, torch, or lerobot imports).

Run:  python3 -m pytest tests/test_teleop_mode.py
  or: python3 tests/test_teleop_mode.py
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hand_source import (HandState, SimHandSource, UdpHandSource,
                         landmarks_to_hand_state)
from teleop_mode import (AXIS_MAP, MOTOR_NAMES, HandTeleopController,
                         TeleopConfig, fk_wrist, ik_wrist, pose_to_rad,
                         rad_to_pose)

ZERO_POSE = {m: 0.0 for m in MOTOR_NAMES}


def hand(palm=(0.0, 0.30, 0.22), pinch=0.0, grab=0.0, pitch=0.0, roll=0.0,
         present=True):
    return HandState(present=present, palm=np.array(palm, dtype=float),
                     pitch=pitch, roll=roll, pinch=pinch, grab=grab,
                     stamp=time.monotonic(), source="test")


# ── HandState / sources ──────────────────────────────────────────────
def test_hand_state_json_round_trip():
    s = hand(palm=(0.1, 0.3, 0.2), pinch=0.4, grab=0.1, pitch=0.2, roll=-0.1)
    back = HandState.from_json(s.to_json())
    assert back.present and back.source == "test"
    assert np.allclose(back.palm, s.palm)
    assert abs(back.pinch - 0.4) < 1e-9 and abs(back.roll + 0.1) < 1e-9


def test_sim_source_moves_and_pulses():
    src = SimHandSource()
    a = src.get()
    assert a.present and a.source == "sim"
    palms = [src.get().palm for _ in range(3)]
    assert all(p.shape == (3,) for p in palms)
    assert 0.0 <= a.pinch <= 1.0 and a.grab in (0.0, 1.0)


def test_udp_source_round_trip_and_staleness():
    import socket
    src = UdpHandSource(port=18791, stale_s=0.3)
    try:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.sendto(hand(pinch=0.7).to_json().encode(),
                        ("127.0.0.1", 18791))
            time.sleep(0.15)
        except PermissionError:
            # Sandboxed environments may forbid UDP sends entirely; fall
            # back to injecting the parsed state so get()/staleness are
            # still exercised (the wire path itself is then unverified).
            print("  note: UDP send blocked here — injecting state directly")
            src._latest = HandState.from_json(hand(pinch=0.7).to_json())
            src._latest.stamp = time.monotonic()
        got = src.get()
        assert got.present and abs(got.pinch - 0.7) < 1e-9
        time.sleep(0.4)  # let it go stale
        assert not src.get().present
    finally:
        src.close()


# ── Landmark geometry ────────────────────────────────────────────────
def _open_hand():
    lm = np.zeros((21, 3))
    coords = {
        0: (0.50, 0.75), 1: (0.42, 0.68), 2: (0.36, 0.60), 3: (0.31, 0.53),
        4: (0.27, 0.46), 5: (0.44, 0.52), 6: (0.43, 0.40), 7: (0.425, 0.32),
        8: (0.42, 0.25), 9: (0.52, 0.50), 10: (0.52, 0.36), 11: (0.52, 0.27),
        12: (0.52, 0.19), 13: (0.60, 0.52), 14: (0.605, 0.39),
        15: (0.61, 0.31), 16: (0.61, 0.24), 17: (0.67, 0.55),
        18: (0.685, 0.45), 19: (0.695, 0.38), 20: (0.70, 0.32),
    }
    for i, (x, y) in coords.items():
        lm[i] = (x, y, 0.0)
    return lm


def test_landmarks_open_hand():
    s = landmarks_to_hand_state(_open_hand())
    assert s.present
    assert s.pinch < 0.2, f"open hand pinch {s.pinch}"
    assert s.grab < 0.2, f"open hand grab {s.grab}"
    assert s.palm.shape == (3,) and np.all(np.isfinite(s.palm))


def test_landmarks_pinch():
    lm = _open_hand()
    lm[4] = (0.415, 0.26, 0.0)  # thumb tip onto index tip
    s = landmarks_to_hand_state(lm)
    assert s.pinch > 0.8, f"pinch {s.pinch}"


def test_landmarks_fist():
    lm = _open_hand()
    for tip, xy in ((8, (0.47, 0.66)), (12, (0.52, 0.64)),
                    (16, (0.57, 0.66)), (20, (0.615, 0.68))):
        lm[tip] = (*xy, 0.0)
    s = landmarks_to_hand_state(lm)
    assert s.grab > 0.7, f"fist grab {s.grab}"


# ── Kinematics ───────────────────────────────────────────────────────
def test_fk_zero_pose_plausible():
    w = fk_wrist([0.0, 0.0, 0.0])
    assert np.allclose(w, [0.2321, -0.0183, 0.2344], atol=1e-3)
    assert 0.10 < float(np.linalg.norm(w[:2])) < 0.40


def test_ik_round_trips():
    for q in ([0.3, -0.4, 0.5], [-0.5, 0.3, -0.6], [0.0, -1.0, 1.2],
              [0.8, 0.2, 0.9]):
        target = fk_wrist(q)
        solved = ik_wrist(target, np.array(q) + 0.15)
        err = float(np.linalg.norm(fk_wrist(solved) - target))
        assert err < 2e-3, f"q={q} err {err * 1000:.2f} mm"


def test_ik_respects_limits():
    solved = ik_wrist(np.array([2.0, 0.0, 2.0]), np.zeros(3))
    for i, name in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex")):
        from teleop_mode import _CHAIN
        lo, hi = _CHAIN[name]["limits"]
        assert lo - 1e-9 <= solved[i] <= hi + 1e-9


def test_pos_rad_round_trip():
    pose = {"shoulder_pan": 31.83, "shoulder_lift": -15.9, "elbow_flex": 0.0}
    back = rad_to_pose(pose_to_rad(pose))
    for k, v in pose.items():
        assert abs(back[k] - v) < 1e-6


# ── Controller state machine ─────────────────────────────────────────
def test_anchor_frame_no_jump_then_static():
    ctl = HandTeleopController()
    assert ctl.update(hand(), dict(ZERO_POSE)) is None  # anchoring frame
    out = ctl.update(hand(), dict(ZERO_POSE))
    assert out is not None
    for m in MOTOR_NAMES:
        assert abs(out[m] - ZERO_POSE[m]) < 1.0, f"{m} jumped to {out[m]}"


def test_hand_motion_maps_to_wrist():
    ctl = HandTeleopController()
    pose = dict(ZERO_POSE)
    ctl.update(hand(), pose)
    moved = hand(palm=(0.10, 0.30, 0.22))  # +0.10 m hand x
    out = None
    for _ in range(30):  # closed loop: servos reach each command
        out = ctl.update(moved, pose)
        assert out is not None
        pose = out
    w0, w1 = fk_wrist(pose_to_rad(ZERO_POSE)), fk_wrist(pose_to_rad(pose))
    expected = AXIS_MAP @ np.array([0.10, 0.0, 0.0]) * 0.5
    assert np.linalg.norm((w1 - w0) - expected) < 0.01, \
        f"wrist delta {w1 - w0}, expected ~{expected}"


def test_hand_loss_freezes():
    ctl = HandTeleopController()
    ctl.update(hand(), dict(ZERO_POSE))
    assert ctl.update(hand(present=False), dict(ZERO_POSE)) is None
    # reappearance re-anchors (no jump)
    assert ctl.update(hand(), dict(ZERO_POSE)) is None


def test_fist_toggles_pause():
    ctl = HandTeleopController()
    pose = dict(ZERO_POSE)
    ctl.update(hand(), pose)
    assert ctl.update(hand(grab=1.0), pose) is None and ctl.paused
    assert ctl.update(hand(), pose) is None  # still paused, open hand
    assert ctl.update(hand(grab=1.0), pose) is None and not ctl.paused
    assert ctl.update(hand(), pose) is None  # re-anchor frame
    assert ctl.update(hand(), pose) is not None  # tracking again


def test_gripper_lock_and_catchup():
    ctl = HandTeleopController()
    pose = dict(ZERO_POSE)  # gripper at 0
    ctl.update(hand(pinch=1.0), pose)  # anchor with pinch fully closed
    assert ctl.grip_locked
    out = ctl.update(hand(pinch=1.0), pose)
    assert out["gripper"] == 0.0  # locked: holds current gripper
    out = ctl.update(hand(pinch=0.05), pose)  # implied 5, within band of 0
    assert not ctl.grip_locked
    assert abs(out["gripper"] - 5.0) < 1e-6


def test_step_cap():
    ctl = HandTeleopController()
    pose = dict(ZERO_POSE)
    ctl.update(hand(), pose)
    out = ctl.update(hand(palm=(1.0, 1.3, 1.2)), pose)  # teleport the hand
    assert out is not None
    for m in MOTOR_NAMES:
        assert abs(out[m] - pose[m]) <= ctl.cfg.max_step_pos + 1e-9, m


def test_reach_clamp():
    ctl = HandTeleopController()
    pose = dict(ZERO_POSE)
    ctl.update(hand(), pose)
    far = hand(palm=(0.0, 1.30, 0.22))  # 1 m deeper than the anchor
    for _ in range(60):
        out = ctl.update(far, pose)
        pose = out
    w = fk_wrist(pose_to_rad(pose))
    assert float(np.linalg.norm(w[:2])) <= ctl.cfg.r_max + 0.01


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                failures += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{failures} failure(s)")
    raise SystemExit(1 if failures else 0)
