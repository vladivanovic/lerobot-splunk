#!/usr/bin/env python3
"""
Hand-following teleop for the SO-101: HandState in, arm pose out.

Design follows the interaction model of Jordaine777/so101-leap-teleop
(relative "clutch" control, split IK/wrist, fist pause, gripper lock),
rebuilt on this repo's conventions (.pos units, clamp at send time,
numpy only):

  - RELATIVE control: when a hand (re)appears, the current hand position
    and the current wrist position become anchors. The wrist target is
    anchor_wrist + (hand - anchor_hand) * scale, axis-mapped. The arm
    never jumps to the hand; it copies hand MOVEMENT.
  - SPLIT control: a 3-joint IK (shoulder_pan / shoulder_lift /
    elbow_flex) places the WRIST; wrist_flex / wrist_roll copy the
    hand's pitch / roll relative to their anchors; pinch drives the
    gripper.
  - FIST toggles pause (edge-triggered). While paused — or whenever the
    hand is lost — update() returns None: nothing is sent, the arm
    freezes, and the gripper keeps its last command (it never drops
    what it is holding because tracking hiccupped).
  - GRIPPER LOCK: on re-anchor, if the pinch-implied gripper position
    is far from the actual gripper, the gripper stays locked at its
    current position until the pinch catches up — then control hands
    over smoothly.

Kinematics: the chain constants below are transcribed from the official
SO-101 URDF (TheRobotStudio/SO-ARM100, Simulation/SO101/
so101_new_calib.urdf — the same URDF LeRobot's new-calib SO-101 uses).
FK composes the URDF joint transforms directly; IK is damped
least-squares on the wrist point. FK/IK are unit-tested for internal
consistency (tests/test_teleop_mode.py).

ON-RIG CALIBRATION (expected, same ritual as the reference project's
SIGN/OFFSET table — tune once, on the hardware):
  - POS_PER_RAD: .pos units per radian. Default 100/pi assumes the
    LeRobot calibration maps +/-100 .pos to +/-180 deg. Verify: command
    one joint +10 .pos and measure the physical angle change.
  - JOINT_SIGNS: URDF direction vs LeRobot direction, per joint.
  - AXIS_MAP: which hand axis drives which robot axis, with signs.
    If a direction feels mirrored, flip the matching entry.
  - Zero alignment: FK assumes .pos 0 == URDF zero, which is the
    new-calib URDF's design intent; verify against a known pose.
"""

import math
from dataclasses import dataclass, field

import numpy as np

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
IK_JOINTS = MOTOR_NAMES[:3]

# ── SO-101 chain (so101_new_calib.urdf) ──────────────────────────────
# (xyz, rpy) fixed transform per joint, applied BEFORE the joint's own
# rotation about its local z axis (every SO-101 joint axis is +z in its
# frame). The wrist point is the wrist_flex joint origin.
_CHAIN = {
    "shoulder_pan":  dict(xyz=(0.0388353, 0.0, 0.0624),
                          rpy=(math.pi, 0.0, -math.pi),
                          limits=(-1.91986, 1.91986)),
    "shoulder_lift": dict(xyz=(-0.0303992, -0.0182778, -0.0542),
                          rpy=(-math.pi / 2, -math.pi / 2, 0.0),
                          limits=(-1.74533, 1.74533)),
    "elbow_flex":    dict(xyz=(-0.11257, -0.028, 0.0),
                          rpy=(0.0, 0.0, math.pi / 2),
                          limits=(-1.69, 1.69)),
}
_WRIST_FLEX_XYZ = np.array([-0.1349, 0.0052, 0.0])


def _rot_rpy(rpy) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> rotation matrix Rz*Ry*Rx."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Pre-composed fixed transforms: T = [R | xyz]
_FIXED = {}
for _name, _spec in _CHAIN.items():
    _T = np.eye(4)
    _T[:3, :3] = _rot_rpy(_spec["rpy"])
    _T[:3, 3] = _spec["xyz"]
    _FIXED[_name] = _T


def fk_wrist(q_rad) -> np.ndarray:
    """Wrist point (wrist_flex origin) in the base frame, metres.

    q_rad: (shoulder_pan, shoulder_lift, elbow_flex) in radians, URDF
    convention."""
    q = np.asarray(q_rad, dtype=float)
    m = np.eye(4)
    for i, name in enumerate(IK_JOINTS):
        rot = np.eye(4)
        rot[:3, :3] = _rot_z(float(q[i]))
        m = m @ _FIXED[name] @ rot
    wrist = m @ np.append(_WRIST_FLEX_XYZ, 1.0)
    return wrist[:3]


def ik_wrist(target_xyz, seed_rad, iters: int = 24) -> np.ndarray:
    """Damped least-squares IK for the wrist point. Returns joint radians
    clamped to the URDF limits; converges to ~sub-mm on reachable targets
    and degrades gracefully (best effort) on unreachable ones."""
    target = np.asarray(target_xyz, dtype=float)
    q = np.asarray(seed_rad, dtype=float).copy()
    lo = np.array([_CHAIN[n]["limits"][0] for n in IK_JOINTS])
    hi = np.array([_CHAIN[n]["limits"][1] for n in IK_JOINTS])
    q = np.clip(q, lo, hi)
    eps = 1e-6
    for _ in range(iters):
        pos = fk_wrist(q)
        err = target - pos
        if float(np.linalg.norm(err)) < 2e-4:
            break
        jac = np.zeros((3, 3))
        for i in range(3):
            dq = np.zeros(3)
            dq[i] = eps
            jac[:, i] = (fk_wrist(q + dq) - fk_wrist(q - dq)) / (2 * eps)
        # DLS step: dq = J^T (J J^T + lambda^2 I)^-1 err
        lam2 = 0.05 ** 2
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(3), err)
        step = float(np.max(np.abs(dq)))
        if step > 0.2:
            dq *= 0.2 / step
        q = np.clip(q + dq, lo, hi)
    return q


# ── .pos <-> radian conversion (CALIBRATION — see module docstring) ──
POS_PER_RAD = 100.0 / math.pi
JOINT_SIGNS = {name: 1.0 for name in MOTOR_NAMES}


def pose_to_rad(pose: dict) -> np.ndarray:
    return np.array([JOINT_SIGNS[n] * float(pose.get(n, 0.0)) / POS_PER_RAD
                     for n in IK_JOINTS])


def rad_to_pose(q_rad) -> dict:
    return {n: JOINT_SIGNS[n] * float(q_rad[i]) * POS_PER_RAD
            for i, n in enumerate(IK_JOINTS)}


# ── Teleop controller ────────────────────────────────────────────────
# Hand frame (x right, y away from user, z up) -> robot base frame.
# DEFAULT first guess: hand away -> robot +x (reach out), hand right ->
# robot -y, hand up -> robot +z. Flip entries on the rig if mirrored.
AXIS_MAP = np.array([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
])


@dataclass
class TeleopConfig:
    scale: float = 0.5            # hand motion -> wrist motion
    smooth: float = 0.35          # EMA factor per tick on the wrist target
    max_step_pos: float = 6.0     # per-tick per-joint cap, .pos units
    r_min: float = 0.10           # wrist reach clamp, metres (radial)
    r_max: float = 0.40
    z_min: float = 0.02           # wrist height clamp, metres
    z_max: float = 0.45
    grip_open: float = 0.0        # gripper .pos at pinch 0
    grip_closed: float = 100.0    # gripper .pos at pinch 1
    grip_catchup_band: float = 8.0  # .pos; lock releases inside this
    grab_on: float = 0.7          # fist detection thresholds (hysteresis)
    grab_off: float = 0.3
    axis_map: np.ndarray = field(default_factory=lambda: AXIS_MAP.copy())


class HandTeleopController:
    """Stateful HandState -> pose mapper. Pure logic; the runtime owns
    the loop, the arm, and telemetry. update() returns a full pose dict
    to send, or None to send nothing (frozen / anchored / paused)."""

    def __init__(self, config: TeleopConfig | None = None):
        self.cfg = config or TeleopConfig()
        self.paused = False
        self.grip_locked = False
        self._anchored = False
        self._grab_armed = True
        self._anchor_hand = np.zeros(3)
        self._anchor_wrist = np.zeros(3)
        self._anchor_flex = 0.0
        self._anchor_roll = 0.0
        self._anchor_pitch = 0.0
        self._anchor_hand_roll = 0.0
        self._smooth_wrist = np.zeros(3)

    # -- internals -----------------------------------------------------
    def _anchor(self, hand, current_pose: dict):
        self._anchor_hand = np.asarray(hand.palm, dtype=float).copy()
        self._anchor_wrist = fk_wrist(pose_to_rad(current_pose))
        self._smooth_wrist = self._anchor_wrist.copy()
        self._anchor_flex = float(current_pose.get("wrist_flex", 0.0))
        self._anchor_roll = float(current_pose.get("wrist_roll", 0.0))
        self._anchor_pitch = float(hand.pitch)
        self._anchor_hand_roll = float(hand.roll)
        implied = self._gripper_from_pinch(hand.pinch)
        self.grip_locked = abs(implied - float(
            current_pose.get("gripper", 0.0))) > self.cfg.grip_catchup_band
        self._anchored = True

    def _gripper_from_pinch(self, pinch: float) -> float:
        p = max(0.0, min(1.0, pinch))
        return self.cfg.grip_open + p * (self.cfg.grip_closed
                                         - self.cfg.grip_open)

    def _clamp_reach(self, wrist: np.ndarray) -> np.ndarray:
        out = wrist.copy()
        radial = float(np.linalg.norm(out[:2]))
        if radial > self.cfg.r_max:
            out[:2] *= self.cfg.r_max / radial
        elif radial < self.cfg.r_min and radial > 1e-9:
            out[:2] *= self.cfg.r_min / radial
        out[2] = max(self.cfg.z_min, min(self.cfg.z_max, out[2]))
        return out

    # -- main entry ------------------------------------------------------
    def update(self, hand, current_pose: dict) -> dict | None:
        cfg = self.cfg

        if not hand.present:
            self._anchored = False
            return None  # hand lost: freeze (gripper holds — nothing sent)

        # Fist toggles pause, edge-triggered with hysteresis.
        if hand.grab > cfg.grab_on and self._grab_armed:
            self._grab_armed = False
            self.paused = not self.paused
            self._anchored = False
            return None
        if hand.grab < cfg.grab_off:
            self._grab_armed = True
        if self.paused:
            return None

        if not self._anchored:
            self._anchor(hand, current_pose)
            return None  # anchoring frame: no motion (the no-jump rule)

        # Wrist target: relative, scaled, axis-mapped, reach-clamped,
        # then smoothed (EMA) before IK.
        delta = cfg.axis_map @ (np.asarray(hand.palm, dtype=float)
                                - self._anchor_hand) * cfg.scale
        target = self._clamp_reach(self._anchor_wrist + delta)
        self._smooth_wrist += (target - self._smooth_wrist) * cfg.smooth

        q = ik_wrist(self._smooth_wrist, pose_to_rad(current_pose))
        pose = dict(current_pose)
        pose.update(rad_to_pose(q))

        # Wrist orientation copies the hand, relative to the anchors.
        d_pitch = float(hand.pitch) - self._anchor_pitch
        d_roll = (float(hand.roll) - self._anchor_hand_roll + math.pi) \
            % (2 * math.pi) - math.pi
        pose["wrist_flex"] = self._anchor_flex + d_pitch * POS_PER_RAD
        pose["wrist_roll"] = self._anchor_roll + d_roll * POS_PER_RAD

        # Gripper: pinch-driven, unless locked (then hold until catch-up).
        implied = self._gripper_from_pinch(hand.pinch)
        if self.grip_locked:
            if abs(implied - float(current_pose.get("gripper", 0.0))) \
                    <= cfg.grip_catchup_band:
                self.grip_locked = False
                pose["gripper"] = implied
            else:
                pose["gripper"] = float(current_pose.get("gripper", 0.0))
        else:
            pose["gripper"] = implied

        # Per-tick step cap on every joint (defence in depth on top of
        # the robot's own max_relative_target at send time).
        for name in MOTOR_NAMES:
            cur = float(current_pose.get(name, 0.0))
            delta_pos = float(pose.get(name, cur)) - cur
            if abs(delta_pos) > cfg.max_step_pos:
                pose[name] = cur + math.copysign(cfg.max_step_pos, delta_pos)
        return pose
