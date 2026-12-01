"""Stable camera references for the SO-101 rig.

/dev/videoN indices are re-enumerated on every reboot or re-plug — never
store them. camera_map.json pins each ROLE ("top", "wrist") to a
/dev/v4l/by-id symlink (device-serial-pinned: stable across reboots AND
port moves). Edit camera_map.json when camera hardware changes, and
re-check with:

    v4l2-ctl --list-devices
"""
import json
import os

_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "camera_map.json")


def load_camera_map(path: str | None = None) -> dict:
    with open(path or _MAP_PATH) as f:
        return json.load(f)


def resolve_camera(spec, camera_map: dict | None = None):
    """Resolve a camera spec to a cv2.VideoCapture argument.

    Accepts: an int index, a '/dev/...' device path, or a role key
    ("top", "wrist") looked up in camera_map.json. Digit strings are
    treated as indices for CLI convenience.
    """
    if isinstance(spec, int):
        return spec
    s = str(spec).strip()
    if s.startswith("/dev/"):
        return s
    if s.isdigit():
        return int(s)
    camera_map = camera_map if camera_map is not None else load_camera_map()
    if s not in camera_map:
        raise ValueError(
            f"unknown camera role {s!r} (known: {sorted(camera_map)}); "
            "pass an int index, a /dev path, or add the role to camera_map.json")
    path = camera_map[s]
    if not os.path.exists(path):
        raise RuntimeError(
            f"camera role {s!r} -> {path} does not exist. The camera may be "
            "unplugged or the map is stale. Run: v4l2-ctl --list-devices, "
            "then update camera_map.json")
    return path


def open_camera(spec, capture_size=(640, 360), logger=print):
    """Open one camera (role/index/path) and probe the DELIVERED size.

    UVC drivers silently fall back to the nearest supported mode (the wrist
    Arducam has no 640x360 and delivers 640x480) — so read back what the
    driver actually gives and center-crop to the requested capture_size
    instead of feeding a policy a squashed frame. Shared by the runtime,
    the dataset recorder and the camera page so all three see identical
    pixels (train/serve consistency).

    Returns (VideoCapture, crop_or_None); raises RuntimeError on unfixable
    mismatches. Single source of truth for the camera contract.
    """
    import cv2
    dev = resolve_camera(spec)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"camera {dev} failed to start")
    got = (frame.shape[1], frame.shape[0])
    want = (capture_size[0], capture_size[1])
    crop = None
    if got != want:
        if got[0] >= want[0] and got[1] >= want[1]:
            l = (got[0] - want[0]) // 2
            t = (got[1] - want[1]) // 2
            crop = (l, t, want[0], want[1])
            logger(f"camera {dev} has no {want[0]}x{want[1]} mode — delivering "
                   f"{got[0]}x{got[1]}, center-cropping to {want[0]}x{want[1]}")
        else:
            cap.release()
            raise RuntimeError(
                f"camera {dev} delivers {got[0]}x{got[1]}, which cannot produce "
                f"the required {want[0]}x{want[1]} — check v4l2-ctl "
                f"--list-devices and camera_map.json")
    _assert_not_black(cap, dev, logger)
    logger(f"camera {dev} OK {got[0]}x{got[1]}")
    return cap, crop


def _assert_not_black(cap, dev, logger=print):
    """Reject cameras delivering (near-)black streams.

    The rig's BRIO color sensor failed by outputting pure-black MJPEG frames
    while the device negotiated fine — every probe succeeded, every frame
    ~0.0 mean. A black 'working' camera silently poisons datasets and the
    vision pipeline, so open_camera fails LOUDLY instead."""
    import numpy as np

    means = []
    for _ in range(10):
        ok, frame = cap.read()
        if ok:
            means.append(float(np.asarray(frame).mean()))
    if len(means) >= 5 and sum(means) / len(means) < 1.0:
        cap.release()
        raise RuntimeError(
            f"camera {dev} delivers near-black frames (mean brightness "
            f"{sum(means) / len(means):.2f} over {len(means)} frames). Most "
            "likely an unlit scene or lens cover — shine a light at the "
            "lens and retry. If still black in a lit room: USB reseat, or "
            "sensor failure.")


def crop_frame(frame, crop):
    """Apply an open_camera() crop rect (no-op when crop is None)."""
    if crop:
        l, t, w, h = crop
        return frame[t:t + h, l:l + w]
    return frame
