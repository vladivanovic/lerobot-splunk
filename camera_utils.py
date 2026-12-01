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
