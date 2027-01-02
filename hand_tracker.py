#!/usr/bin/env python3
"""
Hand tracker process: camera -> hand landmarks -> HandState -> UDP.

Run this where the tracking camera and models live — normally the
same AGX Orin as the runtime (loopback UDP), though a separate box
(e.g. a desk Mac for a first prototype) works too: the runtime runs
with --hand-source udp and consumes the stream, and the two sides
only share the HandState JSON shape from hand_source.py.

    # camera index 0, streaming to the runtime on the same AGX:
    python hand_tracker.py --camera 0 --send-to 127.0.0.1

    # no camera / no models — stream the scripted hand instead, to
    # exercise the whole chain end to end:
    python hand_tracker.py --simulate --send-to 127.0.0.1

Landmarks come from the MediaPipe Tasks HandLandmarker (current
mediapipe, 1.x — the legacy mp.solutions API was removed, so this file
uses mediapipe.tasks.python.vision.HandLandmarker in VIDEO mode). The
Tasks API needs the model bundle as a separate file:

    mkdir -p models
    curl -L -o models/hand_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

(or pass --download-model once and the tracker fetches it). On Jetson
the stock install may run CPU-only; the model is tiny and the legacy
build measured ~15 Hz on the AGX — re-measure after the switch. The
HandState stream does not care which backend produced the landmarks,
so swapping the landmark engine touches only this file.

Depth anchoring: monocular depth comes from apparent hand size. The
first tracked hand sets depth_ref_scale (its wrist->knuckle distance);
--depth-ref re-captures it. Deltas are what the teleop consumes, so a
rough anchor is fine.
"""

import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from hand_source import HandState, SimHandSource, landmarks_to_hand_state


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/"
             "hand_landmarker.task")
DEFAULT_MODEL = _SCRIPT_DIR / "models" / "hand_landmarker.task"


def ensure_model(model_path: Path, download: bool) -> Path:
    if model_path.is_file():
        return model_path
    if not download:
        raise RuntimeError(
            f"hand landmarker model not found at {model_path} — fetch it:\n"
            f"  mkdir -p {model_path.parent}\n"
            f"  curl -L -o {model_path} {MODEL_URL}\n"
            f"or re-run with --download-model")
    import urllib.request
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[tracker] downloading hand landmarker model -> {model_path}")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


class MediaPipeTracker:
    """MediaPipe Tasks HandLandmarker -> HandState via hand_source geometry."""

    def __init__(self, camera, width: int = 640, height: int = 360,
                 model_path: Path = DEFAULT_MODEL, download_model=False):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.cv2 = cv2
        self.mp = mp
        self.cap = cv2.VideoCapture(camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {camera!r} did not open")
        self.width, self.height = width, height
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(ensure_model(model_path,
                                                  download_model))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts_ms = -1
        self.depth_ref_scale: float | None = None

    def get(self) -> HandState:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return HandState(present=False, source="mediapipe")
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        # VIDEO mode requires strictly increasing timestamps (ms).
        ts_ms = int((time.monotonic() - self._t0) * 1000)
        ts_ms = max(ts_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            return HandState(present=False, source="mediapipe")
        hand = result.hand_landmarks[0]
        lm = np.array([[p.x, p.y, p.z] for p in hand], dtype=float)
        if self.depth_ref_scale is None:
            w, h = self.width, self.height
            scale = float(np.linalg.norm(
                (lm[9] - lm[0]) * np.array([w, h, w])))
            if scale > 1e-6:
                self.depth_ref_scale = scale
                print(f"[tracker] depth anchored: hand scale {scale:.0f}px "
                      f"at the reference distance")
        return landmarks_to_hand_state(
            lm, image_w=self.width, image_h=self.height,
            depth_ref_scale=self.depth_ref_scale, source="mediapipe")

    def close(self):
        self.landmarker.close()
        self.cap.release()


def main():
    ap = argparse.ArgumentParser(description="Hand tracker -> UDP HandState stream")
    ap.add_argument("--camera", default="wrist",
                    help="camera role from camera_map.json (wrist/top), "
                         "index, or /dev path (default wrist)")
    ap.add_argument("--send-to", default="127.0.0.1",
                    help="host running the arm runtime (default localhost)")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--simulate", action="store_true",
                    help="stream the scripted hand (no camera/models)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL),
                    help="hand_landmarker.task path "
                         f"(default {DEFAULT_MODEL})")
    ap.add_argument("--download-model", action="store_true",
                    help="download the model bundle if it is missing")
    args = ap.parse_args()

    if args.simulate:
        tracker = SimHandSource()
        closer = None
        print("[tracker] SIMULATED hand source")
    else:
        try:
            camera = args.camera
            if str(camera).isdigit():
                camera = int(camera)
            elif not str(camera).startswith("/"):
                # Role name -> by-id path from camera_map.json, so nobody
                # types usb-Arducam_Technology_Co... by hand.
                import json
                roles = json.loads(
                    (Path(__file__).parent / "camera_map.json").read_text())
                camera = roles[camera]
            print(f"[tracker] camera: {camera}")
            tracker = MediaPipeTracker(
                camera, model_path=Path(args.model),
                download_model=args.download_model)
            closer = tracker.close
        except ImportError:
            print("[tracker] mediapipe is not installed in this env — "
                  "install it (pip install mediapipe) or use --simulate")
            return 2
        except Exception as e:
            print(f"[tracker] failed to start: {e}")
            return 1

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.send_to, args.port)
    print(f"[tracker] streaming HandState -> {dest[0]}:{dest[1]} "
          f"at ~{args.rate} Hz (Ctrl-C to stop)")
    period = 1.0 / max(1.0, args.rate)
    last_print = 0.0
    try:
        while True:
            t0 = time.monotonic()
            state = tracker.get()
            sock.sendto(state.to_json().encode(), dest)
            if t0 - last_print > 1.0:
                last_print = t0
                if state.present:
                    p = state.palm
                    print(f"[tracker] hand @ ({p[0]:+.2f}, {p[1]:+.2f}, "
                          f"{p[2]:+.2f}) pinch {state.pinch:.2f} "
                          f"grab {state.grab:.2f}")
                else:
                    print("[tracker] no hand")
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        print("\n[tracker] stopped")
    finally:
        if closer:
            closer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
