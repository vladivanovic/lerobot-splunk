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

Landmarks come from MediaPipe Hands (pip install mediapipe). On Jetson
the stock install may run CPU-only and slow; the models are tiny and
the TensorRT route is the known faster path — but the HandState stream
does not care which backend produced the landmarks, so swapping the
landmark engine later touches only this file.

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


class MediaPipeTracker:
    """MediaPipe Hands -> HandState via hand_source geometry."""

    def __init__(self, camera, width: int = 640, height: int = 360):
        import cv2
        import mediapipe as mp

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {camera!r} did not open")
        self.width, self.height = width, height
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.depth_ref_scale: float | None = None

    def get(self) -> HandState:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return HandState(present=False, source="mediapipe")
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return HandState(present=False, source="mediapipe")
        hand = result.multi_hand_landmarks[0]
        lm = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=float)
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
        self.cap.release()


def main():
    ap = argparse.ArgumentParser(description="Hand tracker -> UDP HandState stream")
    ap.add_argument("--camera", default="0",
                    help="camera index or /dev path (default 0)")
    ap.add_argument("--send-to", default="127.0.0.1",
                    help="host running the arm runtime (default localhost)")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--simulate", action="store_true",
                    help="stream the scripted hand (no camera/models)")
    args = ap.parse_args()

    if args.simulate:
        tracker = SimHandSource()
        closer = None
        print("[tracker] SIMULATED hand source")
    else:
        try:
            camera = int(args.camera) if str(args.camera).isdigit() \
                else args.camera
            tracker = MediaPipeTracker(camera)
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
