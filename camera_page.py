#!/usr/bin/env python3
"""Camera page — side-by-side livestream of the SO-101 rig cameras plus a
live telemetry overlay, so you can watch the full voice -> look-up -> find-me
-> policy chain as it happens.

Endpoints:
  GET  /               the page (two <img> MJPEG streams + event panel)
  GET  /mjpeg/{role}   MJPEG stream for a camera role ("top", "wrist")
  GET  /snapshot/{role} single JPEG (curl-friendly)
  GET  /events         recent events as JSON (initial render)
  GET  /ws             websocket: live events as JSON
  POST /event          ingest a telemetry event (JSON) — the runtime mirrors
                       everything here with --events-endpoint

Cameras open lazily through camera_utils.open_camera (by-id roles from
camera_map.json, auto center-crop) and are RELEASED after 10s with no
viewers, so the page and the runtime can share the rig without fighting
over /dev nodes. LAN-only by design; run with:

  SPLUNK_HEC_TOKEN not needed here.
  /home/vlad/miniconda3/envs/lerobot/bin/python camera_page.py [--port 8765]
  (needs aiohttp + cv2 — both in the miniconda env; no lerobot dependency)

Then point the runtime at it:
  agent_runtime_cosmos.py ... --events-endpoint http://127.0.0.1:8765/event
"""
import argparse
import asyncio
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

from aiohttp import web, WSMsgType

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from camera_utils import open_camera, crop_frame  # noqa: E402

IDLE_RELEASE_S = 10.0
FRAME_PACING_S = 1.0 / 15.0  # MJPEG pace; capture runs faster


class CameraFeed:
    """One camera, one grabber thread, refcounted across viewers.

    Starts on first subscriber, releases the /dev node after IDLE_RELEASE_S
    with no subscribers (so the runtime can grab the camera anytime)."""

    def __init__(self, role: str, spec, logger=print):
        self.role = role
        self.spec = spec
        self.logger = logger
        self.lock = threading.Lock()
        self.clients = 0
        self.cap = None
        self.crop = None
        self.latest_jpeg = None
        self.last_client_gone = None
        self._stop = threading.Event()
        self._thread = None

    def subscribe(self):
        with self.lock:
            self.clients += 1
            if self.cap is None:
                self._start_locked()
            self._stop.clear()

    def unsubscribe(self):
        with self.lock:
            self.clients = max(0, self.clients - 1)
            if self.clients == 0:
                self.last_client_gone = time.monotonic()

    def _start_locked(self):
        import cv2
        self.cap, self.crop = open_camera(self.spec, (640, 360),
                                          logger=self.logger)
        self._stop.clear()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True,
                                        name=f"feed-{self.role}")
        self._thread.start()
        self.logger(f"[page] feed '{self.role}' started")

    def _grab_loop(self):
        import cv2
        while not self._stop.is_set():
            with self.lock:
                if self.clients == 0 and \
                        self.last_client_gone is not None and \
                        time.monotonic() - self.last_client_gone > IDLE_RELEASE_S:
                    self._release_locked()
                    return
                cap = self.cap
            if cap is None:
                return
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            frame = crop_frame(frame, self.crop)
            ok, buf = cv2.imencode(".jpg", frame,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                self.latest_jpeg = buf.tobytes()
            time.sleep(FRAME_PACING_S)

    def _release_locked(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            self.latest_jpeg = None
            self.logger(f"[page] feed '{self.role}' released (idle)")

    def jpeg(self):
        return self.latest_jpeg


class PageState:
    def __init__(self):
        self.feeds: dict[str, CameraFeed] = {}
        self.events: deque = deque(maxlen=50)
        self.ws_clients: set = set()
        self.logger = print

    def feed(self, role: str) -> CameraFeed:
        if role not in self.feeds:
            from camera_utils import load_camera_map
            cams = load_camera_map()
            if role not in cams:
                raise web.HTTPNotFound(text=f"unknown camera role '{role}' "
                                            f"(known: {sorted(cams)})")
            self.feeds[role] = CameraFeed(role, cams[role], logger=self.logger)
        return self.feeds[role]

    async def broadcast(self, event: dict):
        # system_stats streams at ~2 Hz — broadcast live (the page renders it
        # as the status line) but keep it OUT of the ring buffer, or it evicts
        # the instruction/policy events the panel exists to show.
        if event.get("event_type") != "system_stats":
            self.events.append(event)
        dead = set()
        data = json.dumps(event, default=str)
        for ws in self.ws_clients:
            try:
                await ws.send_str(data)
            except Exception:
                dead.add(ws)
        self.ws_clients -= dead


STATE = PageState()

HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>SO-101 Rig</title>
<style>
 body { background:#111; color:#ddd; font-family:system-ui,sans-serif; margin:16px; }
 h1 { font-size:18px; color:#9cf; margin:0 0 12px; }
 #cams { display:flex; gap:12px; flex-wrap:wrap; }
 #cams figure { margin:0; }
 #cams img { width:640px; max-width:46vw; border:1px solid #333; background:#000; }
 figcaption { font-size:12px; color:#888; padding:4px 0; }
 #panel { margin-top:14px; border:1px solid #333; padding:8px; height:280px;
           overflow-y:auto; font-family:ui-monospace,monospace; font-size:12px; }
 #sysline { font-size:12px; color:#7c7; padding:2px 4px; }
 .ev { padding:2px 0; border-bottom:1px dotted #222; white-space:pre-wrap; }
 .t { color:#888; } .type { color:#9cf; font-weight:600; }
 .trigger { color:#fc6; }
 #status { font-size:12px; color:#777; margin-top:6px; }
</style></head>
<body>
<h1>SO-101 rig — top | wrist (live)</h1>
<div id="cams">
  <figure><img id="top" src="/mjpeg/top"><figcaption>top — Logicool BRIO (by-id 7F312D69)</figcaption></figure>
  <figure><img id="wrist" src="/mjpeg/wrist"><figcaption>wrist — Arducam SN0001 (center-cropped 640x360)</figcaption></figure>
</div>
<div id="sysline">system: waiting for stats…</div>
<div id="panel"><div class="ev"><span class="t">— waiting for events (wake word, instructions, policy steps appear here) —</span></div></div>
<div id="status">ws: connecting…</div>
<script>
const panel = document.getElementById('panel');
const statusEl = document.getElementById('status');
function addEvent(ev) {
  if (ev.event_type === 'system_stats') {
    const s = ev.system || {};
    const proc = s.process_cpu_percent != null ? ` · agent cpu ${s.process_cpu_percent}%` : '';
    document.getElementById('sysline').textContent =
      `system: cpu ${s.cpu_percent ?? '?'}% · ram ${s.ram_percent ?? '?'}% · gpu ${s.gpu_util_percent ?? '?'}%${proc}`;
    return;  // stats refresh the status line, never the event panel
  }
  const d = document.createElement('div'); d.className = 'ev';
  const t = (ev.timestamp_utc || '').replace('T', ' ').slice(0, 23);
  const trig = ev.trigger_id ? ` <span class="trigger">[${ev.trigger_id.slice(0, 8)}]</span>` : '';
  const detail = ev.raw_message || ev.audio?.transcript ||
    (ev.policy ? `chunk ${ev.policy.chunk_index} step ${ev.policy.chunk_step} lat ${ev.robot?.inference_latency_ms ?? '?'}ms` : '');
  d.innerHTML = `<span class="t">${t}</span> <span class="type">${ev.event_type}</span>${trig} ${detail ?? ''}`;
  panel.prepend(d);
  while (panel.children.length > 50) panel.lastChild.remove();
}
fetch('/events').then(r => r.json()).then(evs => evs.slice().reverse().forEach(addEvent));
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => statusEl.textContent = 'ws: connected';
  ws.onclose = () => { statusEl.textContent = 'ws: disconnected — retrying'; setTimeout(connect, 2000); };
  ws.onmessage = m => { try { addEvent(JSON.parse(m.data)); } catch (e) {} };
}
connect();
</script>
</body></html>"""


def routes(state: PageState):
    async def index(_):
        return web.Response(text=HTML, content_type="text/html")

    async def events(_):
        return web.Response(text=json.dumps(list(state.events), default=str),
                            content_type="application/json")

    async def mjpeg(request):
        feed = state.feed(request.match_info["role"])
        feed.subscribe()
        resp = web.StreamResponse(
            headers={"Content-Type": "multipart/x-mixed-replace; "
                     "boundary=frame"})
        try:
            await resp.prepare(request)
            while True:
                jpg = feed.jpeg()
                if jpg is None:
                    await asyncio.sleep(0.1)
                    continue
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                await resp.write(jpg)
                await resp.write(b"\r\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            feed.unsubscribe()
        return resp

    async def snapshot(request):
        feed = state.feed(request.match_info["role"])
        feed.subscribe()
        try:
            for _ in range(30):
                jpg = feed.jpeg()
                if jpg is not None:
                    return web.Response(body=jpg, content_type="image/jpeg")
                await asyncio.sleep(0.1)
            return web.HTTPServiceUnavailable(text="no frame yet")
        finally:
            feed.unsubscribe()

    async def ws(request):
        wsr = web.WebSocketResponse()
        await wsr.prepare(request)
        state.ws_clients.add(wsr)
        try:
            async for msg in wsr:
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            state.ws_clients.discard(wsr)
        return wsr

    async def ingest(request):
        try:
            event = await request.json()
        except Exception:
            return web.HTTPBadRequest(text="body must be JSON")
        await state.broadcast(event)
        return web.json_response({"ok": True})

    return {"": index, "/": index, "/events": events,
            "/mjpeg/{role}": mjpeg, "/snapshot/{role}": snapshot,
            "/ws": ws, "/event": ingest}


def main():
    ap = argparse.ArgumentParser(description="SO-101 camera page")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0",
                    help="bind address (LAN-only rig; keep firewalled)")
    args = ap.parse_args()

    app = web.Application()
    r = routes(STATE)
    for path in ("/", "/events", "/ws"):
        app.router.add_get(path, r[path])
    for path in ("/mjpeg/{role}", "/snapshot/{role}"):
        app.router.add_get(path, r[path])
    app.router.add_post("/event", r["/event"])

    print(f"[page] http://0.0.0.0:{args.port}  (LAN-only; cameras open lazily, "
          f"released after {IDLE_RELEASE_S:.0f}s idle)")
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
