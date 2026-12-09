"""The open table as an interactive demo in the browser.

    MUJOCO_GL=egl .venv/bin/python -m maroc.opentable.server --llm-model qwen3.5:4b
    # then open http://127.0.0.1:8765

People put things on the table and take them away (a map of the table,
top down), talk to the arms in plain language, and watch them work (a
live view, MJPEG). Standard library only: http.server, an MJPEG stream
from a render thread of its own, Server-Sent Events for what happens.

Rendering needs an OpenGL backend (MUJOCO_GL: egl with a GPU, osmesa
without, glfw under WSLg). The LLM is served by Ollama (or another
provider maroc.llm.make_client knows); without one, the table still takes
things and the instructions say that no model is connected.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np

from maroc.opentable.layout import CellParams
from maroc.opentable.session import OpenTable

STATIC = Path(__file__).parent / "static"
FPS = 15
WIDTH, HEIGHT = 960, 600
JPEG_QUALITY = 80


class Viewer:
    """Renders the table at FPS in a thread of its own (an OpenGL context
    belongs to the thread that made it) and keeps the latest JPEG."""

    def __init__(self, table: OpenTable, width: int = WIDTH, height: int = HEIGHT):
        self.table = table
        self.width, self.height = width, height
        self.jpeg: bytes = b""
        self.seq = 0
        self.cond = threading.Condition()
        self.camera = "free"
        self.free = {"azimuth": 90.0, "elevation": -60.0, "distance": 1.4,
                     "lookat": [0.0, 0.0, 0.05]}
        self.watchers = 0            # open streams; with none, draw only when asked
        self._wanted = threading.Event()
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def watch(self, on: bool) -> None:
        with self.cond:
            self.watchers += 1 if on else -1
        self._wanted.set()

    def set_camera(self, **kw) -> None:
        if "name" in kw:
            self.camera = kw["name"]
        for k in ("azimuth", "elevation", "distance"):
            if k in kw:
                self.free[k] = float(kw[k])
        if "lookat" in kw:
            self.free["lookat"] = [float(v) for v in kw["lookat"]]
        if "orbit" in kw:
            dx, dy = kw["orbit"]
            self.free["azimuth"] = (self.free["azimuth"] - 0.3 * float(dx)) % 360
            self.free["elevation"] = float(np.clip(self.free["elevation"] - 0.3 * float(dy),
                                                   -89.0, -5.0))
            self.camera = "free"
        if "zoom" in kw:
            self.free["distance"] = float(np.clip(self.free["distance"] * (1.0 + 0.1 * kw["zoom"]),
                                                  0.35, 3.0))
            self.camera = "free"

    def _cam(self):
        if self.camera != "free":
            return self.camera
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = self.free["azimuth"]
        cam.elevation = self.free["elevation"]
        cam.distance = self.free["distance"]
        cam.lookat[:] = self.free["lookat"]
        return cam

    def _loop(self) -> None:
        from PIL import Image
        renderer, model = None, None
        while not self._stop.is_set():
            if self.watchers <= 0:
                # Nobody watching: draw only when a snapshot is asked for.
                self._wanted.wait(timeout=1.0)
                if self.watchers <= 0 and not self._wanted.is_set():
                    continue
            self._wanted.clear()
            t0 = time.time()
            try:
                # The renderer belongs to one model: check, rebuild it and draw
                # under the table's lock, so a rebuild cannot come in between.
                with self.table.lock:
                    if model is not self.table.scene.model:
                        model = self.table.scene.model
                        if renderer is not None:
                            renderer.close()
                        renderer = mujoco.Renderer(model, self.height, self.width)
                    img = self.table.frame(renderer, self._cam())
                buf = io.BytesIO()
                Image.fromarray(img).save(buf, format="JPEG", quality=JPEG_QUALITY)
                with self.cond:
                    self.jpeg = buf.getvalue()
                    self.seq += 1
                    self.cond.notify_all()
            except Exception as e:   # a frame lost to a rebuild: draw the next one
                print("render:", type(e).__name__, e)
                model = None
                time.sleep(0.2)
            time.sleep(max(0.0, 1.0 / FPS - (time.time() - t0)))

    def wait_frame(self, seq: int, timeout: float = 2.0) -> tuple[int, bytes]:
        if self.watchers <= 0:
            self._wanted.set()
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout=timeout)
            return self.seq, self.jpeg


class Hub:
    """Fans the table's events out to every open event stream."""

    def __init__(self, table: OpenTable):
        self.queues: list[queue.Queue] = []
        self.lock = threading.Lock()
        table.listeners.append(self.publish)

    def publish(self, msg: dict) -> None:
        with self.lock:
            for q in self.queues:
                q.put(msg)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.queues.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.queues:
                self.queues.remove(q)


def make_handler(table: OpenTable, viewer: Viewer, hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # quiet
            pass

        def _json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = (STATIC / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/state":
                self._json(table.describe())
            elif path == "/snapshot.jpg":
                _, jpeg = viewer.wait_frame(viewer.seq, 3.0)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
            elif path == "/stream":
                self._stream()
            elif path == "/events":
                self._events()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            seq = -1
            viewer.watch(True)
            try:
                while True:
                    seq, jpeg = viewer.wait_frame(seq)
                    if not jpeg:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                viewer.watch(False)

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            q = hub.subscribe()
            try:
                while True:
                    try:
                        msg = q.get(timeout=10.0)
                        data = json.dumps(msg, ensure_ascii=False)
                    except queue.Empty:
                        data = json.dumps({"type": "ping"})
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(q)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                b = self._body()
                if path == "/add":
                    name = table.add(b["kind"], b["colour"], float(b["x"]), float(b["y"]),
                                     math.radians(float(b.get("yaw_deg", 0.0))))
                    self._json({"ok": True, "name": name})
                elif path == "/add_custom":
                    name = table.add_custom(b["label"], b["shape"], b["dims_cm"], b["colour"],
                                            float(b["x"]), float(b["y"]), b.get("movable"))
                    self._json({"ok": True, "name": name})
                elif path == "/remove":
                    table.remove(b["name"])
                    self._json({"ok": True})
                elif path == "/move":
                    table.move(b["name"], float(b["x"]), float(b["y"]))
                    self._json({"ok": True})
                elif path == "/clear":
                    table.clear()
                    self._json({"ok": True})
                elif path == "/instruct":
                    text = str(b.get("text", "")).strip()
                    if not text:
                        raise ValueError("请输入指令")
                    table.instruct(text, b.get("planner", "translate"))
                    self._json({"ok": True})
                elif path == "/stop":
                    table.stop()
                    self._json({"ok": True})
                elif path == "/camera":
                    viewer.set_camera(**b)
                    self._json({"ok": True, "camera": viewer.camera, "free": viewer.free})
                elif path == "/speed":
                    table.speed = float(np.clip(float(b.get("speed", 1.0)), 0.25, 4.0))
                    self._json({"ok": True, "speed": table.speed})
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, RuntimeError, KeyError) as e:
                self._json({"ok": False, "error": str(e)}, status=400)

    return Handler


def demo_scene(table: OpenTable) -> None:
    """A few things to start with."""
    for kind, colour, x, y in (("plate", "blue", -0.30, 0.0), ("cube", "red", 0.25, -0.08),
                               ("cube", "green", -0.05, 0.08), ("big_cube", "yellow", 0.40, 0.07),
                               ("can", "orange", -0.45, -0.07), ("bar", "purple", 0.05, -0.06),
                               ("pad", "white", 0.30, 0.01)):
        table.add(kind, colour, x, y)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="maroc.opentable.server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm-provider", default="ollama")
    ap.add_argument("--llm-model", default="qwen3.5:4b",
                    help="'' for none: the table works, instructions do not")
    ap.add_argument("--llm-base-url", default=None)
    ap.add_argument("--think", choices=("on", "off", "default"), default="default")
    ap.add_argument("--empty", action="store_true", help="start with nothing on the table")
    ap.add_argument("--depth", type=float, default=CellParams().depth)
    ap.add_argument("--height", type=float, default=CellParams().height)
    ap.add_argument("--half-run", type=float, default=CellParams().half_run)
    a = ap.parse_args(argv)
    llm = None
    if a.llm_model:
        from maroc.llm import make_client
        think = {"on": True, "off": False}.get(a.think)
        llm = make_client(a.llm_provider, a.llm_model, a.llm_base_url, think=think,
                          timeout_s=900.0)
    p = CellParams(depth=a.depth, height=a.height, half_run=a.half_run, start=a.half_run / 2)
    table = OpenTable(p, llm=llm)
    if not a.empty:
        demo_scene(table)
    viewer = Viewer(table)
    hub = Hub(table)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(table, viewer, hub))
    server.daemon_threads = True
    print(f"open table at http://{a.host}:{a.port}  (LLM: "
          f"{f'{a.llm_provider}:{a.llm_model}' if llm else 'none'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
