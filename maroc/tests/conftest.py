import pytest

from maroc.eval.layouts import handover_layout
from maroc.sim.scene import build_scene


@pytest.fixture
def scene():
    return build_scene(handover_layout(0))


class StubServer:
    """A local HTTP server that records JSON requests and answers each with
    `handler(path, body) -> (status, json)`."""

    def __init__(self, handler):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests: list[tuple[str, dict, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body, dict(self.headers)))
                status, reply = handler(self.path, body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                try:
                    status, reply = handler(self.path, None)
                except Exception:  # noqa: BLE001 - a POST-only handler: no such page
                    status, reply = 404, {"detail": "not found"}
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def stub_server():
    servers = []

    def start(handler):
        servers.append(StubServer(handler))
        return servers[-1]

    yield start
    for s in servers:
        s.close()
