"""Serving variant: Python standard library http.server, threaded.

  python -m servers.stdlib_server --runtime numpy --port 8001

One thread per connection (ThreadingHTTPServer), HTTP/1.1 with keep-alive.
This is the "plain Python" variant: no framework, no WSGI, no ASGI.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.payload import predict
from src.runtimes import get_runtime


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Nagle would add ~40 ms to small responses on loopback; gunicorn disables it too.
    disable_nagle_algorithm = True
    runtime = None

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b'{"ok": true}')
        else:
            self._send(404, b'{"error": "not found"}')

    def do_POST(self):
        if self.path != "/predict":
            self._send(404, b'{"error": "not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            self._send(200, predict(self.runtime, raw))
        except Exception as exc:  # malformed input is a client error, not a crash
            self._send(400, json.dumps({"error": str(exc)}).encode())

    def log_message(self, *args):  # silence per-request logging: it costs CPU we are measuring
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", default="numpy")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    Handler.runtime = get_runtime(args.runtime)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"stdlib server: runtime={Handler.runtime.name} on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
