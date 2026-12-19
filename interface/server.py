"""Lightweight HTTP + JSON API server for the pure GameInterface."""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gga.protocol import Action

from .env import GameInterface

STATIC_DIR = Path(__file__).parent / "static"


def _make_handler(env: GameInterface):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/state":
                self._send_json(200, env.state_dict())
                return
            if path == "/api/frame/raw.jpg":
                self._send_bytes(200, env.observe().jpeg, "image/jpeg")
                return

            rel = "index.html" if path == "/" else path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send_json(404, {"error": "not found"})
                return
            mime, _ = mimetypes.guess_type(str(target))
            self._send_bytes(200, target.read_bytes(), mime or "application/octet-stream")

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/reset":
                    env.reset()
                    self._send_json(200, env.state_dict())
                elif path == "/api/step":
                    env.step(None)
                    self._send_json(200, env.state_dict())
                elif path == "/api/action":
                    action = Action(str(body.get("kind", "wait")), dict(body.get("params", {})))
                    env.step(action)
                    self._send_json(200, env.state_dict())
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def serve(env: GameInterface, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the blocking HTTP server for the pure GameInterface."""
    server = ThreadingHTTPServer((host, port), _make_handler(env))
    print(f"GGA Pure Interface running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
