"""Lightweight HTTP + JSON API server for the local GGA gaming interface."""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gga.protocol import Action

from .pipeline import InterfacePipeline

STATIC_DIR = Path(__file__).parent / "static"


def _make_handler(pipeline: InterfacePipeline):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # keep console clean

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
                self._send_json(200, pipeline.state_dict())
                return
            if path == "/api/frame/raw.jpg":
                self._send_bytes(200, pipeline.obs.jpeg, "image/jpeg")
                return
            if path == "/api/frame/debug.jpg":
                self._send_bytes(200, pipeline.debug_jpeg, "image/jpeg")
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
                    self._send_json(200, pipeline.reset())
                elif path == "/api/step":
                    self._send_json(200, pipeline.step_raw(None))
                elif path == "/api/action":
                    action = Action(body.get("kind", "wait"), body.get("params", {}))
                    self._send_json(200, pipeline.step_raw(action))
                elif path == "/api/option":
                    self._send_json(200, pipeline.play_option(str(body.get("option", ""))))
                elif path == "/api/config":
                    self._send_json(200, pipeline.update_config(body))
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def serve(pipeline: InterfacePipeline, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the blocking HTTP server for the gaming interface."""
    server = ThreadingHTTPServer((host, port), _make_handler(pipeline))
    print(f"GGA Gaming Interface running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
