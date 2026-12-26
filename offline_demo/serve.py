#!/usr/bin/env python3
"""Zero-dependency local HTTP server for the offline ESP32-CAM kiosk demo."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import socketserver
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/json", ".json")


class OfflineDemoHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/api/manifest":
            manifest = ROOT_DIR / "bundle" / "manifest.json"
            payload = (
                manifest.read_bytes()
                if manifest.is_file()
                else json.dumps({"error": "manifest.json not generated yet"}).encode("utf-8")
            )
            self.send_response(200 if manifest.is_file() else 404)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the offline kiosk presentation harness.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port number (default: 8080)")
    parser.add_argument("--demo", action="store_true", help="Open directly in Recorded Replay (?demo=1)")
    parser.add_argument("--open", action="store_true", help="Open browser tab automatically")
    args = parser.parse_args(argv)

    handler = functools.partial(OfflineDemoHandler, directory=str(ROOT_DIR))
    socketserver.TCPServer.allow_reuse_address = True
    url = f"http://{args.host}:{args.port}/{'?demo=1' if args.demo else ''}"

    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        print(f"Serving offline kiosk harness at {url}")
        print("Press Ctrl+C to stop.")
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
