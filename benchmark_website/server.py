#!/usr/bin/env python3
"""Static site + tiny read-only API for the DexBench website.

No third-party dependencies. Run:
    python server.py --port 8000

API:
    GET /api/tasks
    GET /api/robots
    GET /api/results
    GET /api/summary
    GET /api/health
"""
from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


class Handler(SimpleHTTPRequestHandler):
    server_version = "DexBench/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        print(f"[site] {self.address_string()} {fmt % args}")

    def _json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json({"ok": True, "service": "dexbench", "version": "1.0"})
        if path == "/api/tasks":
            return self._json(self._read("tasks.json"))
        if path == "/api/robots":
            return self._json(self._read("robots.json"))
        if path == "/api/results":
            return self._json(self._read("results.json"))
        if path == "/api/summary":
            tasks = self._read("tasks.json")
            results = self._read("results.json")
            return self._json({
                "robots": len(self._read("robots.json")),
                "tasks": len(tasks),
                "suite_tasks": sum(1 for t in tasks if t.get("suite")),
                "overall": results.get("overall", []),
            })
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    @staticmethod
    def _read(name):
        with (DATA / name).open(encoding="utf-8") as fh:
            return json.load(fh)


def main():
    parser = argparse.ArgumentParser(description="Serve the DexBench website")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"DexBench site: http://{args.host}:{args.port}")
    print("API: /api/tasks /api/robots /api/results /api/summary /api/health")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
