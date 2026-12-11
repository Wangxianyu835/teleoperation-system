#!/usr/bin/env python3
"""Local static site and interactive benchmark API for DexBench."""
from __future__ import annotations

import argparse
import json
import re
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import catalog
from run_manager import RunBusyError, RunManager, RunManagerError
from runtime_config import RUNS_ROOT, RuntimeConfig, UPLOADS_ROOT, WEBSITE_ROOT


MAX_UPLOAD_BYTES = 512 * 1024 * 1024
UPLOAD_SUFFIXES = {".h5", ".hdf5", ".npz", ".jsonl", ".json"}


class Handler(SimpleHTTPRequestHandler):
    server_version = "DexBench/2.0"
    config: RuntimeConfig
    manager: RunManager

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEBSITE_ROOT), **kwargs)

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

    def _error(self, message: str, status=HTTPStatus.BAD_REQUEST):
        return self._json({"ok": False, "error": message}, status)

    def _path(self) -> str:
        return urlparse(self.path).path

    def _query(self) -> dict[str, list[str]]:
        return parse_qs(urlparse(self.path).query)

    def _json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise RunManagerError("Invalid Content-Length") from error
        if length <= 0 or length > 1024 * 1024:
            raise RunManagerError("JSON request is empty or too large")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise RunManagerError("Request body must be valid UTF-8 JSON") from error

    def do_GET(self):
        path = self._path()
        try:
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if path == "/api/health":
                return self._json(
                    {"ok": True, "service": "dexbench", "version": "2.0"}
                )
            if path == "/api/tasks":
                return self._json(catalog.load_tasks())
            if path == "/api/robots":
                return self._json(catalog.load_robots())
            if path == "/api/results":
                return self._json(catalog.load_results())
            if path == "/api/capabilities":
                return self._json(catalog.capabilities(self.config))
            if path == "/api/inputs":
                return self._json(catalog.inputs(self.config))
            if path == "/api/runs":
                return self._json({"runs": self.manager.list()})
            match = re.fullmatch(r"/api/runs/([^/]+)", path)
            if match:
                return self._json(self.manager.get(match.group(1)))
            if path == "/api/summary":
                tasks = catalog.load_tasks()
                results = catalog.load_results()
                return self._json(
                    {
                        "robots": len(catalog.load_robots()),
                        "tasks": len(tasks),
                        "suite_tasks": sum(1 for task in tasks if task.get("suite")),
                        "overall": results.get("overall", []),
                        "runtime_ready": catalog.capabilities(self.config)["ready"],
                    }
                )
            if path == "/runs":
                return self._json({"runs": self.manager.list()})
            if path == "/":
                self.path = "/index.html"
            return super().do_GET()
        except KeyError:
            return self._error("Not found", HTTPStatus.NOT_FOUND)
        except Exception as error:  # noqa: BLE001 - API boundary
            return self._error(
                f"{type(error).__name__}: {error}",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self):
        path = self._path()
        try:
            if path == "/api/runs":
                return self._json(
                    self.manager.create(self._json_body()), HTTPStatus.CREATED
                )
            match = re.fullmatch(r"/api/runs/([^/]+)/cancel", path)
            if match:
                return self._json(self.manager.cancel(match.group(1)))
            if path == "/api/uploads":
                return self._upload()
            return self._error("Not found", HTTPStatus.NOT_FOUND)
        except RunBusyError as error:
            return self._error(str(error), HTTPStatus.CONFLICT)
        except (RunManagerError, ValueError) as error:
            return self._error(str(error), HTTPStatus.BAD_REQUEST)
        except KeyError:
            return self._error("Run not found", HTTPStatus.NOT_FOUND)
        except Exception as error:  # noqa: BLE001 - API boundary
            return self._error(
                f"{type(error).__name__}: {error}",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _upload(self):
        query = self._query()
        mode = (query.get("mode") or [""])[0].strip().lower()
        if mode not in {"mediapipe", "visionpro", "ffg", "calibration", "ta"}:
            raise RunManagerError("Invalid upload mode")
        name = Path((query.get("name") or [""])[0]).name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in UPLOAD_SUFFIXES:
            raise RunManagerError("Only .h5, .hdf5, .npz and .jsonl files are accepted")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise RunManagerError("Invalid Content-Length") from error
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise RunManagerError("Upload is empty or exceeds 512 MiB")
        directory = UPLOADS_ROOT / mode
        directory.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)[:80] or "input"
        destination = directory / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe_stem}{suffix}"
        remaining = length
        with destination.open("wb") as stream:
            while remaining:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    destination.unlink(missing_ok=True)
                    raise RunManagerError("Upload ended before Content-Length")
                stream.write(chunk)
                remaining -= len(chunk)
        return self._json(
            {
                "ok": True,
                "id": catalog.file_id(destination),
                "filename": destination.name,
                "size": destination.stat().st_size,
                "mode": mode,
            },
            HTTPStatus.CREATED,
        )


def main():
    parser = argparse.ArgumentParser(description="Serve the DexBench interactive benchmark")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--teleop-python", help="Python interpreter containing PyBullet")
    parser.add_argument("--assets-root", help="Directory containing robot assets")
    args = parser.parse_args()
    Handler.config = RuntimeConfig.discover(
        teleop_python=args.teleop_python,
        assets_root=args.assets_root,
    )
    Handler.manager = RunManager(Handler.config)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"DexBench interactive site: http://{args.host}:{args.port}")
    print(f"Runner Python: {Handler.config.teleop_python}")
    print(f"Robot assets: {Handler.config.assets_root}")
    print("API: /api/tasks /api/robots /api/inputs /api/runs /api/results")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
