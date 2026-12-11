#!/usr/bin/env python3
"""Submit a run request to a running DexBench server and wait for completion."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request_json(url: str, *, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        try:
            message = json.loads(error.read().decode("utf-8")).get("error")
        except (ValueError, UnicodeDecodeError):
            message = error.reason
        raise RuntimeError(message or str(error)) from error
    except URLError as error:
        raise RuntimeError(f"Cannot reach DexBench server: {error.reason}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--request", type=Path, required=True, help="JSON run request")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--poll", type=float, default=1.0)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text(encoding="utf-8"))
    base = args.api.rstrip("/")
    run = request_json(f"{base}/api/runs", payload=payload)
    print(json.dumps(run, ensure_ascii=False, indent=2))
    deadline = time.monotonic() + max(1.0, args.timeout)
    while run.get("status") in {"queued", "running", "cancelling"}:
        if time.monotonic() >= deadline:
            print("Client timeout reached; the server run may still be active.")
            return 2
        time.sleep(max(0.2, args.poll))
        run = request_json(f"{base}/api/runs/{run['id']}")
    print(json.dumps(run, ensure_ascii=False, indent=2))
    return 0 if run.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
