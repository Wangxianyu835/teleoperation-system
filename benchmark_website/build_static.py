#!/usr/bin/env python3
"""Build the embedded data used when index.html is opened without a server."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DESTINATION = ROOT / "bootstrap-data.js"


def load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main() -> int:
    payload = {
        "tasks": load("tasks.json"),
        "robots": load("robots.json"),
        "results": load("results.json"),
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    DESTINATION.write_text(
        "window.DEXBENCH_DATA=" + body + ";\n",
        encoding="utf-8",
    )
    print(DESTINATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
