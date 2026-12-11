#!/usr/bin/env python3
"""Bundle the benchmark viewer into one HTML file for direct offline use."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "DexBench离线版.html"


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def main() -> int:
    data = {
        "tasks": json.loads(read("data/tasks.json")),
        "robots": json.loads(read("data/robots.json")),
        "results": json.loads(read("data/results.json")),
    }
    html = read("index.html")
    html = html.replace(
        '<link rel="stylesheet" href="styles.css">',
        "<style>\n" + read("styles.css") + "\n</style>",
    )
    html = html.replace(
        '<script src="bootstrap-data.js"></script>',
        "<script>window.DEXBENCH_DATA="
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        + ";</script>",
    )
    html = html.replace(
        '<script src="app.js"></script>',
        "<script>\n" + read("app.js") + "\n</script>",
    )
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
