"""Shared launcher used by the 30 PyCharm-friendly task scripts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_camera_task import main  # noqa: E402


def run(number: int) -> None:
    raise SystemExit(main(["--task-number", str(number), "--force"]))


def run_h1_2(number: int) -> None:
    """Run one camera task directly on H1-2."""
    raise SystemExit(main([
        "--task-number", str(number), "--force", "--robot", "h1_2"]))


def run_g1(number: int) -> None:
    """Run one camera task directly on G1."""
    raise SystemExit(main([
        "--task-number", str(number), "--force", "--robot", "g1"]))
