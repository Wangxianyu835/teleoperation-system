"""Drive both L21 hands in PyBullet from an RGB camera using dex retargeting."""

import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from teleoperation.cli import main as run_cli

    return run_cli([
        "hand", "control",
        "--source", "camera",
        "--backend", "dex",
        "--hand-model", "l21",
        "--hand", "both",
        "--scene", "hands",
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    raise SystemExit(main())
