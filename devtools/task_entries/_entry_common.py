"""Shared launcher used by the 30 PyCharm-friendly task scripts.

The camera and VR columns call the same ``run_camera_task.main``; the only
difference is ``--source vr`` plus ``--vr-ip`` / ``--vr-h5``.  The VR entries
therefore inherit the exact camera parameters (hand force, smoothing,
calibration mode, startup gate, grasp assist, snapshot/telemetry/report paths).
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_camera_task import main  # noqa: E402

VR_CONFIG = Path(__file__).resolve().parents[1] / "vr30_config.json"
VR_DEFAULT_IP = "172.20.10.10"
VR_DEFAULT_ROBOT = "g1"


def _vr_config() -> dict:
    """``devtools/vr30_config.json`` (edit once when the AVP IP changes)."""
    try:
        payload = json.loads(VR_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _vr_source_args() -> list[str]:
    """``VR_H5`` (offline replay) wins; otherwise ``VR_IP`` / config / default."""
    h5 = os.environ.get("VR_H5")
    if h5:
        return ["--vr-h5", str(h5)]
    ip = os.environ.get("VR_IP") or _vr_config().get("ip") or VR_DEFAULT_IP
    return ["--vr-ip", str(ip)]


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


def run_vr(number: int, robot: str = None) -> None:
    """Run one VR task with the same parameters as the camera column.

    The default robot is G1 (the field-verified VR arm); pass ``robot`` or use
    the ``run_vr_h1_2`` / ``run_vr_gr1_t2`` wrappers.  ``VR_H5`` switches to a
    recorded AVP file so the whole pipeline can be checked without a headset.
    """
    robot = robot or str(_vr_config().get("robot") or VR_DEFAULT_ROBOT)
    raise SystemExit(main([
        "--task-number", str(number), "--force", "--source", "vr",
        "--robot", robot, *_vr_source_args()]))


def run_vr_h1_2(number: int) -> None:
    run_vr(number, "h1_2")


def run_vr_gr1_t2(number: int) -> None:
    run_vr(number, "gr1_t2")
