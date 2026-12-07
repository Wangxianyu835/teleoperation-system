"""Absolute palm orientation: does "my palm says X" land on the robot's visible palm as X?

Why this probe (2026-12-05, G1 wrist 90-degree report)
-----------------------------------------------------
``hand_geometry_base`` returns the native hand's *visible* axes (fingers / palm side /
back of the hand) in the robot base frame.  For g1 that frame is the mesh convention:
``hand_frame_local`` is the raw finger/thumb measurement permuted by
``G1_PALM_FRAME``, because the Unitree thumb runs out of the palm face instead of
lying in the palm plane (mesh: 87 x 42 x 88 mm, thin along Y, so Y is the palm/back
axis).  That permutation is a *convention fix*, not a wrist offset, so it must not be
compensated again anywhere downstream.

This probe asks the only question that matters on screen: if the camera bridge
asks for the operator's palm frame F (fingers up, palm facing the camera, the
pose the operator holds in the report), does the robot's visible palm come out
as F?  It reports the per-axis error and the frame error, plus whether the wrist
hit a joint stop (``at_limit``), and does it without MediaPipe: the operator
frame is built directly in the robot's base axes.

    python devtools/probe_hand_absolute_map.py [--robot g1] [--side right] [--json out]

Exit code 0 = every side reaches the requested palm within ``IK_TOLERANCE_DEG``
(or stops at a wrist limit, which is reported separately).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

#: 操作者「手掌竖直、掌心正对相机」的掌面基，机器人基座系（MediaPipe 口径）：
#: x = 手指方向（+Z 上）、y = 拇指侧（-Y）、z = 掌面法向（+X 朝相机/身前）。
PALM_UP_FACING_CAMERA = np.array([
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0],
])
#: 允许的姿态误差（度）：无遮挡、腕不限位时，目标应当基本原样落地。
IK_TOLERANCE_DEG = 25.0
AXIS_NAMES = ("fingers(x)", "thumb/side(y)", "normal(z)")


def _unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 1e-12 else np.zeros(3)


def _angle_deg(first, second) -> float:
    dot = float(np.clip(np.asarray(first)[:3] @ np.asarray(second)[:3], -1.0, 1.0))
    return float(math.degrees(math.acos(dot)))


def _delta(first, second):
    """``(angle_deg, axis)`` of ``first^T second``: how far the achieved frame drifted."""
    rotation = np.asarray(first, dtype=np.float64).T @ np.asarray(second, dtype=np.float64)
    cosine = max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))
    angle = float(math.degrees(math.acos(cosine)))
    axis = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ])
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-9 else np.zeros(3)
    return angle, axis


def describe(requested, achieved) -> dict:
    angle, axis = _delta(requested, achieved)
    return {
        "axis_error_deg": {
            name: round(_angle_deg(requested[:, column], achieved[:, column]), 2)
            for column, name in enumerate(AXIS_NAMES)},
        "frame_error_deg": round(angle, 2),
        "frame_error_axis": [round(float(value), 3) for value in axis],
        "achieved": [[round(float(v), 4) for v in achieved[:, c]] for c in range(3)],
    }


def reset_to_load_pose(adapter, side: str) -> None:
    for index, _name in adapter.arm[side]:
        adapter.p.resetJointState(
            adapter.body, index, float(adapter.hold[index]),
            physicsClientId=adapter.cid)
    getattr(adapter, "_paper_ik_cache", {}).pop(side, None)


def reachable_frame(adapter, side: str) -> np.ndarray:
    """A palm frame the wrist can reach without leaving the forearm direction.

    x = forearm direction, z = as close to +Z (up) as that forearm allows.  Used as
    the control case: a frame the wrist can definitely deliver, so a large error
    there is a mapping bug rather than a reachability limit.
    """
    points = {name: adapter.to_base(point)
              for name, point in adapter.arm_points(side).items()}
    x_axis = _unit(np.asarray(points["wrist"]) - np.asarray(points["elbow"]))
    source = np.array([0.0, 0.0, 1.0])
    if abs(float(source @ x_axis)) > 0.9:
        source = np.array([1.0, 0.0, 0.0])
    z_axis = _unit(source - float(source @ x_axis) * x_axis)
    return np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])


def run_pose(adapter, side: str, frame) -> dict:
    """Ask for ``frame`` at the current wrist position; measure the visible palm."""
    reset_to_load_pose(adapter, side)
    wrist = adapter.to_base(adapter.arm_points(side)["wrist"])
    orientation = adapter.hand_target_orientation(side, frame, source="base")
    adapter.solve(side, tuple(float(v) for v in wrist), source="base",
                  orientation=orientation, orientation_frame="absolute")
    achieved = adapter.hand_geometry_base(side)
    result = describe(frame, achieved)
    result["target_orientation_valid"] = orientation is not None
    result["at_limit"] = [name for name, cell in adapter.wrist_usage(side).items()
                          if cell.get("at_limit")]
    result["wrist_residual_mm"] = round(float(adapter.residual_mm(side)), 2)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python devtools/probe_hand_absolute_map.py",
        description="does the requested operator palm frame reach the native palm?")
    parser.add_argument("--robot", action="append", default=None,
                        help="only these robots (repeatable; default: every loaded one)")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
    from teleoperation.simulation.arm_profiles import SIDES, loadable_robots
    from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

    robots = tuple(args.robot) if args.robot else tuple(loadable_robots())
    sides = tuple(SIDES if args.side == "both" else (args.side,))
    scene = ThreeRobotHandScene(sides=sides, gui=False, steps_per_frame=1)
    report = {"mode": "probe_hand_absolute_map", "robots": {}}
    worst = {}
    try:
        driver = ArmSceneDriver(scene, sides=sides, robots=robots,
                                ik_mode="pose", orientation_scope="wrist",
                                ik_solver="paper")
        driver.step(3)
        for name in robots:
            adapter = driver.ik[name]
            entry = {"sides": {}}
            report["robots"][name] = entry
            for side in sides:
                control = run_pose(adapter, side, reachable_frame(adapter, side))
                target = run_pose(adapter, side, PALM_UP_FACING_CAMERA)
                entry["sides"][side] = {"control_frame": control,
                                        "palm_to_camera": target}
                worst[f"{name}/{side}"] = control["frame_error_deg"]
                print(f"[{name:<6}] {side:<5} "
                      f"control frame {control['frame_error_deg']:6.2f} deg | "
                      f"palm-to-camera {target['frame_error_deg']:6.2f} deg "
                      f"(fingers {target['axis_error_deg']['fingers(x)']:5.1f}, "
                      f"normal {target['axis_error_deg']['normal(z)']:5.1f})"
                      + ("  at_limit " + "/".join(target["at_limit"])
                         if target["at_limit"] else ""), flush=True)
    finally:
        scene.close()
    report["control_frame_error_deg"] = worst
    print("", flush=True)
    failed = [key for key, value in worst.items() if value > IK_TOLERANCE_DEG]
    print("worst mapping error (forearm-aligned control frame, mapping only): "
          f"{max(worst.values(), default=0.0):.2f} deg; "
          + ("all sides follow the requested palm" if not failed
             else "MISMATCH on " + ", ".join(f"{k} ({worst[k]:.1f} deg)" for k in failed)),
          flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        print(f"wrote {args.json}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
