"""Apple Vision Pro arm check in an empty three-robot PyBullet scene.

Each robot shows two arms at the same time:

    cyan   = the VR-mapped target upper arm / forearm
    yellow = the robot's measured upper arm / forearm
    red    = elbow-target error

This is a visual debugging entry for "my elbow points one way, the robot's
elbow points another". It deliberately contains no task objects.

Usage::

    python vr\\run_vr_arm_quickcheck.py --vr-ip 10.23.254.126
    python vr\\run_vr_arm_quickcheck.py --vr-ip 10.23.254.126 --seconds 30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("h1_2", "gr1_t2", "g1")


def direction_error_deg(first, second) -> float | None:
    """Angle between two 3D directions in degrees; ``None`` for a degenerate input."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    lengths = np.linalg.norm(first), np.linalg.norm(second)
    if first.shape != (3,) or second.shape != (3,) or min(lengths) <= 1e-9:
        return None
    cosine = float(np.dot(first, second) / (lengths[0] * lengths[1]))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def aligned_paper_target(position, paper_origin, robot_origin):
    """Apply an absolute wrist displacement after aligning both neutral frames."""
    if position is None or paper_origin is None or robot_origin is None:
        return None
    position = np.asarray(position, dtype=np.float64)
    paper_origin = np.asarray(paper_origin, dtype=np.float64)
    robot_origin = np.asarray(robot_origin, dtype=np.float64)
    if (position.shape != (3,) or paper_origin.shape != (3,)
            or robot_origin.shape != (3,)):
        return None
    return tuple(float(v) for v in robot_origin + position - paper_origin)


def _bridge_inputs(driver):
    """Measure each robot's own arm lengths and loaded shoulder/elbow/wrist."""
    links, anchors = {}, {}
    for robot, adapter in driver.ik.items():
        links[robot], anchors[robot] = {}, {}
        for side in driver.sides:
            points = adapter.arm_points(side)
            shoulder = np.asarray(points["upper"], dtype=np.float64)
            elbow = np.asarray(points["elbow"], dtype=np.float64)
            wrist = np.asarray(points["wrist"], dtype=np.float64)
            links[robot][side] = {
                "upper": float(np.linalg.norm(elbow - shoulder)),
                "fore": float(np.linalg.norm(wrist - elbow)),
            }
            anchors[robot][side] = {
                "shoulder": list(adapter.to_base(shoulder)),
                "elbow": list(adapter.to_base(elbow)),
                "wrist": list(adapter.to_base(wrist)),
            }
    return links, anchors


def _solve_and_apply(driver, side, positions, orientation):
    """Match the paper: send the wrist pose only and let IK choose the elbow."""
    reports = {}
    for robot, adapter in driver.ik.items():
        if driver.track_posture:
            adapter.record_posture(side)
        if robot == "g1":
            values = adapter.solve(
                side, positions[robot], source="base",
                orientation=orientation, orientation_frame="neutral")
        else:
            values = adapter.solve(side, positions[robot], source="base")
            if orientation is not None:
                values = adapter.refine_orientation(
                    side, positions[robot], orientation, source="base",
                    orientation_frame="neutral", arm_values=values)
        reports[robot] = {"joints": values}
    driver.apply_solutions(side, reports)


def _set_line(store, key, start, end, color, width=3):
    p = store["p"]
    kwargs = dict(lineColorRGB=color, lineWidth=width, lifeTime=0,
                  physicsClientId=store["cid"])
    previous = store["lines"].get(key)
    if previous is None:
        store["lines"][key] = p.addUserDebugLine(start, end, **kwargs)
    else:
        p.addUserDebugLine(start, end, replaceItemUniqueId=previous, **kwargs)


def _set_text(store, key, text, position, color):
    p = store["p"]
    kwargs = dict(textColorRGB=color, textSize=0.8, lifeTime=0,
                  physicsClientId=store["cid"])
    previous = store["texts"].get(key)
    if previous is None:
        store["texts"][key] = p.addUserDebugText(text, position, **kwargs)
    else:
        p.addUserDebugText(text, position, replaceItemUniqueId=previous, **kwargs)


def _draw_arm_debug(scene, driver, bridge, targets, side, stats):
    """Draw target vs measured arms and accumulate elbow/direction errors."""
    store = scene.__dict__.setdefault(
        "_vr_arm_debug", {"p": scene.p, "cid": scene.cid, "lines": {}, "texts": {}})
    for robot, adapter in driver.ik.items():
        target = targets[robot][side]
        if target.position is None:
            continue
        target_wrist = np.asarray(adapter.to_world(target.position), dtype=np.float64)
        actual = adapter.arm_points(side)
        actual_shoulder = np.asarray(actual["upper"], dtype=np.float64)
        actual_elbow = np.asarray(actual["elbow"], dtype=np.float64)
        actual_wrist = np.asarray(actual["wrist"], dtype=np.float64)
        entry = stats.setdefault((robot, side), {
            "upper": [], "fore": [], "elbow_mm": [], "wrist_mm": [],
            "target_z": [], "actual_z": [], "hand_axes": []})
        entry["wrist_mm"].append(
            1000.0 * float(np.linalg.norm(actual_wrist - target_wrist)))
        entry["target_z"].append(float(target_wrist[2]))
        entry["actual_z"].append(float(actual_wrist[2]))
        entry["hand_axes"].append(float(adapter.hand_frame_error_deg(side)))

        if target.elbow is None:
            mark = 0.025
            for axis, color in enumerate(([1.0, 0.0, 0.0],
                                          [0.0, 1.0, 0.0],
                                          [0.0, 0.0, 1.0])):
                offset = np.zeros(3)
                offset[axis] = mark
                _set_line(store, (robot, side, "target_wrist", axis),
                          target_wrist - offset, target_wrist + offset, color, width=2)
            _set_text(store, (robot, side, "target_text"), "VR wrist",
                      target_wrist + np.array([0.0, 0.0, 0.035]),
                      [0.0, 0.9, 1.0])
            continue

        target_elbow = np.asarray(adapter.to_world(target.elbow), dtype=np.float64)
        _set_line(store, (robot, side, "target_upper"),
                  actual_shoulder, target_elbow, [0.0, 0.9, 1.0])
        _set_line(store, (robot, side, "target_fore"),
                  target_elbow, target_wrist, [0.0, 0.6, 1.0])
        _set_line(store, (robot, side, "actual_upper"),
                  actual_shoulder, actual_elbow, [1.0, 0.9, 0.0])
        _set_line(store, (robot, side, "actual_fore"),
                  actual_elbow, actual_wrist, [1.0, 0.55, 0.0])
        _set_line(store, (robot, side, "elbow_error"),
                  target_elbow, actual_elbow, [1.0, 0.15, 0.15], width=2)
        _set_text(store, (robot, side, "target_text"), "VR elbow ref",
                  target_elbow + np.array([0.0, 0.0, 0.035]),
                  [0.0, 0.9, 1.0])
        _set_text(store, (robot, side, "actual_text"), "robot elbow",
                  actual_elbow + np.array([0.0, 0.0, -0.035]),
                  [1.0, 0.9, 0.0])

        hand_target = adapter.last_hand_frame_base.get(side)
        hand_actual = adapter.hand_geometry_base(side)
        if hand_target is not None and hand_actual is not None:
            for key, frame, color in (("target_palm", hand_target, [0.0, 0.9, 1.0]),
                                      ("actual_palm", hand_actual, [1.0, 0.9, 0.0])):
                for index, axis_color in enumerate((
                        color, [0.9, 0.2, 0.9], color)):
                    axis = np.asarray(frame, dtype=np.float64)[:, index]
                    axis /= max(np.linalg.norm(axis), 1e-9)
                    _set_line(store, (robot, side, key, index),
                              actual_wrist, actual_wrist + 0.12 * axis,
                              axis_color, width=4 if index == 2 else 2)

        upper_error = direction_error_deg(target_elbow - actual_shoulder,
                                          actual_elbow - actual_shoulder)
        fore_error = direction_error_deg(target_wrist - target_elbow,
                                         actual_wrist - actual_elbow)
        elbow_error_mm = 1000.0 * float(np.linalg.norm(actual_elbow - target_elbow))
        entry["upper"].append(upper_error)
        entry["fore"].append(fore_error)
        entry["elbow_mm"].append(elbow_error_mm)


def _stats(values):
    usable = np.asarray([value for value in values if value is not None],
                        dtype=np.float64)
    if not usable.size:
        return {"median": None, "p90": None, "max": None}
    return {"median": round(float(np.median(usable)), 2),
            "p90": round(float(np.percentile(usable, 90)), 2),
            "max": round(float(np.max(usable)), 2)}


def _last(values):
    return values[-1] if values else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VR arm direction check on three robots")
    parser.add_argument("--vr-ip", required=True, help="Tracking Streamer IPv4")
    parser.add_argument("--side", choices=("left", "right", "both"), default="right")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="0 = run until the PyBullet window closes")
    parser.add_argument("--calibrate-frames", type=int, default=30)
    parser.add_argument("--arm-map", choices=("posture", "chain", "segments"),
                        default="posture", help="A/B the operator-to-wrist map")
    parser.add_argument("--target-mode", choices=("posture", "paper"),
                        default="paper",
                        help="paper = Unitree-style absolute head-relative wrist")
    parser.add_argument("--hand-roll", type=float, default=180.0,
                        help="roll about the finger axis before native-hand mapping")
    parser.add_argument("--wrist-step-deg", type=float, default=0.0,
                        help="max wrist-joint change per frame; 0 disables")
    parser.add_argument("--arm-filter", choices=("on", "off"), default="off",
                        help="adaptive camera-arm filter; normally off for AVP")
    parser.add_argument("--orientation-rate-deg-s", type=float, default=0.0,
                        help="relative palm rate clamp; 0 disables")
    parser.add_argument("--orientation-step-deg", type=float, default=0.0,
                        help="relative palm per-frame clamp; 0 disables")
    parser.add_argument("--physics-steps", type=int, default=8,
                        help="240 Hz physics substeps per control frame; 8 is realtime at 30 fps")
    parser.add_argument("--robot", action="append", choices=ROBOTS,
                        help="run only this robot (repeatable)")
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    robots = tuple(dict.fromkeys(args.robot or ROBOTS))
    sides = ("left", "right") if args.side == "both" else (args.side,)
    from teleoperation.applications.three_robot_scene import (
        PHYSICS_DT, ThreeRobotHandScene,
    )
    from teleoperation.inputs.visionpro_frames import VisionProFrameSource
    from teleoperation.simulation.arm_profiles import profile_for
    from teleoperation.simulation.arm_realtime import RealtimeArmBridge
    from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

    report_path = (args.report or
                   ROOT / "outputs" / "vr_arm_quickcheck" /
                   f"vr_arm_{time.strftime('%Y%m%d_%H%M%S')}.json")
    scene = ThreeRobotHandScene(
        sides=sides, gui=True, steps_per_frame=args.physics_steps,
        robot_types=robots)
    if scene.gui and len(robots) == 1:
        from teleoperation.applications.three_robot_scene import LAYOUT_X

        scene.p.resetDebugVisualizerCamera(
            cameraDistance=1.8, cameraYaw=90.0, cameraPitch=-10.0,
            cameraTargetPosition=[LAYOUT_X[robots[0]], 0.0, 0.85],
            physicsClientId=scene.cid)
    source = None
    stats = {}
    processed = 0
    calibrated = False
    posture_summary = {}
    paper_origins = {}
    robot_origins = {}
    try:
        driver = ArmSceneDriver(
            scene, sides=sides, robots=robots, ik_mode="pose",
            rest_poses="current", lock_others=True,
            orientation_scope="wrist",
            wrist_joint_step_deg=args.wrist_step_deg,
            ik_solver="paper")
        links, anchors = _bridge_inputs(driver)
        bridge = RealtimeArmBridge(
            [profile_for(robot) for robot in robots], sides=sides,
            robot_links=links, anchors=anchors, map_mode=args.arm_map,
            orientation="on", orientation_mode="hand_base",
            hand_roll_deg=args.hand_roll, calibration_frames=args.calibrate_frames,
            calibrate_mode="track", jitter_filter=(args.arm_filter == "on"),
            max_orientation_rate_deg_s=args.orientation_rate_deg_s,
            max_orientation_step_deg=args.orientation_step_deg)
        source = VisionProFrameSource(ip=args.vr_ip, side=args.side)
        print("[vr-arm] cyan=VR target, yellow=robot actual, red=elbow error",
              flush=True)
        print("[vr-arm] Hold the right hand still until calibration completes.",
              flush=True)

        last = time.monotonic()
        started = last
        while scene.alive():
            if args.seconds > 0.0 and time.monotonic() - started >= args.seconds:
                break
            window = source.next_frame()
            upper = source.arms()
            raw = source.last_raw_frame or {}
            now = time.monotonic()
            frame_dt = max(now - last, 1e-3)
            last = now
            # Keep simulation time aligned with wall time. At 12 Hz input,
            # four fixed substeps run five times slower than reality.
            scene.steps_per_frame = max(
                1, min(48, int(round(frame_dt / PHYSICS_DT))))
            # A straight raised hand often leaves the 25-point hand model
            # before the wrist/arm transforms do. The arm source remains valid.
            if upper is None:
                scene.step()
                continue
            targets = bridge.update(
                arms_world=upper, hands=raw, frame_dt=frame_dt)
            orientations = bridge.orientation_target()
            for side in sides:
                if args.target_mode == "paper":
                    raw_positions = {
                        robot: source.paper_wrist_position(side, robot)
                        for robot in robots}
                    if not bridge.calibrating:
                        for robot in robots:
                            if robot not in raw_positions:
                                continue
                            key = (robot, side)
                            if key not in paper_origins and raw_positions[robot] is not None:
                                paper_origins[key] = raw_positions[robot]
                                robot_origins[key] = driver.ik[robot].to_base(
                                    driver.ik[robot].arm_points(side)["wrist"])
                    positions = {
                        robot: aligned_paper_target(
                            raw_positions[robot], paper_origins.get((robot, side)),
                            robot_origins.get((robot, side)))
                        for robot in robots}
                else:
                    positions = {
                        robot: targets[robot][side].position for robot in robots
                        if targets[robot][side].position is not None}
                if (len(positions) == len(robots)
                        and all(position is not None
                                for position in positions.values())):
                    _solve_and_apply(
                        driver, side, positions, orientations[side])
                _draw_arm_debug(scene, driver, bridge, targets, side, stats)
            scene.step()
            processed += 1
            if bridge.calibrating and processed % 10 == 0:
                print(f"[vr-arm] {bridge.status()}", flush=True)
            elif not bridge.calibrating and not calibrated:
                calibrated = True
                print("[vr-arm] cal=ok; move the elbow now", flush=True)
            if processed % 30 == 0:
                parts = []
                for robot in robots:
                    entry = stats.get((robot, sides[0]), {})
                    upper_now = _last(entry.get("upper", []))
                    elbow_now = _last(entry.get("elbow_mm", []))
                    wrist_now = _last(entry.get("wrist_mm", []))
                    hand_now = _last(entry.get("hand_axes", []))
                    parts.append(
                        f"{robot}: upper={upper_now if upper_now is None else round(upper_now, 1)}deg "
                        f"elbow={elbow_now if elbow_now is None else round(elbow_now, 0)}mm "
                        f"wrist={wrist_now if wrist_now is None else round(wrist_now, 0)}mm "
                        f"hand={hand_now if hand_now is None else round(hand_now, 1)}deg")
                print(f"[vr-arm] frame {processed}: " + " | ".join(parts), flush=True)
        if processed:
            posture_summary = driver.posture_summary()
    finally:
        if source is not None:
            source.release()
        scene.close()

    payload = {
        "source": "visionpro",
        "robots": list(robots),
        "sides": list(sides),
        "arm_map": args.arm_map,
        "target_mode": ("paper_aligned" if args.target_mode == "paper"
                        else args.target_mode),
        "frames": processed,
        "posture": posture_summary,
        "metrics": {
            f"{robot}/{side}": {
                "upper_direction_deg": _stats(values["upper"]),
                "forearm_direction_deg": _stats(values["fore"]),
                "elbow_error_mm": _stats(values["elbow_mm"]),
                "wrist_error_mm": _stats(values["wrist_mm"]),
                "target_z_m": [round(min(values["target_z"]), 4),
                               round(max(values["target_z"]), 4)],
                "actual_z_m": [round(min(values["actual_z"]), 4),
                               round(max(values["actual_z"]), 4)],
                "hand_axes_error_deg": _stats(values["hand_axes"]),
            }
            for (robot, side), values in sorted(stats.items())
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[vr-arm] report: {report_path}", flush=True)
    return 0 if processed else 1


if __name__ == "__main__":
    raise SystemExit(main())
