"""Guided Vision Pro palm-frame calibration and diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
from teleoperation.data.visionpro_live import VisionProLiveWriter
from teleoperation.inputs.visionpro import VisionProInput, VisionProReplayInput
from teleoperation.retargeting.vr import (
    PalmCalibration,
    calibration_from_samples,
    robot_palm_frame,
    source_palm_frame,
)
from teleoperation.retargeting.vr.calibration import (
    rotation_angle_deg,
    save_calibrations,
)
from teleoperation.simulation.arm_scene_driver import ArmSceneDriver
from teleoperation.simulation.wrist_control import WristSceneController


STAGES = (
    ("neutral", "双臂向前平伸，掌心向下，五指自然张开并保持不动", 10.0),
    ("palm_down", "缓慢将双侧掌心转向地板，然后转回中间", 5.0),
    ("palm_up", "缓慢将双侧掌心转向天花板，然后转回中间", 5.0),
    ("wrist_left", "双手缓慢向左偏腕，完成后回到中间", 5.0),
    ("wrist_right", "双手缓慢向右偏腕，完成后回到中间", 5.0),
    ("elbows", "缓慢屈肘和伸肘，肩部尽量保持不动", 5.0),
    ("fist", "缓慢张开双手，然后完全握拳，再张开", 5.0),
)

STAGE_NAMES_ZH = {
    "neutral": "中性姿势",
    "palm_down": "掌心向下",
    "palm_up": "掌心向上",
    "wrist_left": "手腕左偏",
    "wrist_right": "手腕右偏",
    "elbows": "屈肘伸肘",
    "fist": "张开握拳",
}


def stage_zh(stage):
    return STAGE_NAMES_ZH.get(stage, stage)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate and visualize Vision Pro versus robot palm frames",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ip")
    source.add_argument("--input-h5", type=Path)
    parser.add_argument("--robot", choices=("h1_2", "gr1_t2", "g1"), default="h1_2")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--stage-seconds", type=float, default=None)
    parser.add_argument("--calibration-frames", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--guided", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--arm-ik-iterations", type=int, default=60)
    return parser


def _source(args):
    if args.input_h5 is not None:
        if not args.input_h5.is_file():
            raise FileNotFoundError(args.input_h5)
        return VisionProReplayInput(args.input_h5, "both"), "h5"
    address = args.ip or os.environ.get("VISIONPRO_IP", "").strip()
    if not address:
        if args.headless:
            raise ValueError("--ip or --input-h5 is required in headless mode")
        address = input("请输入 Vision Pro Tracking Streamer 显示的 IP 或房间码：").strip()
    if not address:
        raise ValueError("Vision Pro address is required")
    return VisionProInput(address, "both"), "wifi"


def _wait(message, guided):
    if not guided:
        return
    try:
        input(message)
    except EOFError:
        pass


def _line_ids(pybullet, existing, start, end, color, client):
    return pybullet.addUserDebugLine(
        np.asarray(start).tolist(), np.asarray(end).tolist(), color,
        lineWidth=4, replaceItemUniqueId=existing,
        physicsClientId=client,
    )


def run(args) -> int:
    if not np.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("fps must be finite and positive")
    if args.calibration_frames < 5:
        raise ValueError("calibration-frames must be at least 5")
    if args.max_frames < 0:
        raise ValueError("max-frames must be nonnegative")
    source, source_kind = _source(args)
    now = datetime.now()
    output = args.output_dir or (
        Path("outputs/vr_calibration")
        / f"{now.strftime('%Y%m%d_%H%M%S')}_{source_kind}"
    )
    output.mkdir(parents=True, exist_ok=False)
    h5_path = output / "probe_input.h5"
    csv_path = output / "probe_report.csv"
    calibration_path = output / f"{args.robot}_calibration.json"
    summary_path = output / "summary.json"
    guided = (
        args.guided if args.guided is not None
        else (source_kind == "wifi" and not args.headless)
    )

    scene = ThreeRobotHandScene(
        sides=("left", "right"),
        gui=not args.headless,
        steps_per_frame=8,
        robot_types=(args.robot,),
    )
    writer = None
    samples = {side: {"source": [], "robot": [], "wrist": []}
               for side in ("left", "right")}
    calibrations: dict[str, PalmCalibration] = {}
    stage_errors = {}
    neutral_diagnostics = {}
    line_ids = {}
    rows_written = 0
    previous_timestamp = None
    arm_accumulated = 0.0
    frame_index = 0
    started = time.monotonic()
    failure = None
    try:
        scene.frame_scene("close", close_distance=1.5)
        arm_driver = ArmSceneDriver(
            scene, sides=("left", "right"), lock_others=True,
            rest_poses="current", elbow_recovery_deg=0,
            ik_iterations=max(1, args.arm_ik_iterations),
            ik_mode="position", slew_m=0.025, max_joint_step_rad=0.06,
        )
        wrist = WristSceneController(
            arm_driver, align_arms=True,
            arm_max_displacement_m=0.30,
            arm_displacement_gain=0.55,
            wrist_rotation_gain=1.0,
        )
        writer = VisionProLiveWriter(h5_path)
        stream = csv_path.open("w", encoding="utf-8-sig", newline="")
        csv_writer = csv.DictWriter(stream, fieldnames=[
            "frame", "stage", "side", "source_valid", "robot_valid",
            "source_normal_x", "source_normal_y", "source_normal_z",
            "actual_normal_x", "actual_normal_y", "actual_normal_z",
            "desired_normal_x", "desired_normal_y", "desired_normal_z",
            "palm_error_deg", "forearm_error_deg", "wrist_x", "wrist_y",
            "wrist_z",
        ])
        csv_writer.writeheader()
        adapter = arm_driver.ik[args.robot]
        body = scene.robots[0]["body"]
        infos = [
            scene.p.getJointInfo(body, index, physicsClientId=scene.cid)
            for index in range(scene.p.getNumJoints(
                body, physicsClientId=scene.cid,
            ))
        ]
        link_map = {
            info[12].decode(): index for index, info in enumerate(infos)
        }

        def process_frame(stage):
            nonlocal previous_timestamp, arm_accumulated, frame_index
            nonlocal rows_written
            raw = source.next_observation()
            if raw is None:
                return None
            stamp = float(raw.timestamp)
            dt = (1.0 / args.fps if previous_timestamp is None
                  else max(1e-6, stamp - previous_timestamp))
            previous_timestamp = stamp
            arm_accumulated += dt
            if frame_index % 3 == 0 or arm_accumulated >= 1.0 / 10.0:
                wrist.apply_vr(raw, arm_accumulated)
                arm_accumulated = 0.0
            writer.append(frame_index, raw, {"left": None, "right": None})
            scene.step()
            frame_index += 1
            palms = {}
            robots = {}
            for side in ("left", "right"):
                palms[side] = source_palm_frame(
                    None, raw.hands.get(side),
                    raw.metadata.get(side + "_forearm_transforms"),
                    side, stamp,
                )
                wrist_observation = raw.wrists.get(side)
                if wrist_observation is not None and wrist_observation.orientation_valid:
                    from scipy.spatial.transform import Rotation
                    matrix = np.eye(4)
                    matrix[:3, :3] = Rotation.from_quat(
                        wrist_observation.orientation_xyzw,
                    ).as_matrix()
                    matrix[:3, 3] = wrist_observation.position
                    palms[side] = source_palm_frame(
                        matrix, raw.hands.get(side),
                        raw.metadata.get(side + "_forearm_transforms"),
                        side, stamp,
                    )
                robots[side] = robot_palm_frame(
                    scene.p, body, scene.cid, args.robot, side,
                    adapter.ee[side][0], link_map=link_map,
                )
                tracker = wrist.trackers[side]
                neutral_diagnostics[side] = {
                    "wrist_state": tracker.status,
                    "wrist_reason": tracker.reason,
                    "source_valid": bool(palms[side].valid),
                    "robot_valid": bool(robots[side].valid),
                    "residual_mm": (
                        None if side not in adapter.last_target_world
                        else round(float(adapter.residual_mm(side)), 3)
                    ),
                    "samples": len(samples[side]["source"]),
                }
                if (stage == "neutral" and tracker.neutral is not None
                        and palms[side].valid and robots[side].valid
                        and adapter.residual_mm(side) <= 120.0
                        and len(samples[side]["source"]) < args.calibration_frames):
                    samples[side]["source"].append(palms[side].world_rotation)
                    samples[side]["robot"].append(robots[side].palm_rotation)
                    samples[side]["wrist"].append(robots[side].wrist_rotation)

                desired = None
                error = None
                forearm_error = None
                calibration = calibrations.get(side)
                if calibration is not None and palms[side].valid:
                    desired = calibration.target_palm_rotation(
                        palms[side].world_rotation,
                    )
                    error = rotation_angle_deg(
                        desired, robots[side].palm_rotation,
                    )
                    if palms[side].forearm_direction is not None:
                        wanted = calibration.source_to_robot @ palms[side].forearm_direction
                        forearm_error = float(np.rad2deg(np.arccos(np.clip(
                            np.dot(wanted, robots[side].forearm_direction),
                            -1.0, 1.0,
                        ))))
                    stage_errors.setdefault(stage, {}).setdefault(
                        side, [],
                    ).append(error)
                source_normal = palms[side].normal
                actual_normal = robots[side].normal
                desired_normal = (
                    actual_normal if desired is None else desired[:, 1]
                )
                origin = robots[side].palm_origin
                if not args.headless:
                    line_ids[(side, "source")] = _line_ids(
                        scene.p, line_ids.get((side, "source"), -1),
                        origin, origin + 0.12 * desired_normal,
                        (1, 0, 0), scene.cid,
                    )
                    line_ids[(side, "actual")] = _line_ids(
                        scene.p, line_ids.get((side, "actual"), -1),
                        origin, origin + 0.12 * actual_normal,
                        (0, 1, 1), scene.cid,
                    )
                row = {
                    "frame": frame_index - 1,
                    "stage": stage,
                    "side": side,
                    "source_valid": bool(palms[side].valid),
                    "robot_valid": bool(robots[side].valid),
                    "source_normal_x": float(source_normal[0]),
                    "source_normal_y": float(source_normal[1]),
                    "source_normal_z": float(source_normal[2]),
                    "actual_normal_x": float(actual_normal[0]),
                    "actual_normal_y": float(actual_normal[1]),
                    "actual_normal_z": float(actual_normal[2]),
                    "desired_normal_x": float(desired_normal[0]),
                    "desired_normal_y": float(desired_normal[1]),
                    "desired_normal_z": float(desired_normal[2]),
                    "palm_error_deg": "" if error is None else round(error, 4),
                    "forearm_error_deg": (
                        "" if forearm_error is None else round(forearm_error, 4)
                    ),
                    "wrist_x": float(robots[side].wrist_origin[0]),
                    "wrist_y": float(robots[side].wrist_origin[1]),
                    "wrist_z": float(robots[side].wrist_origin[2]),
                }
                csv_writer.writerow(row)
                rows_written += 1
            return raw

        for stage_number, (stage, instruction, default_seconds) in enumerate(STAGES):
            seconds = (default_seconds if args.stage_seconds is None
                       else args.stage_seconds)
            _wait(f"\n[{stage_zh(stage)}] {instruction}。准备好后按回车开始……", guided)
            print(f"\n[{stage_zh(stage)}] {instruction}", flush=True)
            if stage == "neutral":
                timeout = max(30.0, seconds)
                deadline = time.monotonic() + timeout
                next_progress = 0.0
                while time.monotonic() < deadline:
                    if args.max_frames and frame_index >= args.max_frames:
                        break
                    try:
                        process_frame(stage)
                    except StopIteration:
                        break
                    if all(len(samples[side]["source"]) >= args.calibration_frames
                           for side in ("left", "right")):
                        break
                    now_monotonic = time.monotonic()
                    if now_monotonic - started >= next_progress:
                        print(
                            "中性标定采样："
                            f"左手={len(samples['left']['source'])}/"
                            f"{args.calibration_frames} "
                            f"右手={len(samples['right']['source'])}/"
                            f"{args.calibration_frames} "
                            f"腕部={neutral_diagnostics.get('left', {}).get('wrist_state')}/"
                            f"{neutral_diagnostics.get('right', {}).get('wrist_state')}",
                            flush=True,
                        )
                        next_progress += 1.0
                    time.sleep(1.0 / args.fps)
                for side in ("left", "right"):
                    values = samples[side]
                    if len(values["source"]) >= args.calibration_frames:
                        calibrations[side] = calibration_from_samples(
                            args.robot, side, values["source"],
                            values["robot"], values["wrist"],
                        )
                if set(calibrations) != {"left", "right"}:
                    raise RuntimeError(
                        "中性姿势没有采集到足够的有效掌心帧："
                        + json.dumps(neutral_diagnostics, ensure_ascii=False)
                    )
                save_calibrations(calibration_path, calibrations)
                print(f"掌心标定完成：{calibration_path}", flush=True)
            else:
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    if args.max_frames and frame_index >= args.max_frames:
                        break
                    try:
                        process_frame(stage)
                    except StopIteration:
                        break
                    time.sleep(1.0 / args.fps)
            if args.max_frames and frame_index >= args.max_frames:
                break
    except Exception as error:
        failure = error
    finally:
        if writer is not None:
            writer.close()
        source.close()
        try:
            stream.close()
        except (NameError, UnboundLocalError):
            pass
        scene.close()

    summary = {
        "source": source_kind,
        "robot": args.robot,
        "frames": frame_index,
        "rows": rows_written,
        "guided": guided,
        "failure": None if failure is None else f"{type(failure).__name__}: {failure}",
        "elapsed_wall_s": round(time.monotonic() - started, 3),
        "calibration_file": str(calibration_path),
        "stage_palm_error_deg": {
            stage: {
                side: {
                    "mean": float(np.mean(values)),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(np.max(values)),
                }
                for side, values in per_side.items() if values
            }
            for stage, per_side in stage_errors.items()
        },
        "calibrations": {
            side: calibration.to_dict()
            for side, calibration in calibrations.items()
        },
        "neutral_diagnostics": neutral_diagnostics,
    }
    summary_path.write_text(json.dumps(
        summary, ensure_ascii=False, indent=2,
    ), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output),
        "calibration": str(calibration_path),
        "report": str(csv_path),
        "input_h5": str(h5_path),
        "summary": str(summary_path),
        "frames": frame_index,
    }, ensure_ascii=False), flush=True)
    if failure is not None:
        raise failure
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\n掌心标定已停止。", flush=True)
        return 130
    except Exception as error:
        print(f"[失败] VR 掌心标定：{type(error).__name__}: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
