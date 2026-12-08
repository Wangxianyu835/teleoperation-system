"""Vision Pro-only live/replay control: hands, wrist-driven arms and PyBullet.

This entry intentionally uses no data gloves, no NN checkpoint and no dex
dependency. Vision Pro's 25 hand transforms feed a geometric retargeter; wrist
transforms feed the existing wrist tracker and per-robot arm IK.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import ipaddress
import json
import os
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from teleoperation.applications.hand_processing import UnifiedHandPipeline
from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
from teleoperation.applications.vr_native_mapping import (
    apply_native_hand,
    build_mapping,
    map_angles,
)
from teleoperation.data.visionpro_live import VisionProLiveWriter
from teleoperation.inputs.visionpro import VisionProInput, VisionProReplayInput
from teleoperation.retargeting.hand.geometric import GeometricHandRetargeter
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.simulation.arm_scene_driver import ArmSceneDriver
from teleoperation.simulation.robot_loader import read_joint_ranges
from teleoperation.simulation.palm_control import (
    VrPalmSceneController,
    latest_calibration,
)
from teleoperation.simulation.wrist_control import WristSceneController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vision Pro-only realtime/replay teleoperation with geometric hands and wrist-driven arms",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ip", help="Vision Pro Tracking Streamer IP or room code")
    source.add_argument("--input-h5", type=Path, help="recorded Vision Pro transforms")
    parser.add_argument("--headless", action="store_true", help="PyBullet DIRECT mode")
    parser.add_argument("--frames", type=int, default=0, help="0 = until stop")
    parser.add_argument("--fps", type=float, default=30.0, help="source polling/replay rate")
    parser.add_argument("--calibration-frames", type=int, default=20,
                        help="open-hand frames used as each hand's neutral")
    parser.add_argument("--limit-mode", choices=("clamp", "rescale"), default="clamp")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--record-h5", type=Path,
                        help="raw Vision Pro + retargeted L21 recording; live mode defaults to outputs/vr_live")
    parser.add_argument("--view", choices=("auto", "full", "front", "close"),
                        default="auto",
                        help="auto = close view for one robot, full view for comparisons")
    parser.add_argument("--camera-distance", type=float,
                        help="close-view camera distance in metres (default 1.55)")
    parser.add_argument("--steps-per-frame", type=int, default=8)
    parser.add_argument("--max-steps-per-frame", type=int, default=24,
                        help="cap physics catch-up at 0.1 s of simulation per rendered frame")
    parser.add_argument("--robots", nargs="+", choices=("h1_2", "gr1_t2", "g1"),
                        default=("g1",), help="default one robot for realtime performance")
    parser.add_argument("--arm-ik-iterations", type=int, default=60,
                        help="lower values reduce CPU latency; 60 is the validated fast setting")
    parser.add_argument("--arm-update-hz", type=float, default=10.0,
                        help="arm IK update rate; skipped frames hold the last arm target")
    parser.add_argument("--align-arms-posture",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="align robot arms to a level calibration posture")
    parser.add_argument("--arm-max-displacement", type=float, default=0.30,
                        help="maximum Vision Pro wrist displacement in metres")
    parser.add_argument("--arm-displacement-gain", type=float, default=0.55,
                        help="scale applied to Vision Pro wrist displacement")
    parser.add_argument("--arm-slew", type=float, default=0.025,
                        help="maximum arm-target movement per IK update in metres")
    parser.add_argument("--arm-joint-step", type=float, default=0.06,
                        help="maximum arm joint movement per IK update in radians")
    parser.add_argument("--wrist-rotation-gain", type=float, default=1.0,
                        help="scale applied to Vision Pro wrist rotation")
    parser.add_argument("--palm-calibration", type=Path,
                        help="v2 palm calibration JSON; default = latest matching file")
    parser.add_argument("--palm-orientation-gain", type=float, default=0.5,
                        help="scale applied to calibrated palm rotation")
    parser.add_argument("--palm-step-deg", type=float, default=10.0,
                        help="maximum palm-target change per IK update")
    parser.add_argument("--allow-position-fallback",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="allow position IK fallback when both wrist and palm tasks conflict")
    parser.add_argument("--check", action="store_true",
                        help="check dependencies, sample data and robot assets without opening a device")
    return parser


def _source(args):
    if args.input_h5 is not None:
        if not args.input_h5.is_file():
            raise FileNotFoundError(args.input_h5)
        return VisionProReplayInput(args.input_h5, "both"), True
    ip = args.ip or os.environ.get("VISIONPRO_IP", "").strip()
    if not ip:
        candidates = discover_visionpro()
        if len(candidates) == 1:
            ip = candidates[0]
            print(f"已自动发现 Vision Pro：{ip}", flush=True)
        elif candidates:
            print(
                "发现多个可能的 Vision Pro："
                + ", ".join(candidates), flush=True,
            )
    if not ip:
        if args.headless:
            raise ValueError("Pass --ip or --input-h5 when running headless")
        ip = input("Vision Pro Tracking Streamer IP / room code: ").strip()
    if not ip:
        raise ValueError("Vision Pro address is required")
    return VisionProInput(ip, "both"), False


def discover_visionpro(timeout=0.25):
    """Scan only this machine's /24 for the Tracking Streamer port."""
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        local = probe.getsockname()[0]
        probe.close()
    except OSError:
        return []
    network = ipaddress.ip_network(local + "/24", strict=False)
    hosts = [str(host) for host in network.hosts() if str(host) != local]

    def available(host):
        try:
            connection = socket.create_connection((host, 12345), timeout=timeout)
            connection.close()
            return host
        except OSError:
            return None

    found = []
    with ThreadPoolExecutor(max_workers=96) as executor:
        futures = [executor.submit(available, host) for host in hosts]
        for future in as_completed(futures):
            value = future.result()
            if value is not None:
                found.append(value)
    return sorted(found)


def _hand_maps(scene):
    maps = {}
    for robot in scene.robots:
        ranges, indices = read_joint_ranges(robot["body"], scene.cid)
        for side in scene.sides:
            spec = load_hand_spec(robot["type"], side)
            mapping = [
                row for row in build_mapping(robot["type"], side, ranges)
                if row[1] in spec.independent_joint_names
            ]
            if mapping:
                maps[(robot["type"], side)] = (mapping, indices, spec)
    return maps


def check_setup(input_h5=None) -> int:
    required = ("numpy", "scipy", "h5py", "pybullet", "torch", "cv2",
                "mediapipe", "avp_stream", "aiortc", "av", "grpc", "mujoco")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    h5 = input_h5 or Path("outputs/tmp_probe/fake_vr.h5")
    from teleoperation.paths import ROBOTS_ROOT

    robots = ROBOTS_ROOT
    print(f"python={sys.executable}")
    print(f"missing_modules={missing}")
    print(f"sample_h5={h5} exists={h5.is_file()}")
    print(f"robot_assets={robots} exists={robots.is_dir()}")
    return 1 if missing or not h5.is_file() or not robots.is_dir() else 0


def run(args) -> int:
    if args.check:
        return check_setup(args.input_h5)
    if args.frames < 0 or not np.isfinite(args.fps) or args.fps < 0:
        raise ValueError("frames and fps must be finite and nonnegative")
    if args.calibration_frames < 1:
        raise ValueError("calibration-frames must be positive")
    if args.arm_ik_iterations < 1:
        raise ValueError("arm-ik-iterations must be positive")
    if not np.isfinite(args.arm_update_hz) or args.arm_update_hz <= 0:
        raise ValueError("arm-update-hz must be finite and positive")
    if len(set(args.robots)) != len(args.robots):
        raise ValueError("robots must be unique")
    if args.max_steps_per_frame < 1:
        raise ValueError("max-steps-per-frame must be positive")
    if not np.isfinite(args.arm_slew) or args.arm_slew < 0.0:
        raise ValueError("arm-slew must be finite and nonnegative")
    if not np.isfinite(args.arm_joint_step) or args.arm_joint_step < 0.0:
        raise ValueError("arm-joint-step must be finite and nonnegative")
    if (not np.isfinite(args.wrist_rotation_gain)
            or args.wrist_rotation_gain < 0.0):
        raise ValueError("wrist-rotation-gain must be finite and nonnegative")
    if (not np.isfinite(args.palm_orientation_gain)
            or args.palm_orientation_gain < 0.0):
        raise ValueError("palm-orientation-gain must be finite and nonnegative")
    if not np.isfinite(args.palm_step_deg) or args.palm_step_deg < 0.0:
        raise ValueError("palm-step-deg must be finite and nonnegative")
    if args.report is not None and args.report.exists():
        raise FileExistsError(args.report)
    if args.record_h5 is not None and args.record_h5.exists():
        raise FileExistsError(args.record_h5)

    source, replaying = _source(args)
    scene = None
    wrist = None
    recorder = None
    frames = hand_frames = arm_updates = arm_valid_updates = wrist_frames = 0
    physics_steps = 0
    arm_accumulated_seconds = 0.0
    previous = None
    original = None
    started_monotonic = time.monotonic()
    try:
        scene = ThreeRobotHandScene(
            sides=("left", "right"),
            gui=not args.headless,
            steps_per_frame=max(1, args.steps_per_frame),
            robot_types=tuple(args.robots),
        )
        view = args.view
        if view == "auto":
            view = "close" if len(args.robots) == 1 else "full"
        scene.frame_scene(view, close_distance=args.camera_distance)
        arm_driver = ArmSceneDriver(
            scene,
            sides=("left", "right"),
            lock_others=True,
            rest_poses="current",
            elbow_recovery_deg=0,
            ik_iterations=args.arm_ik_iterations,
            ik_mode="position",
            slew_m=args.arm_slew,
            max_joint_step_rad=args.arm_joint_step,
        )
        wrist = WristSceneController(
            arm_driver,
            routes={"left": "left", "right": "right"},
            align_arms=args.align_arms_posture,
            arm_max_displacement_m=args.arm_max_displacement,
            arm_displacement_gain=args.arm_displacement_gain,
            wrist_rotation_gain=args.wrist_rotation_gain,
        )
        palm_control = None
        selected_calibration = args.palm_calibration
        if selected_calibration is None:
            discovered = latest_calibration(args.robots[0])
            if discovered is not None:
                selected_calibration, loaded = discovered
            else:
                loaded = None
        else:
            from teleoperation.retargeting.vr import load_calibrations
            loaded = load_calibrations(selected_calibration)
        if loaded and args.robots[0] in {
            value.robot_type for value in loaded.values()
        }:
            if len(args.robots) != 1:
                raise ValueError("palm-pose control currently requires one robot")
            palm_control = VrPalmSceneController(
                scene,
                arm_driver,
                loaded,
                orientation_gain=args.palm_orientation_gain,
                arm_max_displacement_m=args.arm_max_displacement,
                arm_displacement_gain=args.arm_displacement_gain,
                allow_position_fallback=args.allow_position_fallback,
                max_orientation_step_deg=args.palm_step_deg,
            )
            wrist = palm_control.position
            print(
                f"palm calibration -> {selected_calibration}",
                flush=True,
            )
        else:
            print(
                "palm calibration not found; using legacy wrist-only control",
                flush=True,
            )
        pipeline = UnifiedHandPipeline()
        retargeter = GeometricHandRetargeter(calibration_frames=args.calibration_frames)
        print("preloading hand geometry...", flush=True)
        retargeter.basis("left")
        retargeter.basis("right")
        native_maps = _hand_maps(scene)
        recording_path = args.record_h5
        if recording_path is None and not replaying:
            recording_path = (
                Path("outputs/vr_live") /
                f"vr_live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h5"
            )
        if recording_path is not None:
            recorder = VisionProLiveWriter(
                recording_path,
                timestamp_unit="source_seconds" if replaying else "unix_seconds",
            )
            print(f"recording -> {recording_path}", flush=True)
        print(
            f"VR-only source={'h5 replay' if replaying else 'live WiFi'} "
            f"hands=geometric arms=wrist IK robots={','.join(args.robots)}",
            flush=True,
        )
        print(
            "Hold both hands open, forward and level for calibration. "
            "The robot arms align to the same posture after the wrist "
            "neutral frames are collected.",
            flush=True,
        )

        while scene.alive() and (not args.frames or frames < args.frames):
            tick = time.monotonic()
            try:
                raw = source.next_observation()
            except StopIteration:
                break
            if raw is None:
                time.sleep(1 / args.fps if args.fps else 0)
                continue
            if raw.timestamp is None or not np.isfinite(raw.timestamp):
                raise ValueError("Vision Pro timestamp must be finite")
            stamp = float(raw.timestamp)
            if replaying and original is None:
                original = stamp
            if previous is not None and stamp <= previous:
                raise ValueError("Vision Pro timestamps must strictly increase")
            nominal_dt = 1 / args.fps if args.fps > 0 else 1 / 30.0
            dt = nominal_dt if previous is None else max(1e-6, stamp - previous)
            previous = stamp
            scene.steps_per_frame = max(
                1,
                min(args.max_steps_per_frame, int(round(dt * 240.0))),
            )
            physics_steps += scene.steps_per_frame

            if wrist is not None:
                arm_accumulated_seconds += dt
                arm_interval = 1.0 / args.arm_update_hz
                if any(
                    getattr(raw.wrists.get(side), "orientation_valid", False)
                    for side in ("left", "right")
                ):
                    wrist_frames += 1
                if arm_updates == 0 or arm_accumulated_seconds >= arm_interval:
                    if palm_control is not None:
                        palm_control.update(raw, arm_accumulated_seconds)
                    else:
                        wrist.apply_vr(raw, arm_accumulated_seconds)
                    arm_valid_updates += int(any(
                        tracker.neutral is not None
                        for tracker in wrist.trackers.values()
                    ))
                    arm_accumulated_seconds = 0.0
                    arm_updates += 1

            window = pipeline.process_window(raw)
            result = retargeter.retarget(window) if window is not None else None
            recorded_angles = {"left": None, "right": None}
            applied = 0
            for side in ("left", "right"):
                hand_angles = getattr(result, f"{side}_angles", None)
                if hand_angles is None:
                    continue
                angles = hand_angles.values
                recorded_angles[side] = angles
                for robot in scene.robots:
                    entry = native_maps.get((robot["type"], side))
                    if entry is None:
                        continue
                    mapping, indices, spec = entry
                    mapped_targets, _clipped = map_angles(
                        angles, mapping, limit_mode=args.limit_mode,
                    )
                    independent = np.asarray(
                        [mapped_targets[name] for name in spec.independent_joint_names],
                        dtype=np.float64,
                    )
                    independent = np.clip(
                        independent,
                        spec.bounds[:, 0],
                        spec.bounds[:, 1],
                    )
                    targets = spec.expand(independent)
                    # Coupled URDF joints are only a baseline. Use separately
                    # measured MCP/PIP/IP targets when available so a fist can
                    # curl fully instead of stopping at the mimic ratio.
                    for name, value in mapped_targets.items():
                        if name in targets:
                            targets[name] = float(value)
                    apply_native_hand(
                        scene.p, robot["body"], indices, targets,
                        physics_client_id=scene.cid,
                    )
                scene.applied[side] += 1
                applied += 1

            if recorder is not None:
                recorder.append(frames, raw, recorded_angles)

            scene.step()
            if wrist is not None:
                wrist.record()
            hand_frames += int(applied > 0)
            frames += 1
            if frames % 30 == 0:
                elapsed = (
                    stamp - original
                    if replaying and original is not None
                    else time.monotonic() - started_monotonic
                )
                print(
                    f"frames={frames} hand_frames={hand_frames} "
                    f"wrist_frames={wrist_frames} arm_updates={arm_updates} "
                    f"arm_valid_updates={arm_valid_updates} "
                    f"source_t={elapsed:.2f}s",
                    flush=True,
                )
            if args.fps:
                delay = 1 / args.fps - (time.monotonic() - tick)
                if delay > 0:
                    time.sleep(delay)
    finally:
        try:
            source.close()
        except Exception:
            traceback.print_exc()
        if recorder is not None:
            try:
                recorder.close()
            except Exception:
                traceback.print_exc()
        if scene is not None:
            try:
                scene.close()
            except Exception:
                traceback.print_exc()

    report = {
        "entry": "vr_geometric_control",
        "source": "visionpro",
        "input": "h5" if replaying else "wifi",
        "frames": frames,
        "frames_with_hand_commands": hand_frames,
        "frames_with_tracked_wrists": wrist_frames,
        "hand_backend": "geometric",
        "arm_backend": "wrist_ik",
        "arm_update_hz": args.arm_update_hz,
        "view": view,
        "camera_distance_m": scene.camera_distance,
        "align_arms_posture": args.align_arms_posture,
        "arm_max_displacement_m": args.arm_max_displacement,
        "arm_displacement_gain": args.arm_displacement_gain,
        "arm_ik_mode": "position",
        "arm_slew_m": args.arm_slew,
        "arm_joint_step_rad": args.arm_joint_step,
        "wrist_rotation": "forearm_relative_joint_mapping",
        "wrist_rotation_gain": args.wrist_rotation_gain,
        "palm_control": (
            None if palm_control is None else palm_control.summary()
        ),
        "palm_calibration": (
            None if selected_calibration is None
            else str(selected_calibration)
        ),
        "arm_updates": arm_updates,
        "arm_valid_updates": arm_valid_updates,
        "robots": list(args.robots),
        "arm_ik_iterations": args.arm_ik_iterations,
        "physics_steps": physics_steps,
        "sim_seconds": round(physics_steps / 240.0, 3),
        "calibration_frames": args.calibration_frames,
        "record_h5": None if recorder is None else str(recorder.path),
        "elapsed_seconds": round(time.monotonic() - started_monotonic, 3),
        "hardware_verified": False,
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if hand_frames or arm_valid_updates else 1


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nVR capture stopped.", flush=True)
        return 0
    except Exception as error:
        print(f"[FAIL] VR geometric control: {type(error).__name__}: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
