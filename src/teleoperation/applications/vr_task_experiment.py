"""Run one or all 30 TeleOpBench tasks from live/replayed Vision Pro input."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from teleoperation.applications.vr_task_policy import VrTaskPolicy
from teleoperation.inputs.visionpro import VisionProInput, VisionProReplayInput
from teleoperation.simulation.environment import SimulationEnv
from teleoperation.simulation.tasks import get_tasks_by_level, register_builtin_tasks


def task_order() -> list[str]:
    register_builtin_tasks()
    return [
        task
        for level in range(1, 5)
        for task in get_tasks_by_level(level)
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vision Pro-driven TeleOpBench task experiments",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ip", help="Vision Pro Tracking Streamer IP or room code")
    source.add_argument("--input-h5", type=Path, help="recorded Vision Pro transforms")
    parser.add_argument("--task", action="append",
                        help="task name; repeatable; default = all 30 in level order")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--robot", choices=("h1_2", "gr1_t2", "g1"), default="g1")
    parser.add_argument("--max-sim-seconds", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--calibration-frames", type=int, default=20)
    parser.add_argument("--arm-update-hz", type=float, default=10.0)
    parser.add_argument("--arm-ik-iterations", type=int, default=60)
    parser.add_argument("--limit-mode", choices=("clamp", "rescale"), default="clamp")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--manual-next", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="wait for Enter between trials when rendering live input")
    parser.add_argument("--check", action="store_true",
                        help="validate task list and report setup without devices")
    return parser


def _source(args):
    if args.input_h5 is not None:
        if not args.input_h5.is_file():
            raise FileNotFoundError(args.input_h5)
        return VisionProReplayInput(args.input_h5, "both"), "h5"
    address = args.ip or os.environ.get("VISIONPRO_IP", "").strip()
    if not address:
        if args.headless:
            raise ValueError("Pass --ip or --input-h5 in headless mode")
        address = input("Vision Pro Tracking Streamer IP / room code: ").strip()
    if not address:
        raise ValueError("Vision Pro address is required")
    return VisionProInput(address, "both"), "wifi"


def _wait_for_next(enabled: bool, message: str) -> None:
    if not enabled:
        return
    try:
        input(message)
    except EOFError:
        pass


def _write_outputs(output_dir: Path, metadata: dict, trials: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in dict.fromkeys(row["task"] for row in trials):
        rows = [row for row in trials if row["task"] == task]
        successes = [row for row in rows if row["success"]]
        summary[task] = {
            "trials": len(rows),
            "successes": len(successes),
            "success_rate": len(successes) / len(rows) if rows else 0.0,
            "mean_sim_time_s": (
                float(np.mean([row["sim_time_s"] for row in successes]))
                if successes else None
            ),
            "mean_wall_time_s": (
                float(np.mean([row["wall_time_s"] for row in rows]))
                if rows else None
            ),
        }
    payload = {
        "metadata": metadata,
        "tasks": summary,
        "trials": trials,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "summary.csv").open(
        "w", encoding="utf-8-sig", newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "task", "trial", "success", "sim_time_s", "wall_time_s",
            "frames", "released_to_physics", "reason",
        ])
        writer.writeheader()
        for row in trials:
            writer.writerow({
                key: row.get(key) for key in writer.fieldnames
            })


def run(args) -> int:
    tasks = task_order()
    selected = list(dict.fromkeys(args.task or tasks))
    unknown = [task for task in selected if task not in tasks]
    if unknown:
        raise ValueError(f"Unknown task(s): {unknown}")
    if args.trials < 1:
        raise ValueError("trials must be positive")
    if not np.isfinite(args.max_sim_seconds) or args.max_sim_seconds <= 0:
        raise ValueError("max-sim-seconds must be finite and positive")
    if not np.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("fps must be finite and positive")
    if args.check:
        print(f"tasks={len(tasks)} selected={len(selected)}")
        print("task_order=" + ",".join(selected))
        return 0

    source_kind = "h5" if args.input_h5 is not None else "wifi"
    now = datetime.now()
    output_dir = args.output_dir or (
        Path("outputs/vr_experiments") /
        f"{now.strftime('%Y%m%d_%H%M%S')}_{source_kind}"
    )
    if output_dir.exists():
        raise FileExistsError(output_dir)
    source, source_kind = _source(args)
    manual_next = (
        args.manual_next
        if args.manual_next is not None
        else (source_kind == "wifi" and not args.headless)
    )
    env = None
    rows = []
    started_at = time.time()
    interrupted = False
    failure = None
    try:
        env = SimulationEnv(
            robot_type=args.robot,
            task_name=selected[0],
            render=not args.headless,
            record=False,
            data_dir=str(output_dir / "episode_data"),
        )
        for task_index, task in enumerate(selected):
            for trial in range(1, args.trials + 1):
                if env._render:
                    import pybullet as p
                    if not p.isConnected(env.client):
                        raise RuntimeError("PyBullet GUI window was closed")
                _wait_for_next(
                    manual_next,
                    f"\nPrepare for {task} trial {trial}/{args.trials}; press Enter...",
                )
                env.task_name = task
                env.reset(randomize=False, success_hold_seconds=0.10)
                policy = VrTaskPolicy(
                    env,
                    source,
                    calibration_frames=args.calibration_frames,
                    arm_update_hz=args.arm_update_hz,
                    arm_ik_iterations=args.arm_ik_iterations,
                    limit_mode=args.limit_mode,
                )
                wall_started = time.time()
                success = False
                done = False
                reason = "timeout"
                frames = 0
                try:
                    while not done and env.sim_time < args.max_sim_seconds:
                        tick = time.monotonic()
                        try:
                            action, raw, ready = policy.update()
                        except StopIteration:
                            reason = "input_eof"
                            break
                        if action is None:
                            reason = "input_unavailable"
                            break
                        if not ready:
                            # Keep the GUI responsive while task objects remain
                            # frozen. Calibration time does not consume task time.
                            env.task.apply_action(
                                action,
                                joint_indices=env.action_joint_indices,
                                force=200.0,
                            )
                            if env._render:
                                import pybullet as p
                                if not p.isConnected(env.client):
                                    reason = "simulation_window_closed"
                                    break
                                p.stepSimulation(physicsClientId=env.client)
                            time.sleep(1.0 / args.fps)
                            continue
                        physics_steps = max(
                            1, min(24, int(round(policy.last_dt * 240.0))),
                        )
                        for _ in range(physics_steps):
                            _obs, success, done, _wall_elapsed = env.step(action)
                            if done:
                                break
                        frames += physics_steps
                        delay = 1.0 / args.fps - (time.monotonic() - tick)
                        if delay > 0:
                            time.sleep(delay)
                    if success:
                        reason = "success"
                    elif env.sim_time >= args.max_sim_seconds:
                        reason = "max_sim_seconds"
                finally:
                    policy.close()
                row = {
                    "task": task,
                    "trial": trial,
                    "success": bool(success),
                    "sim_time_s": round(float(env.sim_time), 4),
                    "wall_time_s": round(time.time() - wall_started, 4),
                    "frames": int(frames),
                    "released_to_physics": bool(policy.ready),
                    "reason": reason,
                    "policy": policy.summary(),
                }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            print(
                f"[{task_index + 1}/{len(selected)}] {task} complete",
                flush=True,
            )
    except KeyboardInterrupt:
        interrupted = True
        print("\nExperiment interrupted; writing completed trials.", flush=True)
    except Exception as error:
        failure = error
    finally:
        source.close()
        if env is not None:
            env.close()

    metadata = {
        "source": source_kind,
        "source_address": args.ip if source_kind == "wifi" else None,
        "input_h5": None if args.input_h5 is None else str(args.input_h5),
        "robot": args.robot,
        "trials_per_task": args.trials,
        "max_sim_seconds": args.max_sim_seconds,
        "tasks": selected,
        "task_count": len(selected),
        "started_at": now.isoformat(timespec="seconds"),
        "elapsed_wall_s": round(time.time() - started_at, 3),
        "workspace_layout": "shared_task_registry",
        "hardware_verified": False,
        "interrupted": interrupted,
        "incomplete_reason": (
            "keyboard_interrupt" if interrupted else
            None if failure is None else
            f"{type(failure).__name__}: {failure}"
        ),
    }
    _write_outputs(output_dir, metadata, rows)
    print(
        json.dumps({
            "output_dir": str(output_dir),
            "summary_json": str(output_dir / "summary.json"),
            "summary_csv": str(output_dir / "summary.csv"),
            "trials": len(rows),
            "successes": sum(row["success"] for row in rows),
        }, ensure_ascii=False),
        flush=True,
    )
    if failure is not None:
        raise failure
    return 130 if interrupted else 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nVR task experiment stopped.", flush=True)
        return 130
    except Exception as error:
        print(f"[FAIL] VR task experiment: {type(error).__name__}: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
