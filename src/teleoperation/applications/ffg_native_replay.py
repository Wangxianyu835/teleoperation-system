"""Replay recorded FFG angles on H1-2, GR1-T2 and G1 in one PyBullet scene."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import time

import numpy as np

from ffg_capture.replay import load_ffg_session
from teleoperation.applications.ffg_replay import SIDES, make_mapper, timed_samples
from teleoperation.applications.robot_commands import RobotCommandAssembler
from teleoperation.contracts.robot_control import RobotPartCommand
from teleoperation.retargeting.hand.ffg_mapping import FFGCalibration
from teleoperation.retargeting.hand.joint_commands import JointCommandPipeline
from teleoperation.robots.control_spec import load_robot_control_spec
from teleoperation.simulation.robot_backends import SimulationGroup
from teleoperation.simulation.robot_output import RobotOutput
from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder


TARGETS = ("h1_2", "gr1_t2", "g1")


def wait_for_preview(scene, deadline=None):
    while scene.alive():
        keys = scene.p.getKeyboardEvents(physicsClientId=scene.cid)
        if keys.get(ord("q"), 0) & scene.p.KEY_WAS_TRIGGERED:
            return False
        remaining = 0.02 if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(remaining, 0.02))
    return False


def replay(path, *, preview=False, speed=1.0, calibrations=None):
    """Drive the existing motor backends and report measured joint motion."""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Replay speed must be positive and finite")
    recordings = load_ffg_session(path)
    normalizers = {}
    for side, (_, embedded) in recordings.items():
        calibration = (calibrations or {}).get(side, embedded)
        if calibration is None:
            raise ValueError(f"No calibration for {side} FFG")
        normalizers[side] = FFGCalibration(side, calibration)

    specs = {model: load_robot_control_spec(model, resource_overrides={"parts": "hands"})
             for model in TARGETS}
    hands = {spec.key: spec for robot in specs.values() for spec in robot.hand_specs.values()}
    mappers = {key: make_mapper(spec, normalizers[spec.side]) for key, spec in hands.items()
               if spec.side in normalizers}
    commands = JointCommandPipeline(hands)
    initial = {model: spec.reference_frame(0, 0) for model, spec in specs.items()}
    assembler = RobotCommandAssembler(specs, initial)
    recording_counts = {side: Counter(samples=0, invalid=0) for side in recordings}
    statuses = {key: Counter(tracking=0, holding=0, initialized=0) for key in hands}
    commanded_excursion = dict.fromkeys(hands, 0.0)
    measured_excursion = dict.fromkeys(hands, 0.0)
    peak_error = dict.fromkeys(hands, 0.0)
    measured_min = {key: np.full(len(spec.joint_names), np.inf) for key, spec in hands.items()}
    measured_max = {key: -values.copy() for key, values in measured_min.items()}

    group = SimulationGroup(gui=preview)
    output = None
    completed = True
    origin = min(int(data.host_time_ns[0]) for data, _ in recordings.values())
    try:
        builder = RobotPartSceneBuilder()
        backends = {model: builder.build(spec, group=group, base_pose=(i * 0.75, 0., 0.8))
                    for i, (model, spec) in enumerate(specs.items())}
        output = RobotOutput(backends)
        started = time.monotonic()
        frames = 0
        previous_tick = 0
        for frame_id, (stamp, samples) in enumerate(timed_samples(recordings), start=1):
            elapsed = (stamp - origin) / 1e9
            if preview and not wait_for_preview(group.scene, started + elapsed / speed):
                completed = False
                break
            updates = {model: {} for model in TARGETS}
            for sample in samples:
                side = sample.side
                fractions = normalizers[side].normalize(sample)
                recording_counts[side]["samples"] += 1
                if fractions is None:
                    recording_counts[side]["invalid"] += 1
                for model in TARGETS:
                    key = model, side
                    if fractions is None:
                        commands.missing(key, elapsed)
                        continue
                    result, _ = mappers[key].map_normalized(sample, fractions)
                    command = commands.update(result, elapsed)
                    updates[model][f"{side}_hand"] = RobotPartCommand(
                        command.joint_names, command.positions, elapsed, "ffg_session_seconds",
                        True, "tracking", target_sequence=sample.sequence,
                    )

            batch = {model: assembler.prepare(model, frame_id, elapsed, updates[model])
                     for model in TARGETS}
            tick = round(elapsed / group.time_step)
            steps = max(1, min(24, tick - previous_tick))
            output.submit(batch, steps=steps)
            previous_tick = tick
            for frame in batch.values():
                assembler.commit(frame)
            for model, parts in output.read_state().items():
                for side in SIDES:
                    key = model, side
                    part_name = f"{side}_hand"
                    positions = parts[part_name]
                    if not np.isfinite(positions).all():
                        raise RuntimeError(f"Frame {frame_id} {model}/{side}: nonfinite PyBullet readback")
                    part = batch[model].parts[part_name]
                    reference = initial[model].parts[part_name].positions
                    statuses[key][part.status] += 1
                    commanded_excursion[key] = max(commanded_excursion[key],
                                                   float(np.max(np.abs(part.positions - reference))))
                    measured_excursion[key] = max(measured_excursion[key],
                                                  float(np.max(np.abs(positions - reference))))
                    peak_error[key] = max(peak_error[key], float(np.max(np.abs(positions - part.positions))))
                    measured_min[key] = np.minimum(measured_min[key], positions)
                    measured_max[key] = np.maximum(measured_max[key], positions)
            frames += 1

        summaries = {model: {} for model in TARGETS}
        failures = []
        for (model, side), spec in hands.items():
            key = model, side
            mapper = mappers.get(key)
            if completed and mapper is not None:
                if not statuses[key]["tracking"]:
                    failures.append(f"{model}/{side}: no accepted FFG samples")
                elif min(commanded_excursion[key], measured_excursion[key]) < 0.001:
                    failures.append(f"{model}/{side}: commanded or measured motion below 0.001 rad")
            if mapper is None and commanded_excursion[key] > 1e-8:
                failures.append(f"{model}/{side}: unrecorded hand received a non-reference command")
            summaries[model][side] = {
                **statuses[key],
                "independent_joints": len(spec.independent_joint_names),
                "active_bindings": dict(zip(mapper.channels, mapper.joints)) if mapper else {},
                "max_command_excursion_rad": commanded_excursion[key],
                "max_measured_excursion_rad": measured_excursion[key],
                "max_readback_error_rad": peak_error[key],
                "measured_joint_range_rad": dict(zip(
                    spec.joint_names, (measured_max[key] - measured_min[key]).tolist(),
                )) if frames else {},
            }
        if preview and completed:
            print("Playback ended. Press Q or close the PyBullet window.", flush=True)
            wait_for_preview(group.scene)
        return {"completed": completed, "passed": completed and not failures, "failures": failures,
                "frames": frames, "recorded_sides": recording_counts, "robots": summaries}
    finally:
        if output is None:
            group.close()
        else:
            output.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Raw FFG session H5")
    parser.add_argument("--preview", action="store_true", help="Show the PyBullet window")
    parser.add_argument("--speed", type=float, default=1.0, help="Preview playback speed")
    for side in SIDES:
        parser.add_argument(f"--{side}-calibration", type=Path, help=f"Override the embedded {side} calibration")
    parser.add_argument("--report", type=Path, help="Save the acceptance report as JSON")
    args = parser.parse_args(argv)
    calibrations = {side: value for side in SIDES
                    if (value := getattr(args, f"{side}_calibration")) is not None}
    if args.report and args.report.resolve() in {path.resolve() for path in (args.input, *calibrations.values())}:
        parser.error("The report must have a different path from the input and calibration files")
    logging.basicConfig(level=logging.INFO)
    report = replay(args.input, preview=args.preview, speed=args.speed, calibrations=calibrations)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
