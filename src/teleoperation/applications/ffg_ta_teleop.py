"""Run the FFG and Linker TA master sources against a PyBullet simulation."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import logging
from pathlib import Path
import time

import numpy as np

from ffg_capture.calibration import load_calibration
from ffg_capture.recorder import CaptureRecorder
from teleoperation.applications.ffg_replay import (
    L21ScenePoses, ROBOT_ID, SIDES, initial_frame, make_mapper,
)
from teleoperation.applications.robot_commands import RobotCommandAssembler
from teleoperation.inputs.ffg import LiveFFG
from teleoperation.inputs.linker_ta import LinkerTASource, TA_DIAGNOSTIC_NAME
from teleoperation.retargeting.arm.calibration import ArmCalibration
from teleoperation.retargeting.arm.linker_ta_mapping import LinkerTAArmMapper
from teleoperation.robots.control_spec import load_robot_control_spec
from teleoperation.simulation.robot_backends import SimulationGroup
from teleoperation.simulation.robot_output import RobotOutput
from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder


LOGGER = logging.getLogger(__name__)


def update_part(previous, target, *, now_ns, origin_ns, ttl_ns, stamp_ns, sequence, dt, speeds):
    """Rate-limit from the last submitted target, including after a rejected frame."""
    if not 0 <= now_ns - stamp_ns <= ttl_ns:
        return None
    elapsed = (stamp_ns - origin_ns) / 1e9
    delta = target - previous.positions
    maximum = speeds * dt
    return replace(
        previous, positions=previous.positions + np.clip(delta, -maximum, maximum),
        source_timestamp=elapsed, source_timebase="live_host_monotonic_seconds",
        observed=True, status="tracking", target_sequence=sequence,
        target_expires_time=elapsed + ttl_ns / 1e9, source_is_new=previous.target_sequence != sequence,
    )


def joint_speeds(backend):
    speeds = {}
    p, cid = backend.scene.p, backend.scene.cid
    for key, part in backend.spec.parts.items():
        body = backend.part_bodies[key]
        limits = [p.getJointInfo(body, backend.names[body][name], physicsClientId=cid)[11]
                  for name in part.joint_names]
        values = np.minimum(np.asarray(limits, dtype=float), 1.5 if key.endswith("_hand") else 1.0)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{key}: expected positive finite URDF joint velocities")
        speeds[key] = values
    return speeds


def check_hand_transitions(poses, previous, updates):
    accepted, rejected = poses.check(previous, updates, sweep=True)
    proposed = dict(accepted)
    for key in rejected:
        if not key.endswith("_hand"):
            continue
        update = updates[key]
        old_positions = previous.parts[key].positions
        yaw = update.joint_names.index("thumb_cmc_yaw")
        if update.positions[yaw] < old_positions[yaw]:
            # Retract the thumb before continuing a blocked closing motion.
            positions = old_positions.copy()
            positions[yaw] = update.positions[yaw]
        elif update.positions[yaw] > old_positions[yaw]:
            # Give the fingers room to open before moving the thumb across.
            positions = update.positions.copy()
            positions[yaw] = old_positions[yaw]
        else:
            continue
        if not np.array_equal(positions, old_positions):
            proposed[key] = replace(update, positions=positions)
    if len(proposed) > len(accepted):
        staged, _ = poses.check(previous, proposed, sweep=True)
        if len(staged) > len(accepted) and accepted.keys() <= staged.keys():
            accepted = staged
    for key, update in updates.items():
        if key in accepted or key not in rejected or not key.endswith("_hand"):
            continue
        old_positions = previous.parts[key].positions
        thumb = np.array([name.startswith("thumb_") for name in update.joint_names])
        # A grasp changes several thumb joints together. Try each group on its own.
        for group in (~thumb, thumb):
            positions = np.where(group, update.positions, old_positions)
            if np.array_equal(positions, old_positions):
                continue
            candidate = {**accepted, key: replace(update, positions=positions)}
            staged, _ = poses.check(previous, candidate, sweep=True)
            if staged.keys() == candidate.keys():
                accepted = staged
                break
    return accepted, {key: reason for key, reason in rejected.items() if key not in accepted}


def drive(backend, poses, output, assembler, ffg, mappers, ta, arm_mapper, *,
          hz, ttl_ns, recorder=None, seconds=None):
    step = 1 / hz
    physics_steps = max(1, round(step / backend.physics_group.time_step))
    origin_ns = time.monotonic_ns()
    started = origin_ns / 1e9
    speeds = joint_speeds(backend)
    counts = Counter()
    next_tick = started
    frame_id = 0
    next_report = started + 2
    while backend.scene.alive():
        remaining = next_tick - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        if not backend.scene.alive():
            break
        hands = ffg.latest()
        now_ns = time.monotonic_ns()
        now = now_ns / 1e9
        elapsed = (now_ns - origin_ns) / 1e9
        if seconds is not None and elapsed >= seconds:
            break
        if recorder is not None:
            for sample in ffg.drain_recording():
                recorder.append(sample)
        previous = assembler.previous[ROBOT_ID]
        updates = {}
        metadata = {}
        targets = {}
        for side, sample in hands.items():
            if not 0 <= now_ns - sample.host_time_ns <= ttl_ns:
                continue
            mapper = mappers[side]
            result, _ = mapper.map(sample)
            if result.valid:
                key = f"{side}_hand"
                named = mapper.spec.expand(result.positions)
                targets[key] = np.asarray([named[name] for name in previous.parts[key].joint_names])
                metadata[key] = sample.host_time_ns, sample.sequence, ttl_ns
        arm_sample = ta.latest(now_ns) if ta is not None else None
        if arm_sample is not None:
            for side in SIDES:
                key = f"{side}_arm"
                targets[key] = arm_mapper.map(arm_sample, side)
                metadata[key] = arm_sample.host_time_ns, arm_sample.sequence, ta.max_age_ns
        for key, target in targets.items():
            stamp, sequence, age_limit = metadata[key]
            update = update_part(previous.parts[key], target, now_ns=now_ns, origin_ns=origin_ns,
                                 ttl_ns=age_limit, stamp_ns=stamp, sequence=sequence, dt=step, speeds=speeds[key])
            if update is not None:
                updates[key] = update
                counts[f"{key}_max_age_ms"] = max(counts[f"{key}_max_age_ms"], (now_ns - stamp) / 1e6)
        if all(f"{side}_hand" in updates for side in SIDES):
            skew_ms = abs(metadata["left_hand"][0] - metadata["right_hand"][0]) / 1e6
            counts["hands_max_skew_ms"] = max(counts["hands_max_skew_ms"], skew_ms)
        updates, rejected = check_hand_transitions(poses, previous, updates)
        for key in rejected:
            counts[f"{key}_collision_holds"] += 1
        frame_id += 1
        frame = assembler.prepare(ROBOT_ID, frame_id, elapsed, updates)
        output.submit({ROBOT_ID: frame}, steps=physics_steps)
        assembler.commit(frame)
        for key, q in backend.read_state().items():
            part = frame.parts[key]
            if not np.isfinite(q).all():
                raise RuntimeError(f"Nonfinite {key} PyBullet readback")
            tag = f"{key}_max_{part.status}_error_rad"
            counts[tag] = max(counts[tag], float(np.max(np.abs(q - part.positions))))
            counts[f"{key}_{part.status}"] += 1
        if now >= next_report:
            LOGGER.info("Frame %d %s", frame_id, dict(counts))
            next_report = now + 2
        next_tick += step
        finished = time.monotonic()
        if next_tick < finished:
            next_tick += (int((finished - next_tick) / step) + 1) * step
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in SIDES:
        parser.add_argument(f"--{side}-port")
        parser.add_argument(f"--{side}-calibration", type=Path)
        parser.add_argument(f"--{side}-map", type=Path)
    parser.add_argument("--ta-topic", help="Dedicated Linker TA v2 /joint_states topic")
    parser.add_argument("--ta-diagnostics", default="/diagnostics")
    parser.add_argument("--ta-diagnostic-name", default=TA_DIAGNOSTIC_NAME)
    parser.add_argument("--ta-map", type=Path)
    parser.add_argument("--arm-calibration", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--hz", type=int, default=30)
    parser.add_argument("--ffg-age-ms", type=float, default=100)
    parser.add_argument("--ta-age-ms", type=float, default=100)
    args = parser.parse_args(argv)
    ports = {side: getattr(args, f"{side}_port") for side in SIDES if getattr(args, f"{side}_port")}
    for side in SIDES:
        calibration = getattr(args, f"{side}_calibration")
        mapping = getattr(args, f"{side}_map")
        if bool(calibration) != (side in ports) or (mapping and side not in ports):
            parser.error(f"{side} FFG port and calibration must be provided together")
    if not ports and not args.ta_topic:
        parser.error("Provide an FFG port or a Linker TA topic")
    if ((bool(args.ta_topic) != bool(args.ta_map)) or bool(args.urdf) != bool(args.arm_calibration)
            or (args.ta_topic and not args.urdf) or (args.record and not ports)):
        parser.error("TA needs a topic, axis map, TRON2A URDF and arm calibration. FFG recording needs a port.")
    durations = [args.ffg_age_ms, args.ta_age_ms] + ([] if args.seconds is None else [args.seconds])
    if not 1 <= args.hz <= 120 or not np.isfinite(durations).all() or min(durations) <= 0:
        parser.error("Use 1–120 Hz and positive finite ages and duration")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arm_calibration = ArmCalibration.load(args.arm_calibration) if args.arm_calibration else None
    options = {"urdf_path": args.urdf} if args.urdf else {"parts": "hands", "side": "both"}
    spec = load_robot_control_spec(ROBOT_ID, resource_overrides=options)
    calibrations = {side: load_calibration(getattr(args, f"{side}_calibration")) for side in ports}
    mappers = {side: make_mapper(spec.hand_specs[side], value, getattr(args, f"{side}_map"))
               for side, value in calibrations.items()}
    arm_mapper = LinkerTAArmMapper(spec, args.ta_map) if args.ta_topic else None

    with ExitStack() as stack:
        builder = RobotPartSceneBuilder()
        world = SimulationGroup(gui=not args.headless)
        stack.callback(world.close)
        backend = builder.build(
            spec, group=world, calibration=arm_calibration, geometry="simplified", solve_arms=False,
        )
        output = RobotOutput({ROBOT_ID: backend})
        stack.callback(output.close)
        # Leave the running physics world untouched while testing candidate poses.
        shadow = SimulationGroup()
        stack.callback(shadow.close)
        shadow_backend = builder.build(
            spec, group=shadow, calibration=arm_calibration, geometry="simplified", solve_arms=False,
        )
        poses = L21ScenePoses(shadow_backend, arm_calibration)
        initial = initial_frame(spec, arm_calibration)
        assembler = RobotCommandAssembler({ROBOT_ID: spec}, {ROBOT_ID: initial})
        ffg = LiveFFG(ports, LOGGER, record=bool(args.record))
        recorder = None
        if args.record:
            entries = {f"ffg_{side}": ({"side": side, "unit": "rad", "port": port, "model": "linker_ffg",
                                       "timestamp_source": "host_packet_received"}, calibrations[side])
                       for side, port in ports.items()}
            stream_id = next(iter(entries))
            info, calibration = entries.pop(stream_id)
            recorder = stack.enter_context(CaptureRecorder(
                args.record, stream_id=stream_id, device_info=info, calibration=calibration,
                additional_streams=entries,
            ))
        stack.callback(ffg.close)
        ffg.start()
        ta = None
        if args.ta_topic:
            ta = LinkerTASource(args.ta_topic, args.ta_diagnostics, args.ta_age_ms / 1000,
                                LOGGER, args.ta_diagnostic_name)
            ta.start()
            stack.callback(ta.close)
        try:
            counts = drive(backend, poses, output, assembler, ffg, mappers, ta, arm_mapper,
                           hz=args.hz, ttl_ns=int(args.ffg_age_ms * 1e6), recorder=recorder, seconds=args.seconds)
            LOGGER.info("Final controls %s", dict(counts))
        except KeyboardInterrupt:
            LOGGER.info("Stopped by operator")
        finally:
            if recorder is not None:
                ffg.close()
                for sample in ffg.drain_recording():
                    recorder.append(sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
