"""Check calibrated FFG replay against a static left L21 and optionally preview it."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "gloves" / "src")]

from ffg_capture.frames import CHANNEL_NAMES
from ffg_capture.replay import iter_samples, load_capture
from teleoperation.retargeting.hand.ffg_mapping import FFGJointMapper
from teleoperation.robots.hand_kinematics import read_hand_tree, reference_positions
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.simulation.hand_commands import L21CollisionGuard


def read_left_capture(path):
    capture = load_capture(path, "ffg_left")
    angles = capture.positions_rad
    expected_shape = (len(capture.host_time_ns), len(CHANNEL_NAMES))
    correct_shape = angles.shape == expected_shape
    finite = bool(np.isfinite(angles).all())
    assert correct_shape, f"{path.name}: expected {expected_shape}, got {angles.shape}"
    assert finite, f"{path.name}: positions contain NaN or Inf"
    if not correct_shape or not finite:
        raise ValueError(f"{path.name}: invalid FFG position shape or nonfinite angles")
    if (capture.device_metadata.get("side") != "left"
            or capture.device_metadata.get("unit") != "rad"
            or tuple(json.loads(capture.stream_metadata.get("channel_names_json", "[]"))) != CHANNEL_NAMES):
        raise ValueError(f"{path.name}: expected left FFG radians in canonical channel order")
    if (not capture.sample_count or np.any(capture.host_time_ns < 0) or np.any(capture.sequence < 0)
            or np.any(capture.host_time_ns[1:] <= capture.host_time_ns[:-1])
            or np.any(capture.sequence[1:] <= capture.sequence[:-1])):
        raise ValueError(f"{path.name}: expected nonempty data with increasing timestamps and sequence")
    return capture


def solve_ik(fk, target, previous, mapper):
    from scipy.optimize import least_squares

    active = mapper.joint_indices

    def residual(active_angles):
        candidate = previous.copy()
        candidate[active] = active_angles
        return 1000.0 * (fk(candidate) - target).ravel()

    lower, upper = mapper.lower[active], mapper.upper[active]
    inset = 0.01 * (upper - lower)
    seed = np.clip(previous[active], lower + inset, upper - inset)
    solution = least_squares(residual, seed, bounds=(lower, upper), method="trf", max_nfev=30)
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"IK solver rejected: {solution.message}")
    candidate = previous.copy()
    candidate[active] = solution.x
    candidate = np.clip(candidate, mapper.lower, mapper.upper)
    error_m = float(np.max(np.linalg.norm(fk(candidate) - target, axis=1)))
    if not np.isfinite(error_m) or error_m > 0.002:
        raise ValueError(f"IK fingertip error {error_m * 1000:.3f} mm exceeds 2 mm")
    return candidate


def wait_in_preview(client, deadline=None):
    while p.isConnected(client):
        keys = p.getKeyboardEvents(physicsClientId=client)
        if keys.get(ord("q"), 0) & p.KEY_WAS_TRIGGERED:
            return False
        if deadline is None:
            time.sleep(0.02)
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(remaining, 0.02))
    return False


def benchmark(path, args, mapper, guard, set_pose, read_pose, fk, *, preview_client=None):
    capture = read_left_capture(path)
    gaps_ms = np.diff(capture.host_time_ns) / 1_000_000
    logging.info("%s: %d frames, max gap %.3f ms, gaps >100 ms: %d",
                 capture.path.name, capture.sample_count, np.max(gaps_ms, initial=0.0),
                 np.count_nonzero(gaps_ms > 100))
    trimmed = capture.session_metadata.get("load_trimmed_trailing_rows", 0)
    if trimmed:
        logging.warning("H5 reader trimmed %d incomplete trailing rows", trimmed)

    previous = mapper.reference.copy()
    set_pose(previous)
    counts = dict(evaluated=0, invalid=0, ik_ok=0, ik_hold=0, collision_hold=0)
    clipped = np.zeros(len(mapper.channels), dtype=np.int64)
    errors = []
    injected_hold = False
    first_sample_ns = int(capture.host_time_ns[0])
    started = time.monotonic()
    for index, sample in enumerate(iter_samples(capture)):
        is_last = index == capture.sample_count - 1
        if index % args.stride and not is_last:
            continue
        if preview_client is not None:
            elapsed = (sample.host_time_ns - first_sample_ns) / 1_000_000_000
            if not wait_in_preview(preview_client, started + elapsed / args.speed):
                return False
        result, fraction = mapper.map(sample)
        if not result.valid:
            counts["invalid"] += 1
            logging.warning("frame %d: %s; holding previous pose", index, result.error)
            continue

        counts["evaluated"] += 1
        mapped = result.positions
        progress = np.clip(fraction, 0.0, 1.0)
        clipped += fraction != progress
        candidate, state = mapped, "mapped"
        inject = args.inject_ik_failure and counts["evaluated"] == 2
        if args.ik:
            target = fk(mapped)
            if inject:
                target += np.array([0.5, 0.0, 0.0])
            try:
                candidate = solve_ik(fk, target, previous, mapper)
                state = "ik"
                counts["ik_ok"] += 1
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                logging.warning("frame %d: %s; holding previous pose", index, error)
                candidate, state = previous, "ik_hold"
                counts["ik_hold"] += 1

        candidate = np.clip(candidate, mapper.lower, mapper.upper)
        set_pose(candidate)
        violation = guard.violations()
        if violation is not None:
            logging.warning("frame %d: inter-finger clearance rejected %s; holding previous pose",
                            index, violation)
            candidate, state = previous, "collision_hold"
            counts["collision_hold"] += 1
            set_pose(candidate)

        measured = read_pose()
        if not np.allclose(measured, candidate, atol=1e-8, rtol=0):
            raise RuntimeError(f"Frame {index}: PyBullet readback differs from the submitted pose")
        if inject:
            injected_hold = state == "ik_hold" and np.array_equal(measured, previous)
        error = measured[mapper.joint_indices] - mapped[mapper.joint_indices]
        errors.append(error)
        if (counts["evaluated"] - 1) % args.log_every == 0 or is_last or state.endswith("_hold"):
            logging.info("frame=%d sequence=%d state=%s L21_q_rad=%s", index, sample.sequence,
                         state, dict(zip(result.joint_names, np.round(measured, 6).tolist())))
            for k, (channel, joint) in enumerate(zip(mapper.channels, mapper.joints)):
                joint_index = mapper.joint_indices[k]
                logging.info("  %s -> %s raw=%.5f rad fraction=%.4f clipped=%.4f"
                             " target=%.5f rad sim=%.5f rad error=%+.5f rad",
                             channel, joint, sample.positions_rad[mapper.channel_indices[k]],
                             fraction[k], progress[k], mapped[joint_index], measured[joint_index],
                             error[k])
        previous = measured

    if not errors:
        raise RuntimeError(f"{path.name}: no valid frame was evaluated")
    residuals = np.stack(errors)
    logging.info("%s: %s clipped_inputs=%d/%d", path.name, counts, clipped.sum(),
                 residuals.size)
    for i, (channel, joint) in enumerate(zip(mapper.channels, mapper.joints)):
        logging.info("%s -> %s clipped=%d/%d RMSE=%.6f rad max_abs=%.6f rad",
                     channel, joint, clipped[i], len(errors),
                     np.sqrt(np.mean(residuals[:, i] ** 2)), np.max(np.abs(residuals[:, i])))
    if args.inject_ik_failure and (not injected_hold or counts["ik_ok"] == 0):
        raise RuntimeError("Expected a successful IK solve and an exact hold on injected failure")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--ffg-calibration", type=Path)
    parser.add_argument("--ffg-map", type=Path)
    parser.add_argument("--dual", action="store_true", help="Show both L21 hands and drive recorded sides")
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-calibration", type=Path)
        parser.add_argument(f"--{side}-map", type=Path)
    parser.add_argument("--urdf", type=Path, help="TRON2A URDF for the combined dual preview")
    parser.add_argument("--arm-calibration", type=Path, help="TRON2A safe poses and hand mounts")
    parser.add_argument("--preview", action="store_true", help="Play the recording in a PyBullet window")
    parser.add_argument("--speed", type=float, default=1.0, help="Preview speed multiplier")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth frame and the last frame")
    parser.add_argument("--log-every", type=int, default=100, help="Log details every N evaluated frames")
    parser.add_argument("--ik", action="store_true", help="Diagnostic L21 FK/IK round trip")
    parser.add_argument("--inject-ik-failure", action="store_true", help="Test the IK hold on an unreachable target")
    args = parser.parse_args()
    if min(args.stride, args.log_every) < 1 or (args.inject_ik_failure and not args.ik):
        parser.error("Stride and log interval must be positive. Injection requires --ik.")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.dual:
        if (args.ik or args.stride != 1 or args.ffg_map or args.ffg_calibration
                or len(args.files) != 1 or (args.urdf is None) != (args.arm_calibration is None)):
            parser.error("Dual replay needs one H5 and side-specific overrides. URDF and arm calibration are paired. IK and stride are single-hand diagnostics.")
        from teleoperation.applications.ffg_replay import replay
        from teleoperation.retargeting.arm.calibration import ArmCalibration

        calibrations = {side: path for side, path in (
            ("left", args.left_calibration), ("right", args.right_calibration),
        ) if path is not None}
        replay(
            args.files[0], preview=args.preview, speed=args.speed, calibrations=calibrations,
            maps={"left": args.left_map, "right": args.right_map}, urdf=args.urdf,
            arm_calibration=ArmCalibration.load(args.arm_calibration) if args.arm_calibration else None,
            wait=wait_in_preview,
        )
        return
    if (not args.ffg_calibration or not args.ffg_map or args.left_calibration or args.right_calibration
            or args.left_map or args.right_map or args.urdf or args.arm_calibration):
        parser.error("Single-hand diagnostics require --ffg-calibration and --ffg-map")
    spec = load_hand_spec("l21", "left")
    mapper = FFGJointMapper(spec, args.ffg_calibration, args.ffg_map)
    tree = read_hand_tree(spec.urdf_path, spec.root_link) if args.ik else None

    def fk(positions):
        return reference_positions(tree, spec.root_link, spec.expand(positions), spec.tip_frames)

    client = p.connect(p.GUI if args.preview else p.DIRECT)
    if client < 0:
        raise RuntimeError("Cannot open PyBullet " + ("GUI" if args.preview else "DIRECT"))
    try:
        body = p.loadURDF(str(spec.urdf_path), useFixedBase=True, physicsClientId=client)
        joint_index = {
            p.getJointInfo(body, index, physicsClientId=client)[1].decode(): index
            for index in range(p.getNumJoints(body, physicsClientId=client))
        }
        joint_ids = [joint_index[name] for name in spec.independent_joint_names]

        def set_pose(positions):
            for joint_id, angle in zip(joint_ids, positions):
                p.resetJointState(body, joint_id, float(angle), targetVelocity=0, physicsClientId=client)

        def read_pose():
            return np.asarray([state[0] for state in p.getJointStates(body, joint_ids, physicsClientId=client)])

        set_pose(mapper.reference)
        scene = SimpleNamespace(p=p, cid=client, bodies={"left": body}, joint_index={"left": joint_index})
        guard = L21CollisionGuard(scene, "left")
        if guard.violations() is not None:
            raise RuntimeError("L21 reference pose violates the inter-finger clearance")
        if args.preview:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.resetDebugVisualizerCamera(
                cameraDistance=0.48,
                cameraYaw=40,
                cameraPitch=-20,
                cameraTargetPosition=[0.0, 0.0, 0.10],
                physicsClientId=client,
            )
            logging.info("Preview at %.2fx. Rotate or zoom with the mouse. Press Q to close.", args.speed)
        for path in args.files:
            completed = benchmark(
                path, args, mapper, guard, set_pose, read_pose, fk,
                preview_client=client if args.preview else None,
            )
            if not completed:
                return
        if args.preview:
            logging.info("Playback finished. The last pose stays visible until Q or window close.")
            wait_in_preview(client)
    except p.error:
        if not args.preview or p.isConnected(client):
            raise
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == "__main__":
    main()
