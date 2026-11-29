"""Replay a single FFG recording in a scene containing both L21 hands."""

from collections import Counter
from dataclasses import replace
from heapq import merge
from itertools import groupby
import logging
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from ffg_capture.replay import iter_samples, load_ffg_session
from teleoperation.applications.robot_commands import RobotCommandAssembler
from teleoperation.retargeting.hand.ffg_mapping import FFGJointMapper
from teleoperation.robots.control_spec import load_robot_control_spec
from teleoperation.simulation.hand_commands import L21CollisionGuard, L21PairCollisionGuard
from teleoperation.simulation.robot_backends import SimulationGroup
from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder


SIDES = ("left", "right")
ROBOT_ID = "tron2a_l21"
LOGGER = logging.getLogger(__name__)
MAP_DIR = Path(__file__).resolve().parents[3] / "gloves" / "configs"


def make_mapper(spec, calibration, profile=None):
    if calibration is None:
        raise ValueError(f"No calibration for {spec.side} FFG")
    return FFGJointMapper(
        spec, calibration, profile or MAP_DIR / f"ffg_l21_{spec.side}_mapping.example.json",
    )


def initial_frame(spec, calibration):
    frame = spec.reference_frame(0, 0)
    if calibration is None:
        return frame
    parts = dict(frame.parts)
    for side in SIDES:
        key = f"{side}_arm"
        if key in parts:
            parts[key] = replace(parts[key], positions=calibration.safe_q[side])
    return replace(frame, parts=parts)


def timed_samples(recordings):
    streams = [iter_samples(data) for data, _ in recordings.values()]
    return groupby(merge(*streams, key=lambda sample: sample.host_time_ns),
                   key=lambda sample: sample.host_time_ns)


class L21ScenePoses:
    """Place named targets for preview and sample collision geometry."""

    def __init__(self, backend, calibration=None):
        self.backend = backend
        self.scene = backend.scene
        self.calibration = calibration
        self.bodies = {side: backend.part_bodies[f"{side}_hand"] for side in SIDES}
        guard_scene = SimpleNamespace(
            p=self.scene.p, cid=self.scene.cid, bodies=self.bodies,
            joint_index={side: backend.names[body] for side, body in self.bodies.items()},
        )
        # The shipped right URDF has a 1.375 mm overlap of two static
        # metacarpal meshes at reference. Reject any increase in penetration.
        right_overlap = {frozenset(("middle_metacarpals", "thumb_metacarpals")): -0.0014}
        self.guards = {
            side: L21CollisionGuard(guard_scene, side, reference_overlap=right_overlap if side == "right" else None)
            for side in SIDES
        }
        self.pair = L21PairCollisionGuard(self.scene, *self.bodies.values())
        if self.pair.violation() is not None:
            raise ValueError("Initial L21 pair violates the clearance margin")

    def place_positions(self, positions):
        p, cid = self.scene.p, self.scene.cid
        for key, values in positions.items():
            body = self.backend.part_bodies[key]
            for name, angle in zip(self.backend.spec.parts[key].joint_names, values):
                p.resetJointState(body, self.backend.names[body][name], float(angle), physicsClientId=cid)
        if self.calibration is not None:
            for side, body in self.bodies.items():
                ee = p.getLinkState(self.backend.robot["body"], self.backend.robot["ee_indices"][side],
                                    computeForwardKinematics=True, physicsClientId=cid)
                mount = self.calibration.hand_mount_pose[side]
                root = p.multiplyTransforms(ee[4], ee[5], mount[:3], mount[3:])
                inertia = p.getDynamicsInfo(body, -1, physicsClientId=cid)
                com = p.multiplyTransforms(*root, inertia[3], inertia[4])
                p.resetBasePositionAndOrientation(body, *com, physicsClientId=cid)

    def check(self, previous, updates, *, sweep=False):
        if not updates:
            return {}, {}
        before = {key: part.positions for key, part in previous.parts.items()}
        allowed = dict(updates)
        rejected = {}
        for key, part in updates.items():
            if not key.endswith("_hand"):
                continue
            side = key.split("_")[0]
            self.place_positions({key: part.positions})
            contact = self.guards[side].violations()
            if contact is not None:
                rejected[key] = contact
                del allowed[key]
        after = {**before, **{key: part.positions for key, part in allowed.items()}}
        distance = max(float(np.max(np.abs(after[key] - before[key]))) for key in before)
        count = max(1, int(np.ceil(distance / 0.02))) if sweep else 1
        for index in range(1, count + 1):
            self.place_positions({
                key: before[key] + (index / count) * (after[key] - before[key]) for key in before
            })
            contact = self.pair.violation()
            unsafe_hand = (sweep and any(guard.violations() is not None for guard in self.guards.values()))
            if contact is not None or unsafe_hand:
                rejected.update({key: contact or "swept inter-finger clearance" for key in allowed})
                return {}, rejected
        return allowed, rejected


def replay(path, *, preview=False, speed=1.0, calibrations=None, maps=None,
           urdf=None, arm_calibration=None, wait=None):
    """Return per-side statistics from the actual PyBullet joint readback."""
    recordings = load_ffg_session(path)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Replay speed must be positive and finite")
    if (urdf is None) != (arm_calibration is None):
        raise ValueError("Combined preview requires both a TRON2A URDF and arm calibration")
    options = {"parts": "hands", "side": "both"} if urdf is None else {"urdf_path": urdf}
    spec = load_robot_control_spec(ROBOT_ID, resource_overrides=options)
    mappers = {
        side: make_mapper(spec.hand_specs[side], (calibrations or {}).get(side, embedded), (maps or {}).get(side))
        for side, (_, embedded) in recordings.items()
    }
    group = SimulationGroup(gui=preview)
    try:
        backend = RobotPartSceneBuilder().build(spec, group=group, calibration=arm_calibration, solve_arms=False)
        poses = L21ScenePoses(backend, arm_calibration)
        initial = initial_frame(spec, arm_calibration)
        assembler = RobotCommandAssembler({ROBOT_ID: spec}, {ROBOT_ID: initial})
        counters = {side: Counter() for side in SIDES}
        clip_totals = {side: np.zeros(len(mapper.channels), dtype=np.int64) for side, mapper in mappers.items()}
        minimum = {key: part.positions.copy() for key, part in initial.parts.items()}
        maximum = {key: part.positions.copy() for key, part in initial.parts.items()}
        readback_errors = dict.fromkeys(initial.parts, 0.0)
        origin = min(int(data.host_time_ns[0]) for data, _ in recordings.values())
        started = time.monotonic()
        frame_count = 0
        for frame_id, (stamp, samples) in enumerate(timed_samples(recordings), start=1):
            elapsed = (stamp - origin) / 1e9
            if preview and wait is not None and not wait(group.scene.cid, started + elapsed / speed):
                break
            updates = {}
            for sample in samples:
                side = sample.side
                mapper = mappers[side]
                counters[side]["samples"] += 1
                result, fraction = mapper.map(sample)
                if not result.valid:
                    counters[side]["invalid"] += 1
                    continue
                clip_totals[side] += fraction != np.clip(fraction, 0, 1)
                key = f"{side}_hand"
                named = mapper.spec.expand(result.positions)
                part = initial.parts[key]
                updates[key] = replace(
                    part, positions=[named[name] for name in part.joint_names],
                    source_timestamp=elapsed, source_timebase="ffg_session_seconds",
                    observed=True, status="tracking", target_sequence=sample.sequence,
                )
            previous = assembler.previous[ROBOT_ID]
            updates, rejected = poses.check(previous, updates)
            for key, reason in rejected.items():
                counters[key.split("_")[0]]["collision_holds"] += 1
                LOGGER.warning("Frame %d %s holds: %s", frame_id, key, reason)
            frame = assembler.prepare(ROBOT_ID, frame_id, elapsed, updates)
            poses.place_positions({key: part.positions for key, part in frame.parts.items()})
            measured = backend.read_state()
            for key, positions in measured.items():
                part = frame.parts[key]
                minimum[key] = np.minimum(minimum[key], positions)
                maximum[key] = np.maximum(maximum[key], positions)
                error = float(np.max(np.abs(positions - part.positions)))
                readback_errors[key] = max(readback_errors[key], error)
                if not np.isfinite(positions).all() or error > 1e-8:
                    raise RuntimeError(f"Frame {frame_id} {key}: target/readback error {error:g} rad")
                if key.endswith("_hand"):
                    counters[key.split("_")[0]][part.status] += 1
            assembler.commit(frame)
            frame_count += 1
        summaries = {}
        for key, part in initial.parts.items():
            side, kind = key.split("_")
            excursion = np.maximum(maximum[key] - part.positions, part.positions - minimum[key])
            summaries[key] = {
                "max_excursion_rad": float(excursion.max()),
                "max_readback_error_rad": readback_errors[key],
                "joint_range_rad": dict(zip(part.joint_names, (maximum[key] - minimum[key]).tolist())),
            }
            if kind == "hand":
                summaries[key].update(counters[side])
                if side in mappers:
                    valid = counters[side]["samples"] - counters[side]["invalid"]
                    summaries[key]["clipped_samples_by_channel"] = dict(zip(mappers[side].channels, clip_totals[side].tolist()))
                    summaries[key]["clip_denominator_per_channel"] = valid
                    if frame_count and not counters[side]["tracking"]:
                        raise RuntimeError(f"No valid {side} FFG pose was accepted")
                elif summaries[key]["max_excursion_rad"] > 1e-8:
                    raise RuntimeError(f"The unrecorded {side} hand changed pose")
            LOGGER.info("%s %s", key, summaries[key])
        if preview and wait is not None and group.alive() and frame_count:
            LOGGER.info("Playback ended. Press Q or close the window.")
            wait(group.scene.cid)
        return {"frames": frame_count, "parts": summaries}
    finally:
        group.close()
