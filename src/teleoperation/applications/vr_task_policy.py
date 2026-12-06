"""Bridge Vision Pro hand/arm commands into ``SimulationEnv.step(action)``."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pybullet as p

from teleoperation.applications.hand_processing import UnifiedHandPipeline
from teleoperation.applications.vr_native_mapping import build_mapping, map_angles
from teleoperation.retargeting.hand.geometric import GeometricHandRetargeter
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.simulation.arm_scene_driver import ArmSceneDriver
from teleoperation.simulation.robot_loader import read_joint_ranges
from teleoperation.simulation.wrist_control import WristSceneController


def current_action(env) -> np.ndarray:
    return np.asarray([
        p.getJointState(env.robot_id, index, physicsClientId=env.client)[0]
        for index in env.action_joint_indices
    ], dtype=np.float64)


class VrTaskPolicy:
    """One task trial driven entirely from Vision Pro hand and wrist transforms."""

    def __init__(self, env, source, *, calibration_frames=20,
                 arm_update_hz=10.0, arm_ik_iterations=60,
                 limit_mode="clamp", freeze_until_ready=True):
        self.env = env
        self.source = source
        self.calibration_frames = max(1, int(calibration_frames))
        self.arm_update_hz = float(arm_update_hz)
        self.limit_mode = limit_mode
        self.freeze_until_ready = bool(freeze_until_ready)
        if not np.isfinite(self.arm_update_hz) or self.arm_update_hz <= 0:
            raise ValueError("arm_update_hz must be finite and positive")

        self.pipeline = UnifiedHandPipeline()
        self.hand = GeometricHandRetargeter(
            calibration_frames=self.calibration_frames,
        )
        self.hand.basis("left")
        self.hand.basis("right")
        self.action = current_action(env)
        self.frames = 0
        self.hand_valid_frames = 0
        self.arm_valid_updates = 0
        self.frames_after_ready = 0
        self.previous_timestamp = None
        self.arm_accumulated = 0.0
        self.last_dt = 1.0 / 30.0
        self.ready = False
        self.last_hand_valid = {"left": False, "right": False}
        self.last_arm_reports = {}
        self.last_hand_results = {}
        self.frozen_objects = {}

        ranges, indices = read_joint_ranges(env.robot_id, env.client)
        # Action slots are positions in the native action vector, not PyBullet
        # joint indices. The latter can be > action_dim for legs/head.
        self.action_slots = {
            name: index for index, name in enumerate(env.action_joint_names)
        }
        controlled_indices = set(env.action_joint_indices)
        self.hold_indices = []
        self.hold_targets = []
        for index in range(p.getNumJoints(
            env.robot_id, physicsClientId=env.client,
        )):
            info = p.getJointInfo(
                env.robot_id, index, physicsClientId=env.client,
            )
            if info[2] == p.JOINT_FIXED or index in controlled_indices:
                continue
            self.hold_indices.append(index)
            self.hold_targets.append(float(p.getJointState(
                env.robot_id, index, physicsClientId=env.client,
            )[0]))
        self.hand_maps = {}
        for side in ("left", "right"):
            spec = load_hand_spec(env.robot_type, side)
            mapping = [
                row for row in build_mapping(env.robot_type, side, ranges)
                if row[1] in spec.independent_joint_names
            ]
            self.hand_maps[side] = (mapping, indices, spec)

        arm_indices = [
            env.robot_loader.all_joints[name]
            for side in ("left", "right")
            for name in env.robot_loader.arm_joints[side]
        ]
        targets = [
            p.getJointState(env.robot_id, index, physicsClientId=env.client)[0]
            for index in arm_indices
        ]
        scene = SimpleNamespace(
            p=p,
            cid=env.client,
            robots=[{
                "type": env.robot_type,
                "body": env.robot_id,
                "hold_ids": arm_indices,
                "hold_targets": targets,
            }],
        )
        driver = ArmSceneDriver(
            scene,
            sides=("left", "right"),
            lock_others=True,
            rest_poses="current",
            elbow_recovery_deg=0,
            ik_iterations=max(1, int(arm_ik_iterations)),
            ik_mode="position",
            slew_m=0.025,
            max_joint_step_rad=0.06,
        )
        self.wrist = WristSceneController(
            driver,
            routes={"left": "left", "right": "right"},
            align_arms=True,
            arm_max_displacement_m=0.30,
            arm_displacement_gain=0.55,
            wrist_rotation_gain=1.0,
        )
        if self.freeze_until_ready:
            self._freeze_dynamic_objects()

    def _freeze_dynamic_objects(self) -> None:
        for name, body in self.env.task.objects.items():
            if name == "table":
                continue
            try:
                mass = float(p.getDynamicsInfo(
                    body, -1, physicsClientId=self.env.client,
                )[0])
                if mass <= 0:
                    continue
                p.resetBaseVelocity(
                    body, [0, 0, 0], [0, 0, 0],
                    physicsClientId=self.env.client,
                )
                p.changeDynamics(
                    body, -1, mass=0.0, physicsClientId=self.env.client,
                )
                self.frozen_objects[name] = (body, mass)
            except p.error:
                continue

    def _unfreeze_dynamic_objects(self) -> None:
        for name, (body, mass) in list(self.frozen_objects.items()):
            try:
                p.changeDynamics(
                    body, -1, mass=float(mass),
                    physicsClientId=self.env.client,
                )
                p.resetBaseVelocity(
                    body, [0, 0, 0], [0, 0, 0],
                    physicsClientId=self.env.client,
                )
            except p.error:
                pass
            self.frozen_objects.pop(name, None)

    def _mark_ready_if_possible(self) -> None:
        if self.ready:
            return
        wrists_ready = all(
            tracker.neutral is not None for tracker in self.wrist.trackers.values()
        )
        hands_ready = all(self.last_hand_valid.values())
        if not (wrists_ready and hands_ready):
            return
        self.ready = True
        self._unfreeze_dynamic_objects()
        print(
            "VR calibration complete; task objects released.",
            flush=True,
        )

    def hold_non_action_joints(self) -> None:
        for index, target in zip(self.hold_indices, self.hold_targets):
            p.setJointMotorControl2(
                self.env.robot_id,
                index,
                p.POSITION_CONTROL,
                targetPosition=float(target),
                force=500.0,
                physicsClientId=self.env.client,
            )

    def update(self):
        """Return ``(action, observation, ready)`` for one VR sample."""
        raw = self.source.next_observation()
        if raw is None:
            return None, None, self.ready
        stamp = float(raw.timestamp)
        nominal_dt = 1.0 / 30.0
        dt = nominal_dt if self.previous_timestamp is None else max(
            1e-6, stamp - self.previous_timestamp,
        )
        self.last_dt = dt
        self.previous_timestamp = stamp
        self.frames += 1

        action = self.action.copy()
        self.arm_accumulated += dt
        if (self.arm_valid_updates == 0
                or self.arm_accumulated >= 1.0 / self.arm_update_hz):
            reports = self.wrist.solve_vr(raw, self.arm_accumulated)
            self.arm_accumulated = 0.0
            if reports:
                self.arm_valid_updates += 1
                self.last_arm_reports = reports
            for _side, robot_reports in reports.items():
                for report in robot_reports.values():
                    for name, value in report["joints"].items():
                        slot = self.action_slots.get(name)
                        if slot is not None:
                            action[slot] = float(value)

        window = self.pipeline.process_window(raw)
        results = self.hand.retarget(window) if window is not None else {}
        self.last_hand_results = results
        for side in ("left", "right"):
            result = results.get(("l21", side))
            self.last_hand_valid[side] = bool(result is not None and result.valid)
            if result is None or not result.valid:
                continue
            angles = np.concatenate(([0.0], result.positions))
            mapping, _indices, spec = self.hand_maps[side]
            mapped_targets, _clipped = map_angles(
                angles, mapping, limit_mode=self.limit_mode,
            )
            independent = np.asarray([
                mapped_targets[name] for name in spec.independent_joint_names
            ], dtype=np.float64)
            independent = np.clip(
                independent,
                spec.bounds[:, 0],
                spec.bounds[:, 1],
            )
            expanded = spec.expand(independent)
            for name, value in mapped_targets.items():
                if name in expanded:
                    expanded[name] = float(value)
            for name, value in expanded.items():
                slot = self.action_slots.get(name)
                if slot is not None:
                    action[slot] = float(value)

        self.hand_valid_frames += int(any(self.last_hand_valid.values()))
        self._mark_ready_if_possible()
        if self.ready:
            self.frames_after_ready += 1
        self.hold_non_action_joints()
        self.action = action
        return action, raw, self.ready

    def close(self) -> None:
        if self.freeze_until_ready and self.frozen_objects:
            self._unfreeze_dynamic_objects()

    def summary(self) -> dict:
        valid_hands = {
            side: bool((self.last_hand_results.get(("l21", side)) is not None
                        and self.last_hand_results[("l21", side)].valid))
            for side in ("left", "right")
        }
        return {
            "frames": self.frames,
            "ready": self.ready,
            "frames_after_ready": self.frames_after_ready,
            "hand_valid_frames": self.hand_valid_frames,
            "arm_valid_updates": self.arm_valid_updates,
            "last_hand_valid": valid_hands,
            "calibration_frames": self.calibration_frames,
            "arm_update_hz": self.arm_update_hz,
            "held_non_action_joints": len(self.hold_indices),
        }
