"""Common camera/VR wrist observations -> existing arm driver, no finger changes."""
import numpy as np
from collections import deque
from scipy.spatial.transform import Rotation
from teleoperation.retargeting.arm.wrist_orientation import WristTracker


def horizontal_calibration_target(upper, wrist, side):
    """Return a level, forward wrist target with the current arm's reach.

    Vision Pro supplies a wrist pose but no shoulder or elbow joint angles.
    Starting from the robot's hanging pose makes an operator's level arms look
    like an unreachable relative target. Preserve the current shoulder-to-wrist
    distance, then place that reach forward and at shoulder height. Subsequent
    Vision Pro wrist displacement is applied relative to this matched pose.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Invalid arm side: {side}")
    upper = np.asarray(upper, dtype=np.float64)
    wrist = np.asarray(wrist, dtype=np.float64)
    if upper.shape != (3,) or wrist.shape != (3,):
        raise ValueError("upper and wrist must be 3D points")
    if not np.isfinite(upper).all() or not np.isfinite(wrist).all():
        raise ValueError("upper and wrist must be finite")
    reach = float(np.linalg.norm(wrist - upper))
    if not np.isfinite(reach) or reach < 0.05:
        raise ValueError("shoulder-to-wrist reach is too small")
    lateral = 0.06 if side == "left" else -0.06
    direction = np.asarray([0.99, lateral, 0.0], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    # Keep the elbow slightly bent. A fully extended calibration pose is
    # singular and makes ordinary operator movement look exaggerated.
    return upper + direction * (0.85 * reach)


class WristSceneController:
    def __init__(self, driver, camera_to_base=None, routes=None, *,
                 align_arms=False, arm_max_displacement_m=0.2,
                 arm_displacement_gain=1.0, wrist_rotation_gain=1.0):
        self.driver = driver
        self.routes = routes or {side: side for side in driver.sides}
        if camera_to_base is None:
            from teleoperation.simulation.arm_realtime import AxisMap
            camera_to_base = AxisMap().matrix()
        self.align_arms = bool(align_arms)
        self.arm_max_displacement_m = float(arm_max_displacement_m)
        self.arm_displacement_gain = float(arm_displacement_gain)
        self.wrist_rotation_gain = float(wrist_rotation_gain)
        if (not np.isfinite(self.arm_max_displacement_m)
                or self.arm_max_displacement_m <= 0.0):
            raise ValueError("arm_max_displacement_m must be finite and positive")
        if (not np.isfinite(self.arm_displacement_gain)
                or self.arm_displacement_gain <= 0.0):
            raise ValueError("arm_displacement_gain must be finite and positive")
        if (not np.isfinite(self.wrist_rotation_gain)
                or self.wrist_rotation_gain < 0.0):
            raise ValueError("wrist_rotation_gain must be finite and nonnegative")
        self.trackers = {
            side: WristTracker(
                camera_to_base,
                max_displacement_m=self.arm_max_displacement_m,
                displacement_gain=self.arm_displacement_gain,
            )
            for side in self.routes
        }
        self.anchors = {}
        self.generations = {}
        self.aligned_sides = set()
        self.orientation_joint_neutral = {}
        self.forearm_wrist_neutral = {}
        self.forearm_wrist_delta = {
            side: Rotation.identity() for side in self.routes
        }
        self.forearm_twist_axis = {}
        self.axis_lines = {}
        self.history = deque(maxlen=1800)
        self.recorded_frames = 0
        self.states = {}
        self.orientations = {side: {name: None for name in driver.ik} for side in self.routes}

    def reset(self):
        """Explicit camera session reset; VR callers retain their own lifecycle."""
        self.trackers = {
            side: WristTracker(
                tracker.camera_to_base,
                tracker.calibration_frames,
                max_displacement_m=self.arm_max_displacement_m,
                displacement_gain=self.arm_displacement_gain,
            )
            for side, tracker in self.trackers.items()
        }
        self.anchors.clear()
        self.generations.clear()
        self.aligned_sides.clear()
        self.orientation_joint_neutral.clear()
        self.forearm_wrist_neutral.clear()
        self.forearm_wrist_delta = {
            side: Rotation.identity() for side in self.routes
        }
        self.forearm_twist_axis.clear()
        self.states.clear()
        self.orientations = {side: {name: None for name in self.driver.ik} for side in self.routes}

    def _alignment_target(self, adapter, side):
        points = adapter.arm_points(side)
        upper = adapter.to_base(points["upper"])
        wrist = adapter.to_base(points["wrist"])
        return horizontal_calibration_target(upper, wrist, side)

    def update(self, wrists, dt):
        for side, source in self.routes.items():
            tracker = self.trackers[side]
            tracker.update((wrists or {}).get(source), dt)
            if self.states.get(side) != tracker.status:
                print(f"wrist {side}: {tracker.status} {tracker.reason}", flush=True)
                self.states[side] = tracker.status
            if tracker.neutral is None:
                self.orientations[side] = {name: None for name in self.driver.ik}
                continue
            for name, adapter in self.driver.ik.items():
                key = (name, side)
                if self.generations.get(key) != tracker.generation:
                    p, q = adapter.measure(side)
                    anchor = (self._alignment_target(adapter, side)
                              if self.align_arms else np.asarray(adapter.to_base(p)))
                    self.anchors[key] = (anchor, Rotation.from_quat(q))
                    self.orientation_joint_neutral.pop(key, None)
                    self.generations[key] = tracker.generation
                    if self.align_arms and side not in self.aligned_sides:
                        target = tuple(round(float(value), 4) for value in anchor)
                        print(
                            f"arm {side}: horizontal calibration target {target}",
                            flush=True,
                        )
                        self.aligned_sides.add(side)
                if adapter.ik_mode != "pose":
                    # G1's profile is position-only. Supplying a wrist
                    # orientation forces an unnecessary pose IK pass and can
                    # reject otherwise reachable arm positions.
                    self.orientations[side][name] = None
                    continue
                _, initial = self.anchors[key]
                # The driver positions are base-local; IK orientations are world-space.
                _, base_q = adapter.p.getBasePositionAndOrientation(adapter.body, physicsClientId=adapter.cid)
                base = Rotation.from_quat(base_q)
                target = base * tracker.delta * base.inv() * initial
                self.orientations[side][name] = tuple(target.as_quat())
                self._draw_axes(adapter, side, target)
        return self.orientations

    def _apply_wrist_rotation(self, side, tracker):
        if self.wrist_rotation_gain <= 0.0 or tracker.neutral is None:
            return
        for robot_type, adapter in self.driver.ik.items():
            key = (robot_type, side)
            joints = self.orientation_joint_neutral.get(key)
            if joints is None:
                self.orientation_joint_neutral[key] = (
                    self._capture_orientation_joints(adapter, side)
                )
                joints = self.orientation_joint_neutral[key]
            vector = (
                self.forearm_wrist_delta[side].as_rotvec()
                * self.wrist_rotation_gain
            )
            twist = int(self.forearm_twist_axis.get(side, 2))
            transverse = [axis for axis in range(3) if axis != twist]
            mapped = {
                "roll": vector[twist],
                "pitch": vector[transverse[0]],
                "yaw": vector[transverse[1]],
            }
            for role, axis in (("roll", 0), ("pitch", 1), ("yaw", 2)):
                entry = joints.get(role)
                if entry is None:
                    continue
                target = float(np.clip(
                    entry["neutral"] + mapped[role],
                    entry["lower"],
                    entry["upper"],
                ))
                adapter.p.setJointMotorControl2(
                    adapter.body,
                    entry["index"],
                    adapter.p.POSITION_CONTROL,
                    targetPosition=target,
                    force=200.0,
                    physicsClientId=adapter.cid,
                )

    def _update_forearm_relative_wrist(self, side, frame):
        """Track hand orientation relative to its own forearm."""
        if frame is None:
            return
        transforms = frame.metadata.get(side + "_forearm_transforms")
        if transforms is None:
            return
        transforms = np.asarray(transforms, dtype=np.float64)
        if transforms.shape != (2, 4, 4) or not np.isfinite(transforms).all():
            return
        current = Rotation.from_matrix(transforms[1, :3, :3])
        tracker = self.trackers[side]
        if tracker.neutral is None:
            self.forearm_wrist_neutral.pop(side, None)
            self.forearm_wrist_delta[side] = Rotation.identity()
            return
        neutral = self.forearm_wrist_neutral.get(side)
        if neutral is None:
            self.forearm_wrist_neutral[side] = current
            self.forearm_wrist_delta[side] = Rotation.identity()
            forearm = transforms[1, :3, 3]
            norm = float(np.linalg.norm(forearm))
            self.forearm_twist_axis[side] = (
                int(np.argmax(np.abs(forearm))) if norm > 1e-8 else 2
            )
            return
        wanted = (neutral.inv() * current).as_rotvec()
        current_delta = self.forearm_wrist_delta[side].as_rotvec()
        self.forearm_wrist_delta[side] = Rotation.from_rotvec(
            current_delta + 0.35 * (wanted - current_delta),
        )

    def _capture_orientation_joints(self, adapter, side):
        names = [name for _index, name in adapter.arm[side]]

        def first(*tokens):
            for token in tokens:
                for name in names:
                    if token in name:
                        return name
            return None

        selected = {
            "roll": first("wrist_roll", "elbow_roll"),
            "pitch": first("wrist_pitch"),
            "yaw": first("wrist_yaw"),
        }
        captured = {}
        for role, name in selected.items():
            if name is None:
                continue
            index = adapter.index_of[name]
            info = adapter.p.getJointInfo(
                adapter.body, index, physicsClientId=adapter.cid,
            )
            captured[role] = {
                "name": name,
                "index": index,
                "neutral": float(adapter.p.getJointState(
                    adapter.body, index, physicsClientId=adapter.cid,
                )[0]),
                "lower": float(info[8]),
                "upper": float(info[9]),
            }
        return captured

    def _draw_axes(self, adapter, side, target):
        draw = getattr(adapter.p, "addUserDebugLine", None)
        if draw is None:
            return
        point, actual = adapter.measure(side)
        origin = np.asarray(point)
        for label, rotation, length in (("actual", Rotation.from_quat(actual), .06),
                                         ("target", target, .1)):
            axes = rotation.as_matrix()
            for axis, color in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                key = (adapter.robot_type, side, label, axis)
                self.axis_lines[key] = draw(
                    origin.tolist(), (origin + length * axes[:, axis]).tolist(), color,
                    lineWidth=2 if label == "target" else 4,
                    replaceItemUniqueId=self.axis_lines.get(key, -1),
                    physicsClientId=adapter.cid)

    def solve_vr(self, frame, dt):
        """VR has wrist translation, no fabricated shoulder/elbow observations."""
        commands = {}
        self.update(None if frame is None else frame.wrists, dt)
        for side in self.trackers:
            self._update_forearm_relative_wrist(
                side, None if frame is None else frame,
            )
        for side, tracker in self.trackers.items():
            if tracker.neutral is None:
                continue
            targets = {name: tuple(self.anchors[(name, side)][0] + tracker.displacement)
                       for name in self.driver.ik}
            pose_orientations = {
                name: (self.orientations[side][name]
                       if adapter.ik_mode == "pose" else None)
                for name, adapter in self.driver.ik.items()
            }
            commands[side] = self.driver.solve_each(
                side, targets, source="base",
                orientation=pose_orientations,
            )

        return commands

    def apply_vr(self, frame, dt):
        for side, reports in self.solve_vr(frame, dt).items():
            self.driver.apply_solutions(side, reports)
            self._apply_wrist_rotation(side, self.trackers[side])

    def record(self):
        """Call after physics; retain the latest 1800 frames for manual acceptance."""
        self.recorded_frames += 1
        self.history.append({"frame": self.recorded_frames,
            "timestamps": {s: t.last_timestamp for s, t in self.trackers.items()},
            "states": {s: t.status for s, t in self.trackers.items()},
            "target_xyzw": {s: dict(values) for s, values in self.orientations.items()},
            "robots": self._measurements()})

    def _measurements(self):
        return {name: {side: {
                    "actual_xyzw": list(adapter.measure(side)[1]),
                    "orientation_error_deg": (adapter.orientation_error_deg(side, self.orientations[side][name])
                        if self.orientations[side][name] is not None else None),
                    "position_error_mm": (adapter.residual_mm(side)
                        if side in adapter.last_target_world else None),
                    "ik": adapter.last_solve.get(side)} for side in self.routes}
                    for name, adapter in self.driver.ik.items()}

    def summary(self):
        return {"sides": {s: t.summary() for s, t in self.trackers.items()},
                "target_xyzw": {s: dict(values) for s, values in self.orientations.items()},
                "alignment_anchors": {name + "/" + side: {"position_base_m": p.tolist(),
                    "orientation_world_xyzw": r.as_quat().tolist()}
                    for (name, side), (p, r) in self.anchors.items()},
                "robots": self._measurements(), "frames_recorded": self.recorded_frames,
                "applied_frames": dict(self.driver.applied),
                "history_capacity": self.history.maxlen, "history": list(self.history)}


def vr_arm_controller(scene, routes):
    """Standalone hand scenes have no arms; robot scenes follow wrists by default."""
    if not hasattr(scene, "robots"):
        return None
    from teleoperation.simulation.arm_scene_driver import ArmSceneDriver
    driver = ArmSceneDriver(scene, sides=tuple(routes), lock_others=True,
                            rest_poses="current", elbow_recovery_deg=0)
    return WristSceneController(driver, routes=routes)
