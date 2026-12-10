"""Drive both hands and arms on the robot already loaded by task_eval."""

import json
import logging
import math
import time
from contextlib import ExitStack
from pathlib import Path


FFG_ARGUMENTS = (
    "--left-port", "--right-port", "--left-calibration", "--right-calibration",
    "--ta-can", "--ta-map",
)


def add_ffg_arguments(parser):
    group = parser.add_argument_group("FFG + LTA live input")
    for flag in FFG_ARGUMENTS[:-2]:
        group.add_argument(flag)
    group.add_argument("--ta-can", nargs=2, metavar=("INTERFACE", "CHANNEL"))
    group.add_argument("--ta-map", metavar="PATH", help="LTA mapping for the selected robot")
    group.add_argument("--ffg-baudrate", type=int, help="Serial baud rate for both FFG ports")
    group.add_argument("--ffg-snapshot-interval-s", type=float,
                       help="Seconds of simulation between PNG screenshots during the task")


def ffg_arguments(args):
    values = {flag: getattr(args, flag[2:].replace("-", "_")) for flag in FFG_ARGUMENTS}
    if args.ffg_baudrate is not None:
        values["--ffg-baudrate"] = args.ffg_baudrate
    if args.ffg_snapshot_interval_s is not None:
        values["--ffg-snapshot-interval-s"] = args.ffg_snapshot_interval_s
    return values


def validate_ffg_arguments(values):
    missing = [flag for flag in FFG_ARGUMENTS if not values.get(flag)]
    if missing:
        raise ValueError("FFG + LTA requires " + ", ".join(missing))
    if values.get("--ffg-baudrate", 1) <= 0:
        raise ValueError("--ffg-baudrate must be positive")
    interval = values.get("--ffg-snapshot-interval-s", 1.0)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("--ffg-snapshot-interval-s must be finite and positive")
    for flag in ("--left-calibration", "--right-calibration", "--ta-map"):
        if not Path(values[flag]).is_file():
            raise ValueError(f"{flag}: file not found: {values[flag]}")


def initialize_task_joints(env, spec, positions, *, arm_force, hand_force):
    import pybullet as bullet
    from teleoperation.simulation.robot_backends import write_joint_positions

    names = env.robot_loader.all_joints
    for part, values in positions.items():
        joints = spec.parts[part].joint_names
        for joint, position in zip(joints, values):
            bullet.resetJointState(env.robot_id, names[joint], float(position),
                                   physicsClientId=env.client)
        write_joint_positions(bullet, env.client, env.robot_id, names, joints, values,
                              force=arm_force if part.endswith("_arm") else hand_force)


def prepare_ffg_startup(env, mapping_path, *, arm_force, hand_force):
    from teleoperation.retargeting.arm.linker_ta_mapping import NativeLinkerTAArmMapper
    from teleoperation.robots.control_spec import load_robot_control_spec

    spec = load_robot_control_spec(env.robot_type)
    mapper = NativeLinkerTAArmMapper(spec, mapping_path)
    positions = {name: part.reference for name, part in spec.parts.items()
                 if name.endswith("_hand")}
    initialize_task_joints(env, spec, positions, arm_force=arm_force, hand_force=hand_force)
    return spec, mapper


def set_gr1_elbow_rest_pose(env, mapper, *, arm_force):
    import pybullet as bullet
    from teleoperation.simulation.robot_backends import write_joint_positions

    names = env.robot_loader.all_joints
    elbows = ["left_elbow_pitch_joint", "right_elbow_pitch_joint"]
    # Older GR1 maps omit the rest angle. Zero is the downward pose.
    positions = [mapper.rest_pose_rad.get(side, {}).get(joint, 0.0)
                 for side, joint in zip(("left", "right"), elbows)]
    for joint, angle in zip(elbows, positions):
        bullet.resetJointState(env.robot_id, names[joint], angle, physicsClientId=env.client)
    write_joint_positions(bullet, env.client, env.robot_id, names, elbows, positions,
                          force=arm_force)


class TaskRobotBackend:
    """Bind the native command contract to an existing PyBullet task robot."""

    def __init__(self, env, spec, *, arm_force, hand_force, detect_overlaps=True):
        import pybullet as bullet
        from teleoperation.simulation.robot_backends import SimulationGroup

        self.spec = spec
        self.cid = env.client
        self.bullet_binding = (bullet, env.client, env.robot_id)
        self.names = env.robot_loader.all_joints
        self.forces = {"arm": arm_force, "hand": hand_force}
        self.frames = 0
        self.physics_group = SimulationGroup(scene=self, owns_scene=False)
        self.startup_overlaps = {}
        if detect_overlaps:
            self._suspend_startup_overlaps(env.task.objects)

    def _suspend_startup_overlaps(self, objects):
        bullet, client, robot = self.bullet_binding
        bullet.performCollisionDetection(physicsClientId=client)
        # Final placement can leave props intersecting the held robot even
        # though the scene has already settled. Avoid a depenetration impulse.
        # Query active contacts so scene-specific collision filters stay in effect.
        task_bodies = {body for name, body in objects.items() if name != "table"}
        for point in bullet.getContactPoints(bodyA=robot, physicsClientId=client):
            body = point[2]
            if body in task_bodies and point[8] < 0.0:
                self.startup_overlaps.setdefault(body, set()).add((point[3], point[4]))
        for body, pairs in self.startup_overlaps.items():
            for robot_link, object_link in pairs:
                bullet.setCollisionFilterPair(
                    robot, body, robot_link, object_link, 0, physicsClientId=client)

    def _restore_separated_collisions(self):
        bullet, client, robot = self.bullet_binding
        for body, pairs in list(self.startup_overlaps.items()):
            # Closest-point queries also see disabled pairs. Leave 5 mm of
            # clearance before returning a pair to the contact solver.
            nearby = {(point[3], point[4]) for point in bullet.getClosestPoints(
                robot, body, distance=0.005, physicsClientId=client)}
            separated = pairs - nearby
            for robot_link, object_link in separated:
                bullet.setCollisionFilterPair(
                    robot, body, robot_link, object_link, 1, physicsClientId=client)
            pairs.difference_update(separated)
            if not pairs:
                del self.startup_overlaps[body]

    def alive(self):
        bullet, client, _ = self.bullet_binding
        return bool(bullet.isConnected(client))

    def step(self):
        bullet, client, _ = self.bullet_binding
        for _ in range(self.steps_per_frame):
            if self.startup_overlaps:
                self._restore_separated_collisions()
            bullet.stepSimulation(physicsClientId=client)
        self.frames += 1

    def read_state(self):
        import numpy as np

        bullet, client, body = self.bullet_binding
        return {
            name: np.array([state[0] for state in bullet.getJointStates(
                body, [self.names[joint] for joint in part.joint_names], physicsClientId=client)])
            for name, part in self.spec.parts.items()
        }

    def initial_state(self):
        import numpy as np

        positions = self.read_state()
        for name, part in self.spec.parts.items():
            lower, upper = np.asarray(part.limits).T
            positions[name] = np.clip(positions[name], lower, upper)
        for side, hand in self.spec.hand_specs.items():
            key = f"{side}_hand"
            measured = dict(zip(hand.joint_names, positions[key]))
            independent = [measured[name] for name in hand.independent_joint_names]
            expanded = hand.expand(np.clip(independent, *hand.bounds.T))
            positions[key] = [expanded[name] for name in hand.joint_names]
        return positions

    def validate(self, frame):
        self.spec.validate_frame(frame)

    def write(self, frame):
        from teleoperation.simulation.robot_backends import write_joint_positions

        for name, part in frame.parts.items():
            write_joint_positions(*self.bullet_binding, self.names,
                                  part.joint_names, part.positions,
                                  force=self.forces[name.split("_")[1]])

    def close(self):
        pass


class FFGTaskPolicy:
    """Sample both devices at 30 Hz and advance exactly one physics step per call."""

    advances_physics = True
    control_substeps = 8

    def __init__(self, env, config, *, arm_force, hand_force, telemetry_path=None, prepared=None):
        from teleoperation.applications.ffg_hand_control import FFGHandRetargeter
        from teleoperation.applications.robot_session import RobotControlSession
        from teleoperation.inputs.ffg import LiveFFG
        from teleoperation.inputs.linker_ta_can import LinkerTACANSource

        self.robot = env.robot_type
        spec, mapper = prepared or prepare_ffg_startup(
            env, config["--ta-map"], arm_force=arm_force, hand_force=hand_force)
        if set(mapper.axes) != {"left", "right"}:
            raise ValueError(f"{self.robot}: --ta-map needs enabled bindings on both arms")
        backend = TaskRobotBackend(env, spec, arm_force=arm_force, hand_force=hand_force,
                                   detect_overlaps=False)
        initial_positions = backend.initial_state()
        initialize_task_joints(env, spec, initial_positions, arm_force=arm_force,
                               hand_force=hand_force)
        backend._suspend_startup_overlaps(env.task.objects)
        ports = {side: config[f"--{side}-port"] for side in spec.hand_specs}
        calibrations = {side: config[f"--{side}-calibration"] for side in spec.hand_specs}
        hand = FFGHandRetargeter({hand.key: hand for hand in spec.hand_specs.values()},
                                 calibrations, max_age_ms=100)
        self.telemetry_path = telemetry_path
        self.telemetry = None
        self.dt = backend.physics_group.time_step
        self.steps = 0
        self.origin_ns = self.deadline = None
        with ExitStack() as resources:
            self.session = RobotControlSession(
                {self.robot: backend}, source_kind="ffg", ffg_hand=hand,
                ta_mappers={self.robot: mapper}, initial_positions={self.robot: initial_positions},
            )
            resources.callback(self.session.close)
            if telemetry_path:
                path = Path(telemetry_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.telemetry = resources.enter_context(path.open("a", encoding="utf-8"))
            self.ffg_baudrate = config.get("--ffg-baudrate")
            self.ffg = LiveFFG(ports, logging.getLogger(__name__), baudrate=self.ffg_baudrate)
            resources.callback(self.ffg.close)
            self.ta = LinkerTACANSource.from_adapter(
                *config["--ta-can"], rate_hz=60, timeout_ms=15, retain_complete_ms=100)
            resources.callback(self.ta.close)
            self.ffg.start()
            self.ta.start()
            self.resources = resources.pop_all()
        self.backend = backend

    def __call__(self, step):
        now = time.perf_counter()
        if self.deadline is not None and now < self.deadline:
            time.sleep(self.deadline - now)
        self.deadline = max(self.deadline or now, time.perf_counter() - self.dt) + self.dt
        if step % self.control_substeps:
            self.backend.physics_group.advance(1)
            return

        now_ns = time.monotonic_ns()
        if self.origin_ns is None:
            self.origin_ns = now_ns
        elapsed = (now_ns - self.origin_ns) / 1e9
        batch = self.session.next_batch(
            self.ffg.latest(), self.steps, elapsed, ta_samples=self.ta.latest(now_ns),
            ta_now_ns=now_ns, ta_origin_ns=self.origin_ns,
            integration_dt=self.control_substeps * self.dt if self.steps == 0 else None,
        )
        self.session.submit(batch, steps=1)
        self.steps += 1
        if self.telemetry is not None:
            actual = self.backend.read_state()
            self.telemetry.write(json.dumps({
                "sim_step": step, "wall_s": elapsed,
                "parts": {name: {"status": part.status, "joint_names": part.joint_names,
                                 "target_rad": part.positions.tolist(), "actual_rad": actual[name].tolist()}
                          for name, part in batch[self.robot].parts.items()},
            }) + "\n")
            self.telemetry.flush()

    def report(self):
        return {"control_frames": self.steps, "side": "both", "grasp_assist": False,
                "ffg_baudrate": self.ffg_baudrate,
                "ffg": self.session.ffg_hand.summary(), "ta": self.ta.summary(),
                "arms": self.session.ta_arms.summary(), "telemetry_path": self.telemetry_path}

    def close(self):
        self.resources.close()
