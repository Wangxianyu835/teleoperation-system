"""Multi-robot arm IK: profiles, per-robot joint selection, and headless tracking.

Covers the three layers added on the simulation side (none of them touch the
teammate's baseline files):

    teleoperation.simulation.arm_profiles     per-robot table (pure arithmetic)
    teleoperation.simulation.arm_ik           PyBullet IK per loaded robot
    teleoperation.simulation.arm_scene_driver release the scene's arm holds + drive

The numbers asserted here are the ones measured on this machine
(``devtools/verify_arm_multi_robot.py``, 2026-10-12, gravity -9.81, holds active,
full sweep per profile): h1_2 pose mean 17.0 / max 23.8 mm, gr1_t2 position mean 8.9
/ max 13.3 mm, g1 position mean 7.7 / max 14.9 mm, travel within 1 mm of the target.
The thresholds come from each profile, so a robot whose arm stops being tracked fails
this test instead of silently producing a frozen arm.
"""

import math
import unittest
from pathlib import Path

import numpy as np

from teleoperation.simulation.arm_profiles import (
    ARM_PROFILES,
    SIDES,
    TRON2A,
    ArmProfile,
    all_robots,
    classify_arm_dof,
    describe,
    loadable_robots,
    profile_for,
    table,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOTS_ROOT = ROOT / "assets" / "robots" / "from_teleopbench"
URDF_PATHS = {"h1_2": ROBOTS_ROOT / "h1_2" / "h1_2.urdf",
              "gr1_t2": ROBOTS_ROOT / "gr1" / "urdf" / "robot.urdf",
              "g1": ROBOTS_ROOT / "g1" / "g1_29dof_with_hand_lock_waist.urdf"}
ASSETS_AVAILABLE = all(path.is_file() for path in URDF_PATHS.values())
PAPER_ROBOTS = ("h1_2", "gr1_t2", "g1")
#: Hand mount each robot ends at (measured 2026-10-10); gr1_t2 has no wrist link.
EE_LINKS = {"h1_2": "right_wrist_yaw_link",
            "gr1_t2": "right_hand_pitch_link",
            "g1": "right_wrist_yaw_link"}
try:
    import pybullet  # noqa: F401  (import check only)

    PYBULLET_AVAILABLE = True
except ImportError:  # pragma: no cover - environment without pybullet
    PYBULLET_AVAILABLE = False


class ArmProfileTableTests(unittest.TestCase):
    """The table is the single place that decides which arm a robot_type gets."""

    def test_every_paper_robot_is_loadable_and_tron2a_is_only_registered(self):
        self.assertEqual(set(loadable_robots()), set(PAPER_ROBOTS))
        self.assertIn(TRON2A, all_robots())
        self.assertFalse(ARM_PROFILES[TRON2A].loadable)
        self.assertNotIn(TRON2A, loadable_robots())

    def test_wrong_robot_type_fails_loudly_with_the_known_names(self):
        with self.assertRaisesRegex(KeyError, "h1_2"):
            profile_for("H1-2")
        with self.assertRaisesRegex(ValueError, "registered but not loadable"):
            profile_for(TRON2A)

    def test_ik_mode_is_driven_by_the_robot_not_by_the_caller(self):
        # h1_2 keeps the orientation constraint; the other two do not (gr1_t2 has no
        # wrist link, and both track the uncalibrated orientation convention poorly).
        self.assertEqual(profile_for("h1_2").ik_mode, "pose")
        self.assertEqual(profile_for("g1").ik_mode, "position")
        self.assertEqual(profile_for("gr1_t2").ik_mode, "position")

    def test_operator_targets_are_scaled_per_robot(self):
        for robot in PAPER_ROBOTS:
            profile = profile_for(robot)
            mapped = profile.base_target_from_operator((0.10, -0.05, 0.02))
            expected = tuple(offset + profile.metric_scale * value
                             for offset, value in zip(profile.metric_offset,
                                                      (0.10, -0.05, 0.02)))
            np.testing.assert_allclose(mapped, expected, atol=1e-12)
        # The same operator motion therefore reaches different base-frame targets.
        h1_2, g1 = profile_for("h1_2"), profile_for("g1")
        self.assertGreater(h1_2.metric_scale, g1.metric_scale)
        self.assertNotEqual(h1_2.base_target_from_operator((0.1, 0.0, 0.0)),
                            g1.base_target_from_operator((0.1, 0.0, 0.0)))

    def test_reach_box_is_centred_on_the_profile_offset(self):
        profile = profile_for("h1_2")
        low, high = profile.reach(0.05)
        np.testing.assert_allclose(low, np.asarray(profile.metric_offset) - 0.05)
        np.testing.assert_allclose(high, np.asarray(profile.metric_offset) + 0.05)

    def test_bad_profile_values_are_rejected_at_construction(self):
        with self.assertRaisesRegex(ValueError, "ik_mode"):
            ArmProfile(robot_type="x", ik_mode="twist")
        with self.assertRaisesRegex(ValueError, "metric_scale"):
            ArmProfile(robot_type="x", metric_scale=0.0)
        with self.assertRaisesRegex(ValueError, "metric_offset"):
            ArmProfile(robot_type="x", metric_offset=(0.1, 0.0))

    def test_describe_and_table_are_json_able(self):
        import json

        payload = json.dumps(table())
        self.assertIn("h1_2", payload)
        entry = describe("gr1_t2")
        self.assertEqual(entry["ik_mode"], "position")
        self.assertEqual(len(entry["metric_offset"]), 3)
        self.assertTrue(entry["loadable"])
        self.assertFalse(describe(TRON2A)["loadable"])



@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class ThreeRobotArmIkTests(unittest.TestCase):
    """One shared headless scene: every arm must track, everything else must hold."""

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        # The scene is the teammate's class, built exactly as the realtime app builds
        # it (hands on, no display); only the arms are ours afterwards.
        cls.scene = ThreeRobotHandScene(sides=("right",), gui=False)
        cls.robots = {robot["type"]: robot for robot in cls.scene.robots}
        cls.held_before = {name: len(robot["hold_ids"])
                           for name, robot in cls.robots.items()}
        cls.driver = ArmSceneDriver(cls.scene, sides=("right",))
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.gui = None
        cls.scene.close()

    def test_one_adapter_per_loaded_robot_with_seven_arm_joints(self):
        self.assertEqual(set(self.driver.ik), set(PAPER_ROBOTS))
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            with self.subTest(robot=robot):
                self.assertEqual(adapter.robot_type, robot)
                self.assertEqual(adapter.ik_mode, profile_for(robot).ik_mode)
                self.assertEqual(len(adapter.arm["right"]), 7)
                self.assertEqual(classify_arm_dof(adapter.body, adapter.cid),
                                 {"left": 7, "right": 7})
                self.assertEqual(adapter.ee["right"][1], EE_LINKS[robot])
                # h1_2 keeps the orientation constraint, the other two do not.
                self.assertEqual(adapter.ik_mode, profile_for(robot).ik_mode)

    def test_scene_releases_exactly_the_driven_arm_joints(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            expected = sorted(name for _index, name in adapter.arm["right"])
            with self.subTest(robot=robot):
                released = self.driver.released[robot]
                self.assertEqual(released["count"], 7)
                self.assertEqual(sorted(released["joints"]), expected)
                self.assertEqual(released["held_after"],
                                 self.held_before[robot] - 7)
                self.assertGreater(released["held_after"], 0)
                for index in adapter.arm_ids["right"]:
                    self.assertNotIn(index, self.robots[robot]["hold_ids"])

    @staticmethod
    def reset_arm(adapter):
        """Put the arm back where the loader left it, so two solves start alike."""
        for index, angle in adapter.hold.items():
            if index in adapter.driven:
                pybullet.resetJointState(adapter.body, index, angle,
                                         physicsClientId=adapter.cid)

    def test_ik_mode_from_the_profile_decides_if_orientation_is_constrained(self):
        way_off = (0.0, 0.0, 0.0, 1.0)
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            profile = profile_for(robot)
            with self.subTest(robot=robot):
                self.reset_arm(adapter)
                values = adapter.solve("right", profile.metric_offset,
                                       orientation=way_off)
                self.assertEqual(sorted(values),
                                 sorted(name for _i, name in adapter.arm["right"]))
                if profile.ik_mode == "pose":
                    np.testing.assert_allclose(adapter.last_orientation["right"],
                                               way_off, atol=1e-12)
                else:
                    # A position-only profile must ignore the orientation argument:
                    # same start, same target -> same numbers (solve() warm-starts,
                    # so the arm is reset in between).
                    self.assertIsNone(adapter.last_orientation["right"])
                    self.reset_arm(adapter)
                    baseline = adapter.solve("right", profile.metric_offset)
                    np.testing.assert_allclose(list(values.values()),
                                               list(baseline.values()), atol=1e-9)

    def test_each_arm_tracks_its_own_base_frame_target_and_moves(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            profile = profile_for(robot)
            half = 0.5 * profile.sweep_amplitude_m
            offset = np.asarray(profile.metric_offset)
            corners = [offset + np.array([half, 0.0, half]),
                       offset + np.array([-half, 0.0, -half])]
            positions = []
            for corner in corners:
                self.driver.apply("right", corner, source="base")
                self.driver.step(16)
                positions.append(np.asarray(adapter.measure("right")[0]))
            with self.subTest(robot=robot):
                residual = adapter.residual_mm("right")
                self.assertLess(residual, profile.max_residual_mm,
                                f"{robot}: residual {residual:.1f} mm")
                travel = float(np.ptp(np.asarray(positions), axis=0).max() * 1e3)
                self.assertGreater(travel, profile.min_travel_mm,
                                   f"{robot}: wrist travelled {travel:.1f} mm")

    def test_one_operator_motion_reaches_all_three_arms(self):
        operator = (0.05, 0.0, 0.0)
        reports = self.driver.apply_operator("right", operator)
        self.assertEqual(set(reports), set(PAPER_ROBOTS))
        world_x = {}
        for robot, report in reports.items():
            adapter = self.driver.ik[robot]
            profile = profile_for(robot)
            expected_base = profile.base_target_from_operator(operator)
            with self.subTest(robot=robot):
                np.testing.assert_allclose(adapter.last_target_world["right"],
                                           adapter.to_world(expected_base), atol=1e-9)
                # The operator's 5 cm is scaled and offset per robot, never metres-as-is.
                self.assertGreater(expected_base[0], operator[0])
                self.assertEqual(report["ee"], EE_LINKS[robot])
                world_x[robot] = adapter.last_target_world["right"][0]
        # One motion, three robots: the targets keep the scene's spacing.  The URDFs
        # carry a few centimetres of base X of their own, hence the loose delta.
        self.assertAlmostEqual(world_x["h1_2"] - world_x["gr1_t2"], -2.4, delta=0.25)
        self.assertAlmostEqual(world_x["g1"] - world_x["gr1_t2"], 2.4, delta=0.25)

    def test_world_space_targets_must_include_the_base_height(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            profile = profile_for(robot)
            base = np.asarray(adapter.base_position())
            base_target = np.asarray(profile.metric_offset)
            with self.subTest(robot=robot):
                self.assertGreater(base[2], 0.5)
                np.testing.assert_allclose(adapter.target_in_world(base_target, "base"),
                                           base + base_target, atol=1e-9)
                naive = np.asarray(adapter.target_in_world(base_target, "world"))
                np.testing.assert_allclose(naive, base_target, atol=1e-9)
                # Taking base-frame numbers as world coordinates lands base_z low:
                # the measured trap is ~866 mm on h1_2 (base_z 1.00 + ground lift).
                self.assertGreater(abs(naive[2] - (base + base_target)[2]), 0.7)

    def test_a_relative_orientation_is_composed_with_the_neutral_pose(self):
        from teleoperation.simulation.arm_ik import quaternion_multiply

        adapter = self.driver.ik["h1_2"]                 # the pose-mode profile
        self.reset_arm(adapter)
        relative = (0.0, 0.130526192220052, 0.0, 0.991444861373810)   # 15 deg about y
        adapter.solve("right", profile_for("h1_2").metric_offset,
                      orientation=relative, orientation_frame="neutral")
        expected = quaternion_multiply(adapter.neutral_orientation["right"], relative)
        np.testing.assert_allclose(adapter.last_orientation["right"], expected, atol=1e-12)
        # A relative identity means "stay at the neutral pose", i.e. the composed
        # target is exactly the build-time orientation.
        self.reset_arm(adapter)
        adapter.solve("right", profile_for("h1_2").metric_offset,
                      orientation=(0.0, 0.0, 0.0, 1.0), orientation_frame="neutral")
        np.testing.assert_allclose(adapter.last_orientation["right"],
                                   adapter.neutral_orientation["right"], atol=1e-12)

    def test_an_unknown_orientation_frame_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "orientation_frame"):
            self.driver.ik["h1_2"].solve("right", profile_for("h1_2").metric_offset,
                                         orientation=(0.0, 0.0, 0.0, 1.0),
                                         orientation_frame="laptop")

    def test_posture_metrics_see_the_shoulder_elbow_and_upper_arm_move(self):
        import json

        adapter = self.driver.ik["h1_2"]
        self.reset_arm(adapter)
        adapter.clear_posture()
        base = np.asarray(profile_for("h1_2").realtime_neutral("right"), dtype=np.float64)
        for offset in (np.zeros(3), np.array([0.12, 0.0, 0.08]),
                       np.array([0.02, -0.12, 0.12]), np.array([0.10, 0.10, 0.0])):
            self.driver.apply_each("right", {robot: tuple(base + offset)
                                             for robot in PAPER_ROBOTS})
            self.driver.step(6)
        entry = adapter.posture_summary("right")
        json.dumps(entry)
        # 单侧驱动时量不出双臂间隙（这个 driver 只驱动右侧）——哨兵值而不是 0。
        self.assertEqual(self.driver.forearm_gap_mm(), {})
        self.assertGreaterEqual(entry["frames"], 4)
        self.assertGreater(entry["shoulder_travel_deg"], 1.0, entry)
        self.assertGreater(entry["upper_arm_dir_travel_deg"], 1.0, entry)
        self.assertGreater(entry["elbow_span_mm"], 5.0, entry)
        self.assertGreaterEqual(len(entry["shoulder_range_deg"]), 3)
        self.assertLess(entry["elbow_bend_deg"]["min"], 180.0)
        # The three FK points are the real arm: H1-2 measures 331 mm + 229 mm
        # (2026-10-12), so a wrong link mapping would show up right here.
        points = adapter.arm_points("right")
        upper = float(np.linalg.norm(np.asarray(points["elbow"]) - np.asarray(points["shoulder"])))
        forearm = float(np.linalg.norm(np.asarray(points["wrist"]) - np.asarray(points["elbow"])))
        self.assertAlmostEqual(upper, 0.331, delta=0.02)
        self.assertAlmostEqual(forearm, 0.229, delta=0.02)

    def test_non_driven_joints_stay_held_while_the_arms_move(self):
        self.driver.apply_each("right", {robot: profile_for(robot).metric_offset
                                         for robot in PAPER_ROBOTS})
        self.driver.step(12)
        drift = self.driver.hold_drift()
        for robot in PAPER_ROBOTS:
            entry = drift[robot]
            with self.subTest(robot=robot):
                self.assertLess(entry["max_drift_rad"], 0.05, entry)
                self.assertGreater(entry["held_joints"], 0)
                # Held-but-unmapped hand joints droop under gravity; informational.
                self.assertLess(entry["hand_drift_rad"], 0.3, entry)
        for entry in self.scene.summary()["robots"]:
            self.assertEqual(entry["held_joints"],
                             self.held_before[entry["robot"]] - 7)

    def test_apply_each_needs_a_target_for_every_driven_robot(self):
        with self.assertRaisesRegex(ValueError, "no target given"):
            self.driver.apply_each("right", {"h1_2": (0.24, 0.0, 0.19)})
        with self.assertRaisesRegex(ValueError, "not driven"):
            self.driver.apply("left", (0.24, 0.0, 0.19))

    def test_summary_states_which_arm_each_robot_got(self):
        import json

        self.driver.apply("right", (0.2, 0.0, 0.15), source="base")
        self.driver.step(8)
        payload = self.driver.summary()
        json.dumps(payload)          # report payload must stay JSON-able
        self.assertEqual(payload["scene"], "three_robots+arm_ik")
        self.assertEqual(payload["released_arm_joints"],
                         {robot: 7 for robot in PAPER_ROBOTS})
        self.assertEqual(set(payload["residual_mm"]), set(PAPER_ROBOTS))
        self.assertIn("hands", payload)
        # 腕关节行程（``at_limit`` = 「转不过去」的物理上限）：报告里必须有这一列。
        self.assertEqual(set(payload["wrist_usage"]), set(PAPER_ROBOTS))
        for robot in PAPER_ROBOTS:
            entry = payload["robots"][robot]
            with self.subTest(robot=robot):
                self.assertEqual(entry["ik_mode"], profile_for(robot).ik_mode)
                self.assertEqual(entry["driven_joints"], 7)
                self.assertEqual(entry["end_effector"]["right"]["link"],
                                 EE_LINKS[robot])
                self.assertIn("right", entry["arm_joints"])
                usage = payload["wrist_usage"][robot]["right"]
                self.assertEqual(set(usage), set(entry["orientation_joints"]["right"]))
                for joint, cell in usage.items():
                    self.assertGreaterEqual(cell["usage"], 0.0, joint)
                    self.assertLessEqual(cell["usage"], 1.0, joint)
                    self.assertIsInstance(cell["at_limit"], bool, joint)


class SegmentDistanceTests(unittest.TestCase):
    """Two-segment shortest distance: the geometry behind the forearm-gap metric."""

    def test_known_cases(self):
        from teleoperation.simulation.arm_scene_driver import _segment_distance

        # Parallel, 0.1 m apart
        self.assertAlmostEqual(_segment_distance((0, 0, 0), (1, 0, 0),
                                                 (0, 0.1, 0), (1, 0.1, 0)), 0.1, places=12)
        # Crossing at right angles -> touching
        self.assertAlmostEqual(_segment_distance((0, 0, 0), (1, 0, 0),
                                                 (0.5, -1, 0), (0.5, 1, 0)), 0.0, places=12)
        # Collinear but disjoint -> end-to-end distance
        self.assertAlmostEqual(_segment_distance((0, 0, 0), (1, 0, 0),
                                                 (2, 0, 0), (3, 0, 0)), 1.0, places=12)
        # Degenerate: a zero-length segment on either side is a point
        self.assertAlmostEqual(_segment_distance((0, 0, 0), (0, 0, 0),
                                                 (0, 0, 3), (0, 0, 3)), 3.0, places=12)
        self.assertAlmostEqual(_segment_distance((0, 0, 0), (0, 0, 0),
                                                 (0, 0, 3), (1, 0, 3)), 3.0, places=12)


@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class TwoSidedForearmGapTests(unittest.TestCase):
    """Both arms driven: the left/right forearm gap (the crossing / midline signal)."""

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=("left", "right"), gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=("left", "right"))
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def test_the_gap_is_measured_per_robot_and_summarised(self):
        import json

        for _ in range(4):
            for side in ("left", "right"):
                self.driver.apply_each(
                    side, {robot: profile_for(robot).realtime_neutral(side)
                           for robot in PAPER_ROBOTS})
            self.driver.step(6)
        gap = self.driver.forearm_gap_mm()
        self.assertEqual(set(gap), set(PAPER_ROBOTS))
        for robot, value in sorted(gap.items()):
            with self.subTest(robot=robot):
                self.assertGreater(value, 0.0)
        summary = self.driver.forearm_gap_summary()
        json.dumps(summary)
        self.assertGreaterEqual(summary["frames"], 4)
        self.assertEqual(set(summary["min_mm"]), set(PAPER_ROBOTS))
        self.assertEqual(summary["worst_mm"], min(summary["min_mm"].values()))
        posture = self.driver.posture_summary()
        self.assertEqual(set(posture), set(PAPER_ROBOTS))
        self.assertEqual(set(posture["h1_2"]), {"left", "right"})
        json.dumps(self.driver.summary())      # the report payload stays JSON-able


@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class ArmTargetSlewTests(unittest.TestCase):
    """The slew cap has to be real, and the working point has to stay reachable apart.

    ``PyBulletArmIK.solve`` starts from the body's current angles, so a target that
    arrives in one large step can land the two-pass solver in a bad branch and it keeps
    solving into that branch every frame.  Measured on this machine 2026-10-13 (gravity
    -9.81, 60 iterations / 1e-4, the app's own settings):

        one command then hold   h1_2 47.8 mm, forearms  6.0 mm apart (hands on the midline)
                                gr1_t2 31.6 mm, g1 68.7 mm -- all three over the 30 mm gate
        20 mm/frame walk-in     h1_2  8.9 mm, forearms 83.5 mm apart
                                gr1_t2 6.7 mm / 200.0 mm, g1 8.9 mm / 186.8 mm
        replayed live session   h1_2 steady 45 mm -> 9 mm (frames 105-165)

    The fixture commands every frame like the app does, so here the *cap itself* is the
    regression (``test_a_single_call_moves_a_target_at_most_the_cap``); the second test
    then pins the property that matters to the eye: both wrists on their own side of the
    robot, on target, with the forearms clearly apart.
    """

    SLEW_M = 0.02

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        # Same scene the app builds (hands on, headless), fresh so the arms start where
        # a live run starts: hanging at their load angles.  The IK settings are the
        # app's own defaults (realtime_teleop --arm-ik-iterations/--arm-ik-residual-
        # threshold): the redundant 7 DoF chain settles into a different null-space
        # pose at 200/1e-5, which moves the measured forearm gap without failing.
        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES, ik_iterations=60,
                                    residual_threshold=1e-4, slew_m=cls.SLEW_M)
        cls.bodies = {robot["type"]: robot["body"] for robot in cls.scene.robots}

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def wrist_in_base(self, adapter, side: str):
        """Wrist position in that robot's own base frame (where the profiles live)."""
        p, cid = self.driver.p, self.driver.cid
        body = adapter.body
        world = p.getLinkState(body, adapter.ee[side][0],
                               physicsClientId=cid)[4]
        base, orientation = p.getBasePositionAndOrientation(body, physicsClientId=cid)
        rotation = np.asarray(p.getMatrixFromQuaternion(orientation),
                              dtype=np.float64).reshape(3, 3)
        return rotation.T @ (np.asarray(world, dtype=np.float64) - np.asarray(base))

    def test_a_single_call_moves_a_target_at_most_the_cap(self):
        targets = {robot: profile_for(robot).realtime_neutral("left")
                   for robot in PAPER_ROBOTS}
        before = {robot: self.wrist_in_base(self.driver.ik[robot], "left")
                  for robot in PAPER_ROBOTS}
        self.driver.apply_each("left", targets, source="base")
        for robot in PAPER_ROBOTS:
            commanded = np.asarray(self.driver.commanded[(robot, "left")])
            wanted = np.asarray(targets[robot], dtype=np.float64)
            towards = wanted - before[robot]
            with self.subTest(robot=robot):
                # The first call starts from the wrist itself and takes one capped step.
                self.assertLessEqual(float(np.linalg.norm(commanded - before[robot])),
                                     self.SLEW_M + 1e-9)
                # A step towards the working point, never past it or away from it.
                self.assertGreater(float((commanded - before[robot]) @ towards), 0.0)
                self.assertLessEqual(float(np.linalg.norm(commanded - wanted)),
                                     float(np.linalg.norm(towards)))
        self.assertGreater(self.driver.slew_limited, 0)
        self.assertEqual(self.driver.describe()["target_slew_mm"], 20.0)

    def test_the_speed_form_survives_a_slow_camera_loop(self):
        """2026-10-13：斜坡改成速率口径（mm/s），每帧按实测间隔换算。

        为什么：现场摄像头循环只有 8-12 fps，写死的 20 mm/帧 = 0.20 m/s，而录制
        （``outputs/tmp_realtime/live_long_frames.npz``，10.05 fps）里操作者手的每帧位移是
        中位 37 mm / p90 147 mm —— 斜坡帧帧生效，机器人被按 13% 的手速拖着走，正弦实测
        横向摆幅传递比只有 0.43（换成 40 mm/帧后 0.80）。数字见 docs/multi-robot-arm.md 8.8。
        """
        from teleoperation.simulation.arm_scene_driver import (
            SLEW_MAX_STEP_M,
            slew_per_frame,
        )

        # 600 mm/s 在 30 fps 下正好是旧口径的 20 mm/帧；10 fps 下按帧换算成 60 mm/帧、
        # 被天花板压到 40 mm/帧（实测拐点：再快横摆不再变大而残差变大）。
        self.assertAlmostEqual(slew_per_frame(0.6, 1.0 / 30.0) * 1000.0, 20.0, places=9)
        self.assertAlmostEqual(slew_per_frame(0.6, 1.0 / 10.0) * 1000.0, 40.0, places=9)
        self.assertAlmostEqual(slew_per_frame(0.6, 0.5) * 1000.0,
                               SLEW_MAX_STEP_M * 1000.0, places=9)
        self.assertEqual(slew_per_frame(0.0, 0.1), 0.0)     # 0 = 关掉斜坡
        self.assertEqual(slew_per_frame(0.6, 0.0), 0.0)     # 还没有帧间隔
        self.driver.slew_m_per_s = 0.6
        self.assertAlmostEqual(self.driver.update_slew(1.0 / 10.0), 0.04, places=9)
        self.assertAlmostEqual(self.driver.update_slew(1.0 / 30.0), 0.02, places=9)
        described = self.driver.describe()
        self.assertEqual(described["target_slew_mm_per_s"], 600.0)
        self.assertEqual(described["target_slew_ceiling_mm"], 40.0)
        # 回归（端到端跑 `--arm-slew-mm 20` 时抓到）：速率是 0 说明用的是**固定 mm/帧**
        # 口径，update_slew 不能把 slew_m 改写成 0（那等于悄悄关掉斜坡）。
        self.driver.slew_m_per_s = 0.0
        self.driver.slew_m = self.SLEW_M
        self.assertAlmostEqual(self.driver.update_slew(1.0 / 10.0), self.SLEW_M, places=9)
        self.assertAlmostEqual(self.driver.update_slew(0.0), self.SLEW_M, places=9)
        self.driver.slew_m_per_s = 0.0
        self.driver.slew_m = self.SLEW_M

    def cold_start(self):
        """Put every joint back at its load angle: the state a fresh app starts in.

        ``PyBulletArmIK.solve`` seeds from the body's current angles, so this is what
        makes the measurement below deterministic instead of dependent on which test
        ran first.  Clearing ``commanded`` re-seeds the ease-in from the wrist itself,
        which is what the first frame of a live run does.
        """
        for adapter in self.driver.ik.values():
            for index in adapter.indices:
                self.driver.p.resetJointState(adapter.body, index,
                                              float(adapter.hold[index]),
                                              physicsClientId=self.driver.cid)
        self.driver.commanded.clear()

    def test_the_working_point_walks_in_and_the_two_wrists_stay_apart(self):
        self.cold_start()
        wanted = {robot: {side: profile_for(robot).realtime_neutral(side)
                          for side in SIDES} for robot in PAPER_ROBOTS}
        for _ in range(60):                 # one command per frame, like the app loop
            for side in SIDES:
                self.driver.apply_each(side, {robot: wanted[robot][side]
                                              for robot in PAPER_ROBOTS}, source="base")
            self.driver.step(1)
        gaps = self.driver.forearm_gap_mm()
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            with self.subTest(robot=robot):
                actual = {}
                for side in SIDES:
                    target = np.asarray(wanted[robot][side], dtype=np.float64)
                    points = self.wrist_in_base(adapter, side)
                    actual[side] = points
                    # The documented gate is 30 mm (arm_profiles.max_residual_mm).
                    self.assertLess(float(np.linalg.norm(points - target)) * 1000.0, 30.0,
                                    f"{robot}/{side}: {points} vs {target}")
                    # "left" must stay on that robot's own +y side: the crossing check.
                    self.assertGreater(points[1] * (1.0 if side == "left" else -1.0), 0.0)
                # Hands on the centre line measured +-3 mm (6 mm apart) before the ease-in.
                self.assertGreater(abs(actual["left"][1] - actual["right"][1]), 0.06)
                # h1_2 measures 83.5 mm of forearm gap here (6.0 mm before the ease-in);
                # the curve is in E:\\cache\\tmp\\probe_slew_curve.py.
                self.assertGreater(gaps[robot], 60.0, gaps)



class FieldArmDefaultsTests(unittest.TestCase):
    """2026-10-14 field defaults: the entry point the operator runs ships the fix.

    ``PyBulletArmIK`` / ``ArmSceneDriver`` keep the historical defaults
    (``lock_others=False``, anchor key ``"shoulder"`` still reachable) so the
    ``devtools/verify_*.py`` numbers and the tests above keep matching old records;
    what the field actually launches (``realtime_teleop.py``, and through it
    ``devtools/run_realtime_arm_windows.py``) must default to the rigid anchor plus the
    arm-only solve. See docs/multi-robot-arm.md 8.13.4.
    """

    def test_realtime_cli_defaults_to_the_rigid_anchor_and_the_arm_only_solve(self):
        from teleoperation.simulation import arm_ik
        from teleoperation.simulation.realtime_teleop import build_parser

        args = build_parser().parse_args([])
        self.assertEqual(args.arm_anchor, "upper")
        self.assertEqual(args.arm_ik_scope, "arm")
        self.assertEqual(args.arm_elbow_recovery_margin_deg,
                         arm_ik.ELBOW_RECOVERY_MARGIN_DEG)
        self.assertEqual(args.arm_elbow_recovery_frames,
                         arm_ik.ELBOW_RECOVERY_COOLDOWN_FRAMES)
        self.assertGreater(args.arm_elbow_recovery_deg, 0.0)

    def test_both_switches_still_reach_the_historical_behaviour(self):
        from teleoperation.simulation.realtime_teleop import build_parser

        args = build_parser().parse_args(["--arm-ik-scope", "body",
                                          "--arm-anchor", "shoulder",
                                          "--arm-elbow-recovery-margin-deg", "0",
                                          "--arm-elbow-recovery-frames", "0"])
        self.assertEqual(args.arm_ik_scope, "body")
        self.assertEqual(args.arm_anchor, "shoulder")
        self.assertEqual(args.arm_elbow_recovery_margin_deg, 0.0)
        self.assertEqual(args.arm_elbow_recovery_frames, 0)

    def test_rest_poses_live_is_reachable_from_the_field_entry(self):
        """``--arm-rest-poses live``: 入口要能把零空间参考换成「手臂现在的位置」。

        2026-10-14 的现场默认仍是 ``current``（加载姿势），因为它同时是历史行为的口径；
        换口径要显式给旗子，报告里的 ``ik.rest_poses`` 会记下用的是哪一种。
        """
        from teleoperation.simulation.realtime_teleop import build_parser

        self.assertEqual(build_parser().parse_args([]).arm_rest_poses, "current")
        self.assertEqual(build_parser().parse_args(
            ["--arm-rest-poses", "live"]).arm_rest_poses, "live")

    def test_elbow_follow_is_off_by_default_and_reachable_from_the_field_entry(self):
        """``--arm-elbow-follow operator``: 沿用「默认逐字不变，换口径显式给旗子」的约定。

        上一轮量清了「肘不跟手」的机制（§8.16``restPoses`` 是代价项），这一档就是把参考换成
        操作者自己的肘弯；但现场默认仍是 ``off``，A/B 靠这一条旗子，报告里
        ``arm.robots[*].elbow_posture`` 会记下量到的肘关节与斜率。
        """
        from teleoperation.simulation.realtime_teleop import build_parser

        self.assertEqual(build_parser().parse_args([]).arm_elbow_follow, "off")
        self.assertEqual(build_parser().parse_args(
            ["--arm-elbow-follow", "operator"]).arm_elbow_follow, "operator")

    def test_ik_mode_override_defaults_to_the_profile_table(self):
        """``--arm-ik-mode``: 默认 ``profile``（逐字不变），``pose`` 才覆盖。

        ``position`` 口径下姿态那一遍根本不跑，所以 g1 / gr1_t2 的腕从来不转（2026-11-16
        实测：45 度拧腕时腕关节变化 0.05 度）。``--arm-ik-mode pose`` 是 A/B 用的旗子，
        实测数字见 ``devtools/probe_wrist_twist.py --ik-mode pose`` 与 §8.19；
        profile 表本身不动（``test_ik_mode_is_driven_by_the_robot_not_by_the_caller`` 仍成立）。
        """
        from teleoperation.simulation.realtime_teleop import build_parser

        self.assertEqual(build_parser().parse_args([]).arm_ik_mode, "profile")
        self.assertEqual(build_parser().parse_args(
            ["--arm-ik-mode", "pose"]).arm_ik_mode, "pose")
        self.assertEqual(build_parser().parse_args(
            ["--arm-ik-mode", "position"]).arm_ik_mode, "position")


@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class LiveRestPosesTests(unittest.TestCase):
    """``rest_poses="live"``: 零空间项不许把解从「精确可达」的目标上拽走。

    2026-10-14：现场「大臂抬不起来 / GR1-T2 前臂反」的根因就是这个 ``restPoses``。加载姿势
    （直臂下垂）不只是起点，它还在代价函数里，于是每一帧都在把解往加载姿势拉。这里拿一对
    **精确可达**的目标量它：腕 + 肘直接用机器人自己的 FK 点，解对了就该一动不动。

    数字与 ``devtools/probe_arm_segment_rigidity.py`` 的 ``ik_frame_test`` 一致（六个机位
    两侧）：``current`` 残差 6.6-140.1 mm、手臂被拽动 1.6-35.0 度；``live`` 残差 0.0 mm
    （一个贴着限位的机位 0.4-0.5 mm）、拽动 0.00 度。现场报告里的同一签名是
    ``elbow_task_mm`` 中位 28-234 mm 而腕残差只有 13-29 mm（命令的肘位根本没兑现）。
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=("right",), gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=("right",), robots=PAPER_ROBOTS)
        cls.driver.step(5)

    def seed_pose(self, adapter, side, elbow_deg=60.0):
        """一个**离开加载姿势**的手臂姿势：加载角 + 肘关节折 60 度。

        为什么必须先挪开：实验室里「加载姿势」和「当前姿势」恰好重合，而现场每一帧的当前
        姿势都是跟着操作者跑出来的姿势 —— 这个 bug 只在实机才暴露，就是因为这个重合。
        """
        import math

        angles = {int(index): float(adapter.hold[int(index)])
                  for index in adapter.indices}
        for index, name in adapter.arm[side]:
            if "elbow" not in name.lower():
                continue
            position = adapter.position_of[int(index)]
            low = float(adapter.limits["lower"][position]) + math.radians(5.0)
            high = float(adapter.limits["upper"][position]) - math.radians(5.0)
            # 别把种子放到限位上/外：IK 无法停在限位外，那样残差就不是参考项的锅了
            # （g1 的肘行程最小，60 度这一下必须先夹进限位）。
            angles[int(index)] = min(max(angles[int(index)] + math.radians(elbow_deg),
                                         low), high)
        return angles

    def residual_mm(self, adapter, side, angles, rest_poses):
        """站到 ``angles`` 这个姿势上，解一次「目标 = 自己 FK」，返回腕 / 肘残差（mm）。"""
        import numpy as np

        for index, angle in angles.items():
            self.driver.p.resetJointState(adapter.body, index, float(angle),
                                          physicsClientId=self.driver.cid)
        adapter.rest_poses = rest_poses
        points = adapter.arm_points(side)
        wrist = np.asarray(points["wrist"], dtype=np.float64)
        elbow = np.asarray(points["elbow"], dtype=np.float64)
        adapter.solve(side, tuple(wrist), source="world", elbow=tuple(elbow),
                      elbow_pass="last")
        after = adapter.arm_points(side)
        return {name: float(np.linalg.norm(
            np.asarray(after[name], dtype=np.float64) - target)) * 1000.0
            for name, target in (("wrist", wrist), ("elbow", elbow))}

    def test_live_keeps_an_exactly_reachable_target_and_the_load_pose_does_not(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            seed = self.seed_pose(adapter, "right")
            live = self.residual_mm(adapter, "right", seed, "live")
            load = self.residual_mm(adapter, "right", seed, "current")
            with self.subTest(robot=robot):
                for name in ("wrist", "elbow"):
                    # 现场那台贴着限位的机位实测 0.5 mm，所以判据留到 1 mm。
                    self.assertLessEqual(live[name], 1.0, (robot, name, live))
                # 同一对目标，换加载姿势当参考就被拉走（六个机位实测 6.6-140.1 mm）。
                self.assertGreater(max(load.values()), max(live.values()) + 1.0,
                                   (robot, load, live))

    def test_live_is_accepted_and_a_typo_still_fails(self):
        from teleoperation.simulation.arm_ik import PyBulletArmIK

        adapter = self.driver.ik[PAPER_ROBOTS[0]]
        adapter.rest_poses = "live"
        self.assertEqual(adapter.describe()["rest_poses"], "live")
        with self.assertRaises(ValueError):
            PyBulletArmIK(adapter.body, self.driver.cid, adapter.robot_type,
                          sides=("right",), rest_poses="lively")


@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class ElbowPostureTests(unittest.TestCase):
    """「肘跟手」（``--arm-elbow-follow operator``）：零空间参考跟着操作者的肘弯走。

    2026-10-14 §8.16 已经把机制量清了：``restPoses`` 是**代价项**不是起点 —— 拿加载姿势当
    参考，一对精确可达的腕 + 肘目标会被解偏 6.6-140.1 mm（现场报告里 ``elbow_task_mm`` 中位
    28-234 mm 而腕残差只有 12-24 mm，正是「肘不跟手」）。这里把参考换成操作者**这一帧的肘弯**
    （绝对角，180 = 伸直）：肘处的夹角对肘关节是 1:1 的，但三台的正方向不一样（gr1_t2 实测
    **-0.9992**、g1 +0.998、h1_2 贴着伸直那一侧只有 0.711），而且加载姿势下各自的夹角也不同
    （g1 172.9 / gr1_t2 111.2 / h1_2 155.2 度），所以关节名、斜率与基准都是加载时实测的。

    本机实测（``tmp_ik_frame/micro_elbow.py``）：把参考推 -20 度时 g1 的夹角走 -20.02 度、
    gr1_t2 **-20.00**、h1_2 -23.4（0.711 那段弦的非线性）；推 +1000 度一律封顶在「离伸直的
    余量」上：g1 只拿到 +6.37（不封顶会越过 180 折返成 -26.2 度，那就变成跟位置任务对着干）。
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES)
        cls.driver.step(5)

    def reset_to_hold(self):
        """所有测量都从加载姿势出发：与 ``_measure_elbow_posture`` 量斜率时同一个基准。"""
        for adapter in self.driver.ik.values():
            for index in adapter.indices:
                self.scene.p.resetJointState(adapter.body, index,
                                             float(adapter.hold[index]),
                                             physicsClientId=self.driver.cid)

    def bend_deg(self, adapter, side):
        return float(adapter._bend_deg(side))

    def bend_with(self, adapter, side, posture):
        """站到 ``posture`` 上量一次夹角，量完把关节原样放回去。"""
        restore = {}
        for name, value in posture.items():
            index = adapter.index_of[name]
            restore[index] = float(self.scene.p.getJointState(
                adapter.body, index, physicsClientId=self.driver.cid)[0])
            self.scene.p.resetJointState(adapter.body, index, float(value),
                                         physicsClientId=self.driver.cid)
        after = self.bend_deg(adapter, side)
        for index, value in restore.items():
            self.scene.p.resetJointState(adapter.body, index, value,
                                         physicsClientId=self.driver.cid)
        return after

    def test_every_side_names_its_own_elbow_joint_and_measures_the_slope(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                name, slope, bend = adapter.elbow_posture[side]
                with self.subTest(robot=robot, side=side):
                    self.assertIn("elbow", name.lower())
                    self.assertIn(name, [joint for _index, joint in adapter.arm[side]])
                    # 三台正方向不一样（gr1_t2 实测 -0.9992），所以只断言「量到了」。
                    self.assertGreaterEqual(abs(slope), 0.2)
                    self.assertGreater(bend, 0.0)
                    # 报告里要看得见：量到的是哪个关节、斜率多少。
                    described = adapter.describe()["elbow_posture"][side]
                    self.assertEqual(described["joint"], name)
                    self.assertAlmostEqual(described["bend_slope"], round(slope, 3))

    def test_the_load_bend_is_the_historical_reference_and_a_folded_bend_folds(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                self.reset_to_hold()
                name, _slope, bend_at_hold = adapter.elbow_posture[side]
                hold = float(adapter.hold[adapter.index_of[name]])
                flat = adapter.posture_from_bend(side, bend_at_hold)
                with self.subTest(robot=robot, side=side, case="load bend"):
                    self.assertEqual(list(flat), [name])
                    self.assertAlmostEqual(flat[name], hold, places=9)
                    self.assertAlmostEqual(self.bend_with(adapter, side, flat),
                                           self.bend_deg(adapter, side), places=6)
                with self.subTest(robot=robot, side=side, case="fold 20"):
                    before = self.bend_deg(adapter, side)
                    achieved = self.bend_with(
                        adapter, side,
                        adapter.posture_from_bend(side, bend_at_hold - 20.0)) - before
                    # 方向必须对（现场那一件事就是方向）；幅度按实测给区间：g1 / gr1_t2 是
                    # 1:1（-20.02 / -20.00，判据 3 度），h1_2 是 -23.4（那段 0.711 的弦）。
                    self.assertLess(achieved, -10.0, (robot, side, achieved))
                    self.assertGreater(achieved, -35.0, (robot, side, achieved))
                    if robot != "h1_2":     # h1_2 的肘贴在伸直那一侧，斜率只有 0.711
                        self.assertAlmostEqual(achieved, -20.0, delta=3.0,
                                               msg=(robot, side, achieved))

    def test_the_reference_never_asks_to_go_past_straight(self):
        """夹角在伸直处会折返（acos）：参考不许把肘推过那一侧。

        g1 加载姿势离伸直只有 7 度：不封顶时「把肘弯推到 1000 度」会给出 -26.2 度（越过 180
        之后折返），那正是 §8.16「零空间项跟位置任务对着干」的老毛病。封顶后只在余量内变化。
        """
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                self.reset_to_hold()
                _name, _slope, bend = adapter.elbow_posture[side]
                before = self.bend_deg(adapter, side)
                achieved = self.bend_with(
                    adapter, side, adapter.posture_from_bend(side, 1000.0)) - before
                with self.subTest(robot=robot, side=side):
                    self.assertLessEqual(achieved, max(0.0, 180.0 - bend) + 1.0,
                                         (robot, side, achieved))
                    # 负值只允许 h1_2 那种「封顶处刚好越过峰值 1 度」的量级。
                    self.assertGreaterEqual(achieved, -2.0, (robot, side, achieved))

    def test_apply_each_hands_the_reference_to_the_adapter_and_reports_it(self):
        """接线：司机把这一帧的参考交给 ``solve``，报告里留着（不给这一项 = 历史行为）。

        用的是**同一个**操作者数（现场那条录制里操作者的中性肘弯就在 138.9 度，§8.17），三台
        各自换算成自己的关节角与参考角 —— 这正是把绝对角、而不是「相对你中性的增量」交给司机
        的原因（各自加载姿势下的夹角不同，见各台的 ``elbow_posture``）。
        """
        self.reset_to_hold()
        share = 138.9
        targets = {robot: adapter.arm_points("right")["wrist"]
                   for robot, adapter in self.driver.ik.items()}
        report = self.driver.apply_each("right", targets, source="world",
                                        elbow_bend_deg=share)
        for robot, adapter in self.driver.ik.items():
            name = adapter.elbow_posture["right"][0]
            expected = adapter.posture_from_bend("right", share)[name]
            with self.subTest(robot=robot):
                self.assertEqual(list(report[robot]["posture"]), [name])
                self.assertAlmostEqual(report[robot]["posture"][name], expected, places=5)
                self.assertAlmostEqual(adapter.last_posture["right"][name], expected,
                                       places=5)
        off = self.driver.apply_each("right", targets, source="world")
        for robot in self.driver.ik:
            with self.subTest(robot=robot, case="off"):
                self.assertEqual(off[robot]["posture"], {})
                self.assertEqual(self.driver.ik[robot].last_posture["right"], {})


@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class RigidShoulderAnchorTests(unittest.TestCase):
    """The shoulder end of the upper arm must be rigid to the elbow (8.13.2).

    ``arm_points()["shoulder"]`` is a name match (the first link whose name contains
    "shoulder"): on h1_2 / g1 that is the pitch link, on gr1_t2 the upper-arm pitch link.
    Turning the arm's roll joint moves it 48.5-101.7 mm across the six sides, so a recipe
    built on it ("shoulder + L_u * direction") asks for an elbow target off the arm's
    reachable shell -- the GR1-T2 reversed-forearm root cause. The parent link of the
    elbow joint is rigid instead: 0.00 mm.
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=("right",), gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=("right",))
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    @staticmethod
    def _span(points, end, start):
        """Distance (m) between two ``arm_points()`` entries."""
        return float(np.linalg.norm(np.asarray(points[end], dtype=np.float64)
                                    - np.asarray(points[start], dtype=np.float64)))

    def test_default_anchor_key_is_upper_and_bad_keys_are_rejected(self):
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        self.assertEqual(self.driver.shoulder_anchor_key, "upper")
        with self.assertRaisesRegex(ValueError, "shoulder_anchor_key"):
            ArmSceneDriver(self.scene, sides=("right",), shoulder_anchor_key="elbow")

    def test_parent_link_anchor_is_rigid_while_the_name_match_drifts(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            roll = next(index for index, name in adapter.arm["right"]
                        if "roll" in name.lower()
                        and ("shoulder" in name.lower() or "upper_arm" in name.lower()))
            with self.subTest(robot=robot):
                start = float(pybullet.getJointState(adapter.body, roll,
                                                     physicsClientId=adapter.cid)[0])
                before = adapter.arm_points("right")
                rigid_before = self._span(before, "elbow", "upper")
                named_before = self._span(before, "elbow", "shoulder")
                # 1.4 rad = 80 deg of roll: measured drift 39-81 mm, see 8.13.2.
                pybullet.resetJointState(adapter.body, roll, start + 1.4,
                                         physicsClientId=adapter.cid)
                after = adapter.arm_points("right")
                # The rigid span may not move at all (measured 0.00 mm; 0.01 mm allowed).
                self.assertAlmostEqual(self._span(after, "elbow", "upper"),
                                       rigid_before, delta=1e-5)
                # The name-matched one does move: that is the whole bug.
                self.assertGreater(abs(self._span(after, "elbow", "shoulder")
                                       - named_before), 0.02)
                pybullet.resetJointState(adapter.body, roll, start,
                                         physicsClientId=adapter.cid)


class ElbowPoseSideTests(unittest.TestCase):
    """加载姿势下肘弯到哪一侧：GR1-T2 的肘关节正方向与另两台相反，姿势要对 0 取反。

    2026-11-09 现场「GR1-T2 的肘关节角度是反的」：队友的 ``ARM_NEUTRAL`` 按**关节名**把肘拧到
    +1.2 rad，h1_2 与 gr1_t2 的名字一样（``*_elbow_pitch_joint``），但 gr1_t2 这个关节的正方向
    是伸直方向（斜率 -0.999）。于是同一个数在它身上把前臂甩到背后：

        加载姿势（基座系，左）   前臂方向 x   肘相对肩-腕连线 x   弯角
        h1_2                    +0.555       -0.527            155.2 度
        g1                      +0.565       -0.845            172.9 度
        gr1_t2（改前）           -0.791       +0.904            111.7 度
        gr1_t2（改后）           +0.984       -0.545            112.0 度

    加载姿势又是 ``restPoses`` 的参考，所以这一反每帧都在把肘往反侧拽 —— 不只是看着不对。
    ``PyBulletArmIK._level_elbow_pose`` 把这一类关节对 0（= 伸直）取反：弯角不变、只换一侧。
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES)
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def forearm_in_base(self, adapter, side):
        """前臂方向（肘 -> 腕）在基座系里的单位向量（走公开的 ``to_base``）。"""
        points = adapter.arm_points(side)
        elbow = np.asarray(adapter.to_base(points["elbow"]), dtype=np.float64)
        wrist = np.asarray(adapter.to_base(points["wrist"]), dtype=np.float64)
        vector = wrist - elbow
        return vector / float(np.linalg.norm(vector))

    def elbow_offset_in_base(self, adapter, side):
        """肘相对「肩 -> 腕」连线的偏移（基座系，单位向量）。"""
        points = adapter.arm_points(side)
        shoulder = np.asarray(adapter.to_base(points["upper"]), dtype=np.float64)
        elbow = np.asarray(adapter.to_base(points["elbow"]), dtype=np.float64)
        wrist = np.asarray(adapter.to_base(points["wrist"]), dtype=np.float64)
        line = wrist - shoulder
        line = line / float(np.linalg.norm(line))
        offset = elbow - shoulder
        offset = offset - float(np.dot(offset, line)) * line
        return offset / float(np.linalg.norm(offset))

    def test_every_elbow_loads_bending_towards_the_front(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                fore = self.forearm_in_base(adapter, side)
                offset = self.elbow_offset_in_base(adapter, side)
                with self.subTest(robot=robot, side=side):
                    # 三台都应当「前臂朝前」（+x）——改前 gr1_t2 是 -0.79。
                    self.assertGreater(fore[0], 0.3,
                                       f"{robot}/{side} forearm points backwards: {fore}")
                    # 肘落在肩-腕连线的**后**方（人的肘就是这样）：改前 gr1_t2 是 +0.90。
                    self.assertLess(offset[0], -0.1,
                                    f"{robot}/{side} elbow sits in front of the "
                                    "shoulder-wrist line")

    def test_only_the_reversed_joint_is_negated(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                fix = adapter.elbow_pose_fix[side]
                with self.subTest(robot=robot, side=side):
                    if robot != "gr1_t2":
                        # 斜率 > 0 的机器人一个数都不碰（报告里也不出现）。
                        self.assertIsNone(fix)
                        self.assertNotIn(side, adapter.describe()["elbow_pose_fix"])
                        continue
                    self.assertIsNotNone(fix)
                    self.assertTrue(fix["applied"], fix)
                    self.assertLess(fix["bend_slope"], 0.0)   # 摆正之前量到的斜率
                    self.assertAlmostEqual(fix["before_rad"], 1.2, places=3)
                    self.assertAlmostEqual(fix["after_rad"], -1.2, places=3)
                    self.assertLess(fix["forearm_x_base_before"], 0.0)
                    self.assertGreater(fix["forearm_x_base_after"], 0.5)
                    # 报告里看得见：``describe()`` 只列真正动过的侧。
                    described = adapter.describe()["elbow_pose_fix"]
                    self.assertEqual(described[side]["after_rad"], fix["after_rad"])

    def test_negating_keeps_the_bend_and_respects_the_joint_limits(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            for side in SIDES:
                fix = adapter.elbow_pose_fix[side]
                name, _slope, bend = adapter.elbow_posture[side]
                index = adapter.index_of[name]
                info = pybullet.getJointInfo(adapter.body, index,
                                             physicsClientId=adapter.cid)
                low, high = float(info[8]), float(info[9])
                angle = float(pybullet.getJointState(adapter.body, index,
                                                     physicsClientId=adapter.cid)[0])
                with self.subTest(robot=robot, side=side):
                    self.assertGreaterEqual(angle, low - 1e-9)
                    self.assertLessEqual(angle, high + 1e-9)
                    # 加载姿势下的弯角仍是那个量级（改前 111.7 / 改后 112.0）。
                    self.assertGreater(bend, 60.0)
                    self.assertLess(bend, 180.0)
                    if fix is not None and fix["applied"]:
                        # 「同一个弯角、另一侧」：差 0.3 度（判据 5 度）。
                        self.assertLessEqual(abs(fix["after_bend_deg"]
                                                 - fix["before_bend_deg"]), 5.0)

    def test_a_second_adapter_leaves_the_leveled_pose_alone(self):
        """幂等：再构造一次 adapter 不会把肘翻回反面（触发器必须还看「前臂朝哪」）。"""
        from teleoperation.simulation.arm_ik import PyBulletArmIK

        for robot in PAPER_ROBOTS:
            first = self.driver.ik[robot]
            name = first.elbow_posture["left"][0]
            index = first.index_of[name]
            before = float(pybullet.getJointState(first.body, index,
                                                  physicsClientId=first.cid)[0])
            again = PyBulletArmIK(first.body, first.cid, robot, sides=SIDES)
            after = float(pybullet.getJointState(again.body, index,
                                                physicsClientId=again.cid)[0])
            with self.subTest(robot=robot):
                for side in SIDES:
                    self.assertIsNone(again.elbow_pose_fix[side])
                # 姿势一个 rad 都没动（``_measure_elbow_posture`` 的探针原样恢复）。
                self.assertAlmostEqual(after, before, places=6)
                self.assertGreater(self.forearm_in_base(again, "left")[0], 0.3)



@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class OrientationScopeTests(unittest.TestCase):
    """``orientation_scope``：转手腕只该转腕，不该抬手、不该摆肘（2026-11-16 现场）。

    现场：掌面基修好之后 ``--arm-orientation on`` 第一次真的把腕的朝向送进 IK，一拧手腕，
    机器人的**大臂和小臂跟着抬/摆**；而同一份代码 ``--arm-orientation off`` 时臂形是好的。
    机制（docs/multi-robot-arm.md 8.18）：pose 口径的第二遍 ``calculateInverseKinematics``
    会把朝向误差摊到 7 个自由度上，腕装不满时肩/肘替它分担。

    这里量的是**纯运动学**（只写关节、读 FK，不走物理），所以数字只反映求解器：同一起点、
    同一位置目标，只把朝向从「中性」换成绕 x 轴 45 度 ——

        scope=wrist   肩/肘关节变化 0.0000 度（抄回位置解），腕关节 126.63 / 16.88 度
        scope=arm     肩/肘关节变化 37.31 / 5.87 度（左/右，都是 ``elbow_pitch`` 最大）

    也就是说现场那句话在数字上就是这个开关。端到端那一版（含物理）见
    ``devtools/probe_wrist_twist.py``：肩+肘最大变化 129.22 -> 0.09 度。
    """

    #: 判据留足余量：腕只是「动了」，肩/肘只是「没动」。
    WRIST_MOVED_DEG = 5.0
    PROXIMAL_MOVED_DEG = 3.0
    TWIST_DEG = 45.0
    AXIS = (1.0, 0.0, 0.0)
    IDENTITY = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES)
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def reset_to_load_pose(self, adapter, side):
        """每次都从同一个起点解：两次求解之间只允许「目标朝向」不同。"""
        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(adapter.body, index, float(adapter.hold[index]),
                                      physicsClientId=adapter.cid)

    def solve_pose(self, adapter, side, orientation, scope):
        adapter.orientation_scope = scope
        target = tuple(float(value)
                       for value in profile_for(adapter.robot_type).realtime_neutral(side))
        return adapter.solve(side, target, source="base", orientation=orientation,
                             orientation_frame="neutral")

    def test_a_wrist_twist_moves_only_the_wrist_joints(self):
        adapter = self.driver.ik["h1_2"]
        twist = adapter.p.getQuaternionFromAxisAngle(self.AXIS,
                                                     math.radians(self.TWIST_DEG))
        for side in SIDES:
            wrist = [name for _index, name in adapter.wrist[side]]
            proximal = [name for _index, name in adapter.arm[side] if name not in wrist]
            self.assertTrue(wrist and proximal, side)
            self.reset_to_load_pose(adapter, side)
            rest = self.solve_pose(adapter, side, self.IDENTITY, "wrist")
            self.reset_to_load_pose(adapter, side)
            held = self.solve_pose(adapter, side, twist, "wrist")
            self.reset_to_load_pose(adapter, side)
            historic = self.solve_pose(adapter, side, twist, "arm")
            with self.subTest(side=side):
                # 肩/肘一个都没动：抄回位置解，实测 0.0000 度。
                for name in proximal:
                    self.assertAlmostEqual(held[name], rest[name], places=6,
                                           msg=f"{side}/{name} moved under scope=wrist")
                # 腕确实转了（实测 126.63 / 16.88 度）。
                self.assertGreater(
                    max(abs(held[name] - rest[name]) for name in wrist),
                    math.radians(self.WRIST_MOVED_DEG), side)
                # 历史口径把同一个朝向摊给整条臂（实测 37.31 / 5.87 度）：现场看到的就是它。
                self.assertGreater(
                    max(abs(historic[name] - rest[name]) for name in proximal),
                    math.radians(self.PROXIMAL_MOVED_DEG), side)

    def test_the_wrist_set_is_measured_instead_of_name_matched(self):
        adapter = self.driver.ik["h1_2"]
        # h1_2 的旋前关节叫 ``elbow_roll``（名字里没有 wrist），必须靠 FK 实测收进来。
        self.assertEqual(adapter.orientation_joints("left"),
                         ["left_elbow_roll_joint", "left_wrist_pitch_joint",
                          "left_wrist_yaw_joint"])
        self.assertEqual(adapter.orientation_joints("right"),
                         ["right_elbow_roll_joint", "right_wrist_pitch_joint",
                          "right_wrist_yaw_joint"])
        # 摆关节一个都不许进来。
        for side in SIDES:
            for name in adapter.orientation_joints(side):
                self.assertNotIn("shoulder", name)
                self.assertNotIn("elbow_pitch", name)
        described = adapter.describe()
        self.assertEqual(described["orientation_scope"], "wrist")
        self.assertEqual(described["orientation_joints"]["left"],
                         adapter.orientation_joints("left"))

    def test_the_pins_cover_exactly_the_joints_that_must_not_move(self):
        """``_orientation_arguments`` 钉肩/肘、``_elbow_arguments`` 钉腕（各留 1e-6 的缝）。"""
        adapter = self.driver.ik["h1_2"]
        adapter.orientation_scope = "wrist"
        arguments = {"lowerLimits": list(adapter.limits["lower"]),
                     "upperLimits": list(adapter.limits["upper"]),
                     "jointRanges": list(adapter.limits["range"]),
                     "restPoses": adapter._rest_poses(None)}
        angles = [float(adapter.p.getJointState(adapter.body, index,
                                                physicsClientId=adapter.cid)[0])
                  for index in adapter.indices]
        for side in SIDES:
            wrist = {adapter.position_of[index] for index, _name in adapter.wrist[side]}
            proximal = {adapter.position_of[index]
                        for index, _name in adapter.arm[side]} - wrist
            for label, narrowed, expected in (
                    ("orientation", adapter._orientation_arguments(side, arguments, angles),
                     proximal),
                    ("elbow", adapter._elbow_arguments(side, arguments, angles), wrist)):
                pinned = {position for position, (low, high)
                          in enumerate(zip(narrowed["lowerLimits"],
                                           narrowed["upperLimits"]))
                          if abs((float(high) - float(low)) - 2e-6) < 1e-9}
                with self.subTest(side=side, pass_=label):
                    self.assertEqual(pinned, expected)
                    for position in pinned:
                        self.assertAlmostEqual(float(narrowed["lowerLimits"][position]),
                                               angles[position] - 1e-6, places=9)
                    # 没被钉的那些必须原样带走（否则等于偷偷改了别的关节的限位）。
                    for position, (low, high) in enumerate(zip(arguments["lowerLimits"],
                                                               arguments["upperLimits"])):
                        if position in pinned:
                            continue
                        self.assertEqual(float(narrowed["lowerLimits"][position]), float(low))
                        self.assertEqual(float(narrowed["upperLimits"][position]), float(high))

    def test_the_scope_name_is_validated_and_lands_in_the_report(self):
        from teleoperation.simulation.arm_ik import PyBulletArmIK
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        adapter = self.driver.ik["h1_2"]
        self.assertEqual(adapter.describe()["orientation_scope"], "wrist")
        with self.assertRaises(ValueError):
            PyBulletArmIK(adapter.body, adapter.cid, "h1_2", sides=SIDES,
                          orientation_scope="wristy")
        # 驱动层在碰场景之前就校验（同一台 body 上再建一个驱动会撞 hold 记账，所以只测拒绝）。
        with self.assertRaises(ValueError):
            ArmSceneDriver(self.scene, sides=SIDES, orientation_scope="wristy")
        historic = PyBulletArmIK(adapter.body, adapter.cid, "h1_2", sides=SIDES,
                                orientation_scope="arm")
        self.assertEqual(historic.describe()["orientation_scope"], "arm")
        # 位置口径的机器人照样有腕关节名，但那一遍根本不解朝向 —— 抄回这一步对它们必须是空操作。
        zeros = [0.0] * len(adapter.indices)
        for robot in ("gr1_t2", "g1"):
            positional = self.driver.ik[robot]
            self.assertEqual(positional.ik_mode, "position", robot)
            self.assertEqual(positional._hold("left", zeros, [1.0] * len(zeros),
                                             positional._wrist_ids("left")), zeros, robot)



@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class HandBaseOrientationTests(unittest.TestCase):
    """Target the visible native hand frame instead of the wrist-link frame.

    h1_2 mounts the hand onto the wrist through a fixed 90-degree rotation; g1 and
    gr1_t2 also have their own palm-axis conventions. Targeting the wrist link thus
    leaves the visible palm vertical when the operator palm is horizontal. These
    tests use the measured native finger/thumb/palm axes and the fixed mount.
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(
            cls.scene, sides=SIDES, ik_mode="pose", orientation_scope="wrist",
            ik_solver="paper")
        cls.driver.step(3)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    @staticmethod
    def _unit(vector):
        vector = np.asarray(vector, dtype=np.float64)
        return vector / float(np.linalg.norm(vector))

    @staticmethod
    def _angle(first, second):
        return math.degrees(math.acos(float(np.clip(
            np.asarray(first) @ np.asarray(second), -1.0, 1.0))))

    def reset_to_load_pose(self, adapter, side):
        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(
                adapter.body, index, float(adapter.hold[index]),
                physicsClientId=adapter.cid)
        getattr(adapter, "_paper_ik_cache", {}).pop(side, None)

    def desired_frame(self, adapter, side):
        """x along the robot forearm and z as horizontal/vertical as the base allows."""
        points = {name: adapter.to_base(point)
                  for name, point in adapter.arm_points(side).items()}
        x_axis = self._unit(np.asarray(points["wrist"]) - np.asarray(points["elbow"]))
        source = np.array([0.0, 0.0, 1.0])
        if abs(float(source @ x_axis)) > 0.9:
            source = np.array([1.0, 0.0, 0.0])
        z_axis = self._unit(source - float(source @ x_axis) * x_axis)
        y_axis = np.cross(z_axis, x_axis)
        return np.column_stack([x_axis, y_axis, z_axis]), points["wrist"]

    def test_each_native_hand_trips_back_to_its_current_wrist_pose(self):
        for robot, adapter in self.driver.ik.items():
            for side in SIDES:
                frame = adapter.hand_geometry_base(side)
                self.assertIsNotNone(frame, f"{robot}/{side}")
                target = adapter.hand_target_orientation(side, frame)
                current = adapter.measure(side)[1]
                difference = adapter.p.getDifferenceQuaternion(
                    current, target, physicsClientId=adapter.cid)
                error = math.degrees(2.0 * math.acos(
                    min(1.0, abs(float(difference[3])))))
                with self.subTest(robot=robot, side=side):
                    self.assertLess(error, 0.1)

    def test_palm_mount_is_independent_of_the_task_specific_finger_pose(self):
        """Scene settling must not change the measured operator-to-palm axes."""
        import pybullet as p
        from teleoperation.simulation.arm_ik import PyBulletArmIK
        from teleoperation.robots.hand_spec import load_hand_spec

        adapter = self.driver.ik["h1_2"]
        baseline = adapter.hand_frame_local["right"].copy()
        spec = load_hand_spec("h1_2", "right")
        values = spec.q_reference.copy()
        span = spec.bounds[:, 1] - spec.bounds[:, 0]
        values += 0.45 * span
        joints = spec.expand(values)
        saved = {}
        try:
            for name, value in joints.items():
                index = adapter.index_of.get(name)
                if index is None:
                    continue
                state = p.getJointState(
                    adapter.body, index, physicsClientId=adapter.cid)
                saved[index] = (float(state[0]), float(state[1]))
                p.resetJointState(
                    adapter.body, index, float(value),
                    physicsClientId=adapter.cid)
            rebuilt = PyBulletArmIK(
                adapter.body, adapter.cid, robot_type="h1_2",
                sides=("right",), rest_poses="current", ik_mode="pose",
                orientation_scope="wrist", ik_solver="paper")
            np.testing.assert_allclose(
                rebuilt.hand_frame_local["right"], baseline, atol=1e-6)
        finally:
            for index, (position, velocity) in saved.items():
                p.resetJointState(
                    adapter.body, index, position, velocity,
                    physicsClientId=adapter.cid)

    def test_the_hand_follows_the_forearm_direction(self):
        """Straight raised arm: native finger direction must follow the forearm."""
        for robot, adapter in self.driver.ik.items():
            for side in SIDES:
                desired, wrist = self.desired_frame(adapter, side)
                self.reset_to_load_pose(adapter, side)
                target = adapter.hand_target_orientation(side, desired)
                adapter.solve(side, wrist, source="base", orientation=target,
                              orientation_frame="absolute")
                achieved = adapter.hand_geometry_base(side)
                with self.subTest(robot=robot, side=side):
                    self.assertLess(self._angle(desired[:, 0], achieved[:, 0]),
                                    12.0)

    def test_the_target_palm_normal_is_reached_unless_the_wrist_is_at_its_stop(self):
        for robot, adapter in self.driver.ik.items():
            for side in SIDES:
                desired, wrist = self.desired_frame(adapter, side)
                self.reset_to_load_pose(adapter, side)
                target = adapter.hand_target_orientation(side, desired)
                adapter.solve(side, wrist, source="base", orientation=target,
                              orientation_frame="absolute")
                achieved = adapter.hand_geometry_base(side)
                normal_error = self._angle(desired[:, 2], achieved[:, 2])
                at_limit = any(cell["at_limit"]
                               for cell in adapter.wrist_usage(side).values())
                with self.subTest(robot=robot, side=side):
                    if at_limit:
                        self.assertLess(normal_error, 75.0)
                    else:
                        self.assertLess(normal_error, 15.0)

    def test_g1_palm_frame_uses_the_mesh_axis_with_the_right_side_rolled(self):
        """g1's stored frame is ``[fingers, +Z finger-spread side, -Y palm axis]``.

        Measured geometry (``devtools/probe_hand_absolute_map.py``): the Unitree palm
        mesh is 87 x 42 x 88 mm -- thin along Y, so Y is the palm/back axis -- while
        both finger joints sit on +Z and the thumb runs out of the palm face along
        +Y right / -Y left.  ``compute_hand_frame``'s ``fingers x thumb`` therefore
        lands on the finger-spread axis, 90 degrees off the palm face.

        Y itself is the palm side (+Y right, -Y left), so column 3 must be -Y on both
        sides: on the right that is the back of the hand, on the left the palm.  That
        asymmetry is the bridge's own: its 180-degree-rolled operator frame carries the
        back on the right and the palm on the left, exactly as h1_2 / gr1_t2 measure
        ``fingers x thumb`` on their two hands.
        """
        adapter = self.driver.ik["g1"]
        for side in ("right", "left"):
            local = adapter.hand_frame_local[side]
            self.assertIsNotNone(local, side)
            with self.subTest(side=side):
                # column 3 = -Y（右手手背 / 左手掌心）
                self.assertAlmostEqual(float(local[1, 2]), -1.0, places=2)
                # column 2 = +Z（掌面内、沿指间张开轴），与第三列正交
                self.assertAlmostEqual(float(local[2, 1]), 1.0, places=2)
        # 两侧镜像 + 桥的左右不对称，合起来应得到同一个存储帧
        np.testing.assert_allclose(
            adapter.hand_frame_local["right"],
            adapter.hand_frame_local["left"], atol=0.05)

    def test_every_robot_keeps_the_operator_palm_axes_absolute(self):
        """The requested palm frame must land as-is on the visible palm.

        ``hand_target_orientation`` followed by ``hand_geometry_base`` has to be the
        identity for all three robots.  g1 is the interesting one: its ``hand_frame_local``
        carries the ``G1_PALM_FRAME`` / ``G1_PALM_FRAME_RIGHT`` permutation so that
        column 3 is the palm mesh's palm/back axis (its thumb points out of the palm
        plane, which otherwise puts the raw cross product on the finger-spread axis).
        If that permutation is applied twice -- or compensated a second time downstream
        by a neutral pair -- the visible palm comes back rolled against the operator's
        frame.
        """
        for robot, adapter in self.driver.ik.items():
            for side in SIDES:
                frame, _wrist = self.desired_frame(adapter, side)
                target = adapter.hand_target_orientation(side, frame)
                self.assertIsNotNone(target, f"{robot}/{side}")
                achieved = adapter.hand_frame_at_ee(side, target)
                with self.subTest(robot=robot, side=side):
                    np.testing.assert_allclose(
                        achieved, frame, atol=1e-9,
                        err_msg=f"{robot}/{side} does not reproduce the operator frame")

    def test_scene_driver_hands_the_operator_frame_to_every_robot_unchanged(self):
        """``ArmSceneDriver.solve_each(hand_frame=...)`` is a pass-through (no g1 remap).

        This is the path ``run_arm_quickcheck.py`` takes.  If a robot rewrote the frame
        on the way in -- as g1 did through a calibrated neutral pair -- the commanded
        palm would no longer be the operator's palm.
        """
        side = "right"
        frame, _wrist = self.desired_frame(self.driver.ik["g1"], side)
        targets = {name: tuple(float(value) for value in adapter.to_base(
            adapter.arm_points(side)["wrist"]))
            for name, adapter in self.driver.ik.items()}
        reports = self.driver.solve_each(side, targets, source="base",
                                         hand_frame=frame)
        for robot, adapter in self.driver.ik.items():
            with self.subTest(robot=robot):
                self.assertEqual("hand_base", reports[robot]["target_orientation_source"])
                np.testing.assert_allclose(
                    adapter.last_hand_frame_base[side], frame, atol=1e-9)
                achieved = adapter.hand_frame_at_ee(
                    side, adapter.last_orientation[side])
                np.testing.assert_allclose(
                    achieved, frame, atol=1e-9,
                    err_msg=f"{robot}/{side} was commanded a different palm")


class PoseModeOnEveryRobotTests(unittest.TestCase):
    """``ik_mode="pose"`` 覆盖：g1 / gr1_t2 的腕到底能不能转（2026-11-16 实测）。

    profile 表里这两台是 ``position``，于是 ``solve`` 里姿态那一遍根本不跑 —— 现场拧手腕时
    h1_2 的腕在转，另外两台的腕一动不动（实测 45 度拧腕，腕关节变化 0.05 度）。
    ``orientation_scope="wrist"`` 修好之后「谁来兑现朝向」有了答案（只让腕动、肩/肘抄回
    位置解），所以这两台也可以切进姿态口径。这里量的是**纯运动学**（只写关节、读 FK），
    45 度绕 x 拧腕、三个轴取最大：「不该动」的肩/肘 = 0，腕确实转了，

        机器人    肩/肘变化（度）   腕关节变化（度）   朝向残差（度）
        gr1_t2    0.15 / 0.17       26.55-51.11       0.0-25.9
        g1        0.02 / 0.02       26.00-64.60       0.2-0.9

    含物理那一版见 ``devtools/probe_wrist_twist.py --ik-mode pose --scope wrist``
    （12 次扭转合计，肩/肘最大 0.17 度）。
    """

    WRIST_MOVED_DEG = 5.0
    TWIST_DEG = 45.0
    AXIS = (1.0, 0.0, 0.0)
    IDENTITY = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES, ik_mode="pose")
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def reset_to_load_pose(self, adapter, side):
        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(adapter.body, index, float(adapter.hold[index]),
                                      physicsClientId=adapter.cid)

    def solve_pose(self, adapter, side, orientation):
        target = tuple(float(value)
                       for value in profile_for(adapter.robot_type).realtime_neutral(side))
        return adapter.solve(side, target, source="base", orientation=orientation,
                             orientation_frame="neutral")

    def test_the_override_turns_the_orientation_pass_on_every_robot(self):
        for robot in PAPER_ROBOTS:
            adapter = self.driver.ik[robot]
            with self.subTest(robot=robot):
                self.assertEqual(adapter.ik_mode, "pose")
                # 腕关节名是量出来的，不是猜的：这三台都测得出至少一个。
                self.assertTrue(adapter.orientation_joints("right"), robot)

    def test_a_wrist_twist_turns_the_wrist_of_the_position_only_robots(self):
        for robot in ("gr1_t2", "g1"):
            adapter = self.driver.ik[robot]
            twist = adapter.p.getQuaternionFromAxisAngle(self.AXIS,
                                                         math.radians(self.TWIST_DEG))
            for side in SIDES:
                wrist = [name for _index, name in adapter.wrist[side]]
                proximal = [name for _index, name in adapter.arm[side]
                            if name not in wrist]
                self.assertTrue(wrist and proximal, f"{robot}/{side}")
                self.reset_to_load_pose(adapter, side)
                rest = self.solve_pose(adapter, side, self.IDENTITY)
                self.reset_to_load_pose(adapter, side)
                held = self.solve_pose(adapter, side, twist)
                with self.subTest(robot=robot, side=side):
                    # 肩/肘一个都没动（``_hold`` 抄回位置解，实测 0.0000 度）。
                    for name in proximal:
                        self.assertAlmostEqual(held[name], rest[name], places=6,
                                               msg=f"{robot}/{side}/{name} moved")
                    # 腕确实转了（实测 26.00-64.60 度）。
                    self.assertGreater(
                        max(abs(held[name] - rest[name]) for name in wrist),
                        math.radians(self.WRIST_MOVED_DEG), f"{robot}/{side}")
                self.reset_to_load_pose(adapter, side)

    def test_wrist_usage_flags_a_joint_pinned_at_its_limit(self):
        """``wrist_usage``: 0..1 的行程占用率 + 「贴限位」标记（报告里用来分「物理上限」）。"""
        adapter = self.driver.ik["h1_2"]
        self.reset_to_load_pose(adapter, "left")
        usage = adapter.wrist_usage("left")
        self.assertEqual(set(usage), set(adapter.orientation_joints("left")))
        for name, cell in usage.items():
            self.assertGreaterEqual(cell["usage"], 0.0, name)
            self.assertLessEqual(cell["usage"], 1.0, name)
            self.assertFalse(cell["at_limit"], name)
        index, name = adapter.wrist["left"][0]
        position = adapter.position_of[index]
        low = float(adapter.limits["lower"][position])
        high = float(adapter.limits["upper"][position])
        for angle, expected in ((high, 1.0), (low, 0.0)):
            adapter.p.resetJointState(adapter.body, index, angle,
                                      physicsClientId=adapter.cid)
            cell = adapter.wrist_usage("left")[name]
            with self.subTest(angle=angle):
                self.assertTrue(cell["at_limit"])
                self.assertAlmostEqual(cell["usage"], expected, places=6)
        # 复位到加载角：后面的测试还要用这台机器人。
        self.reset_to_load_pose(adapter, "left")
        self.assertFalse(adapter.wrist_usage("left")[name]["at_limit"])


@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class WristJointStepTests(unittest.TestCase):
    """``max_wrist_joint_step_deg``: the orientation cap held, a single joint still jumped 200 deg.

    2026-11-16 live run, 9264 ``--wrist-trace`` rows across all three robots: ``|dori|`` max 29.98
    deg (the orientation cap did hold, not one frame over), yet a single wrist-chain joint jumped
    193-238 deg in one frame -- the wrist saturates, then the solver switches branch or hands the
    leftover error to another axis (gr1_t2 left ``wrist_roll`` pinned at its -35 deg stop in 64.0%
    of frames, the rest taken by ``wrist_yaw`` at up to 213 deg per frame; that is the on-site
    "it turns the wrong way").

    Pure kinematics here: a 90 deg twist solves to ~126 deg on one wrist joint, which must come
    out <= 20 deg with the cap.  The joint *state* is capped too (``_teleport`` writes it), because
    limiting the motor target alone leaves the rendered pose on the uncapped solution.
    """

    STEP_DEG = 20.0
    TWIST_DEG = 90.0
    AXIS = (1.0, 0.0, 0.0)

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=SIDES)
        cls.driver.step(5)

    @classmethod
    def tearDownClass(cls):
        cls.driver = None
        cls.scene.close()

    def adapter(self, robot="h1_2", step=STEP_DEG):
        adapter = self.driver.ik[robot]
        adapter.max_wrist_joint_step_deg = 0.0 if step is None else float(step)
        adapter.last_commanded.clear()
        adapter.wrist_step_clamped = 0
        return adapter

    def reset_to_load_pose(self, adapter, side):
        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(adapter.body, index, float(adapter.hold[index]),
                                      physicsClientId=adapter.cid)

    def solve_twist(self, adapter, side, twist_deg):
        target = tuple(float(value)
                       for value in profile_for(adapter.robot_type).realtime_neutral(side))
        twist = adapter.p.getQuaternionFromAxisAngle(self.AXIS, math.radians(twist_deg))
        return adapter.solve(side, target, source="base", orientation=twist,
                             orientation_frame="neutral")

    def wrist_jumps(self, adapter, side, before, after):
        return {name: abs(float(after[name]) - float(before[name]))
                for _index, name in adapter.wrist[side]}


    def test_the_cap_cuts_a_90_degree_twist_to_one_step(self):
        adapter = self.adapter("h1_2", self.STEP_DEG)
        for side in SIDES:
            self.reset_to_load_pose(adapter, side)
            adapter.last_commanded.pop(side, None)
            adapter.wrist_step_clamped = 0
            rest = self.solve_twist(adapter, side, 0.0)
            jumped = self.solve_twist(adapter, side, self.TWIST_DEG)
            jumps = self.wrist_jumps(adapter, side, rest, jumped)
            with self.subTest(side=side):
                self.assertTrue(jumps, side)
                self.assertLessEqual(max(jumps.values()),
                                     math.radians(self.STEP_DEG) + 1e-9, jumps)
                # Off the cap the same twist goes far past one step, so this proves it binds.
                self.assertGreater(adapter.wrist_step_clamped, 0, side)

    def test_without_the_cap_the_same_twist_goes_all_the_way(self):
        adapter = self.adapter("h1_2", None)
        for side in SIDES:
            self.reset_to_load_pose(adapter, side)
            rest = self.solve_twist(adapter, side, 0.0)
            self.reset_to_load_pose(adapter, side)
            jumped = self.solve_twist(adapter, side, self.TWIST_DEG)
            jumps = self.wrist_jumps(adapter, side, rest, jumped)
            with self.subTest(side=side):
                self.assertGreater(max(jumps.values()), math.radians(self.STEP_DEG), jumps)
                self.assertEqual(adapter.wrist_step_clamped, 0, side)

    def test_the_joint_state_is_limited_too_not_just_the_motor_target(self):
        adapter = self.adapter("h1_2", self.STEP_DEG)
        side = "right"
        self.reset_to_load_pose(adapter, side)
        rest = self.solve_twist(adapter, side, 0.0)
        jumped = self.solve_twist(adapter, side, self.TWIST_DEG)
        actual = adapter.joint_values(side)
        for name, jump in self.wrist_jumps(adapter, side, rest, jumped).items():
            with self.subTest(joint=name):
                self.assertLessEqual(jump, math.radians(self.STEP_DEG) + 1e-9)
                self.assertAlmostEqual(float(actual[name]), float(jumped[name]), places=9)

    def test_only_the_wrist_chain_is_limited(self):
        adapter = self.adapter("h1_2", self.STEP_DEG)
        side = "left"
        self.reset_to_load_pose(adapter, side)
        adapter.last_commanded.pop(side, None)
        wanted = [math.radians(90.0)] * len(adapter.indices)
        limited = adapter._limit_wrist_step(side, wanted)
        wrist = {adapter.position_of[index] for index, _name in adapter.wrist[side]}
        self.assertTrue(wrist, side)
        self.assertEqual(len(limited), len(wanted))
        for position, value in enumerate(limited):
            with self.subTest(position=position):
                if position in wrist:
                    self.assertLessEqual(abs(value), math.radians(self.STEP_DEG) + 1e-9)
                else:
                    # Shoulder/elbow belong to the position task: not one digit may change.
                    self.assertEqual(value, wanted[position])

    def test_the_cap_is_off_by_default_and_lands_in_the_report(self):
        from teleoperation.simulation.arm_ik import (MAX_WRIST_JOINT_STEP_DEG,
                                                     PyBulletArmIK)

        self.assertEqual(MAX_WRIST_JOINT_STEP_DEG, 20.0)
        adapter = self.driver.ik["g1"]
        # Off in the library (a demo sweep moves 200 mm per frame); the CLI default is on.
        self.assertEqual(adapter.max_wrist_joint_step_deg, 0.0)
        self.assertEqual(adapter.describe()["wrist_step_clamped"], 0)
        built = PyBulletArmIK(adapter.body, adapter.cid, "h1_2", sides=SIDES,
                              max_wrist_joint_step_deg=MAX_WRIST_JOINT_STEP_DEG)
        described = built.describe()
        self.assertEqual(described["max_wrist_joint_step_deg"], MAX_WRIST_JOINT_STEP_DEG)
        self.assertEqual(described["wrist_step_clamped"], 0)
        # A negative value means off, never a reversed cap.
        self.assertEqual(PyBulletArmIK(adapter.body, adapter.cid, "h1_2", sides=SIDES,
                                       max_wrist_joint_step_deg=-5.0
                                       ).max_wrist_joint_step_deg, 0.0)


    def test_the_driver_summary_carries_the_counter_the_report_shows(self):
        # 现场验收只有这个数：报告里 arm.wrist_step_clamped（0 = 一次都没绑住）。
        adapter = self.adapter("h1_2", self.STEP_DEG)
        self.reset_to_load_pose(adapter, "right")
        self.solve_twist(adapter, "right", 0.0)
        self.solve_twist(adapter, "right", self.TWIST_DEG)
        summary = self.driver.summary()
        self.assertEqual(summary["wrist_joint_step_deg"]["h1_2"], self.STEP_DEG)
        self.assertEqual(summary["wrist_step_clamped"]["h1_2"],
                         adapter.wrist_step_clamped)
        self.assertGreater(summary["wrist_step_clamped"]["h1_2"], 0)



# --------------------------------------------------------------------------- #
# 2026-11-17：论文求解器的帧预算 —— 「一次迭代只许一次 FK」
# --------------------------------------------------------------------------- #
@unittest.skipUnless(ASSETS_AVAILABLE, "assets/robots/from_teleopbench is missing (not in git)")
@unittest.skipUnless(PYBULLET_AVAILABLE, "pybullet is not installed")
class PaperSolverFrameBudgetTests(unittest.TestCase):
    """线搜索的候选点**不许**碰 PyBullet —— 现场 3.7 fps 的根因就是这个。

    原实现每评估一个候选点就真跑一次 FK（7 次 ``resetJointState`` + 1 次
    ``getLinkState``）：4 档回溯 x 最多 40 次迭代 x 6 条臂 ≈ 每帧上千次 PyBullet 往返，
    三台机器人同场景时单次往返更贵，实测帧率 3.0-3.7。改成用线性化误差打分
    （``e(q+Δ) ≈ e - J·Δ``，见 ``paper_arm_ik._minimize``）之后候选点评估是纯 numpy：
    单次求解 2.7-3.6 ms -> 1.0-2.3 ms，三台同跑 3.0-3.7 -> 10.8-12.8 fps。

    这里钉住那个不变量：**单次求解里 ``_ee_pose`` 的调用次数 == 迭代次数**。
    谁把候选点改回"真跑一次 FK"，这个等式立刻变成 4 倍以上，用例就红。
    """

    @classmethod
    def setUpClass(cls):
        from teleoperation.applications.three_robot_scene import ThreeRobotHandScene
        from teleoperation.simulation.arm_scene_driver import ArmSceneDriver

        cls.scene = ThreeRobotHandScene(sides=SIDES, gui=False)
        cls.driver = ArmSceneDriver(cls.scene, sides=("right",), robots=("h1_2",),
                                    ik_iterations=30, residual_threshold=1e-4,
                                    ik_solver="paper")
        cls.adapter = cls.driver.ik["h1_2"]
        cls.solver = cls.adapter._paper_ik("right")

    @classmethod
    def tearDownClass(cls):
        cls.adapter = cls.solver = None
        cls.driver = None
        cls.scene.close()

    def count_fk(self):
        """把 ``_ee_pose`` 换成计数器：它是 ``_minimize`` 里唯一的 FK 出口。"""
        solver = self.solver
        original = solver._ee_pose
        calls = []

        def wrapped():
            calls.append(True)
            return original()

        solver._ee_pose = wrapped
        self.addCleanup(lambda: setattr(solver, "_ee_pose", original))
        return calls

    def solve_towards(self, offset) -> None:
        wrist = np.asarray(self.adapter.arm_points("right")["wrist"], dtype=np.float64)
        orientation = tuple(float(value) for value in self.adapter._orientation("right"))
        self.adapter.solve("right", wrist + np.asarray(offset, dtype=np.float64),
                           orientation=orientation, source="world")

    def test_one_forward_kinematics_call_per_iteration(self):
        calls = self.count_fk()
        self.solve_towards((0.0, 0.0, 0.02))
        self.assertEqual(len(calls), max(1, int(self.solver.iterations)))

    def test_a_dead_end_target_gives_up_and_still_never_scores_with_fk(self):
        # 目标搬到 1 m 外 = 顶在关节限位上：四档回溯全被拒 -> 两次迭代就 break（实测 2）。
        # 修 "_minimize" 的空转之前这里是跑满上限（40 次迭代、每次约 11 次 PyBullet 调用），
        # 现场表现是"卡，还不动"。
        calls = self.count_fk()
        self.solve_towards((1.0, 0.0, 0.0))
        self.assertLessEqual(int(self.solver.iterations), 4)
        self.assertEqual(len(calls), int(self.solver.iterations))

    def test_the_iteration_cap_stays_in_the_measured_band(self):
        # 40 是历史值（空转时白烧帧），30 是现在上限；低到 10 以下残差就回升。
        # 环境变量 ``PAPER_IK_MAX_ITER`` 可以覆盖，但只允许在带内（调参不是改契约）。
        from teleoperation.simulation.paper_arm_ik import MAX_ITERATIONS

        self.assertGreaterEqual(int(MAX_ITERATIONS), 10)
        self.assertLessEqual(int(MAX_ITERATIONS), 60)
        self.solve_towards((1.0, 0.0, 0.0))
        self.assertLessEqual(int(self.solver.iterations), int(MAX_ITERATIONS))

    def test_paper_solver_uses_the_elbow_position_task(self):
        adapter = self.adapter
        side = "right"
        # Create one exactly reachable bent-arm target from the robot's own FK.
        for index, name in adapter.arm[side]:
            if "elbow" in name.lower():
                value = float(adapter.p.getJointState(
                    adapter.body, index, physicsClientId=adapter.cid)[0])
                adapter.p.resetJointState(
                    adapter.body, index, value + 0.7,
                    physicsClientId=adapter.cid)
        target = adapter.arm_points(side)
        wrist = target["wrist"]
        elbow = target["elbow"]
        orientation = adapter._orientation(side)

        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(
                adapter.body, index, 0.0, physicsClientId=adapter.cid)
        adapter._paper_ik_cache = {}
        adapter.solve(side, wrist, source="world", orientation=orientation)
        no_elbow = adapter.arm_points(side)
        no_elbow_error = float(np.linalg.norm(
            np.asarray(no_elbow["elbow"]) - elbow))

        for index, _name in adapter.arm[side]:
            adapter.p.resetJointState(
                adapter.body, index, 0.0, physicsClientId=adapter.cid)
        adapter._paper_ik_cache = {}
        adapter.solve(side, wrist, source="world", orientation=orientation,
                      elbow=elbow, elbow_pass="last")
        with_elbow = adapter.arm_points(side)
        with_elbow_error = float(np.linalg.norm(
            np.asarray(with_elbow["elbow"]) - elbow))
        wrist_error = float(np.linalg.norm(
            np.asarray(with_elbow["wrist"]) - wrist))

        self.assertLess(with_elbow_error, no_elbow_error - 0.05,
                        (with_elbow_error, no_elbow_error))
        self.assertLess(with_elbow_error, 0.12, with_elbow_error)
        self.assertLess(wrist_error, 0.03, wrist_error)

