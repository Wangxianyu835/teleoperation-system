import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "gloves" / "src")]

from ffg_capture.api import FFGSample
from ffg_capture.frames import CHANNEL_NAMES, LEGACY_CHANNEL_NAMES, canonical_channel_names
from ffg_capture.recorder import CaptureRecorder
from ffg_capture.replay import load_ffg_session
from teleoperation.applications.ffg_native_replay import TARGETS, replay as replay_native
from teleoperation.applications.ffg_replay import L21ScenePoses, ROBOT_ID, make_mapper, replay, timed_samples
from teleoperation.retargeting.hand.ffg_mapping import FFGCalibration
from teleoperation.robots.control_spec import load_robot_control_spec
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.simulation.robot_backends import SimulationGroup
from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder


def calibration(side):
    return {
        "schema_version": "ffg_raw_calibration_v2", "unit": "rad", "device": {"side": side},
        "channel_names": list(CHANNEL_NAMES),
        "anchors": {
            "open": {"stable": True, "positions_rad": [0.0] * 21},
            "fist": {"stable": True, "positions_rad": [1.0] * 21},
        },
    }


def sample(side, stamp, seq, angle, *, valid=True):
    return FFGSample(stamp, seq, side, np.full(21, angle), valid=valid,
                     status="tracking" if valid else "disconnected")


def device(side):
    return {"side": side, "unit": "rad", "model": "linker_ffg"}


class FFGReplayTests(unittest.TestCase):
    def test_native_profiles_map_the_same_fraction_to_model_and_side_specific_joints(self):
        expected_index = {
            "h1_2": ("{prefix}index_proximal_joint", 0.625, 0.625),
            "gr1_t2": ("{prefix}index_proximal_joint", -0.625, -0.625),
            "g1": ("{prefix}index_0_joint", -0.625, 0.625),
        }
        for side, native_prefix in (("left", "L_"), ("right", "R_")):
            normalizer = FFGCalibration(side, calibration(side))
            midpoint = sample(side, 1, 0, 0.5)
            fractions = normalizer.normalize(midpoint)
            for model, (template, left, right) in expected_index.items():
                with self.subTest(model=model, side=side):
                    spec = load_hand_spec(model, side)
                    mapper = make_mapper(spec, normalizer)
                    result, _ = mapper.map_normalized(midpoint, fractions)
                    prefix = f"{side}_hand_" if model == "g1" else native_prefix
                    name = template.format(prefix=prefix)
                    self.assertEqual(result.key, (model, side))
                    self.assertEqual(result.spec_hash, spec.spec_hash)
                    self.assertEqual(set(mapper.joints), set(spec.independent_joint_names))
                    self.assertAlmostEqual(result.named_positions()[name], left if side == "left" else right)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_native_scene_drives_three_left_hands_and_holds_missing_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "left.h5"
            with CaptureRecorder(path, stream_id="ffg_left", device_info=device("left"),
                                 calibration=calibration("left")) as writer:
                writer.append(sample("left", 100_000_000, 1, 0.4))
                writer.append(sample("left", 200_000_000, 2, 0.8))
                writer.append(sample("left", 300_000_000, 3, 0.9, valid=False))
            report = replay_native(path)
            self.assertTrue(report["passed"], report["failures"])
            self.assertEqual(report["frames"], 3)
            self.assertEqual(report["recorded_sides"]["left"]["invalid"], 1)
            self.assertEqual(tuple(report["robots"]), TARGETS)
            for model, parts in report["robots"].items():
                with self.subTest(model=model):
                    self.assertEqual(parts["left"]["tracking"], 2)
                    self.assertEqual(parts["left"]["holding"], 1)
                    self.assertGreater(parts["left"]["max_measured_excursion_rad"], 0.001)
                    self.assertEqual(parts["right"]["initialized"], 3)
                    self.assertEqual(parts["right"]["max_command_excursion_rad"], 0.0)

    def test_legacy_names_require_full_order(self):
        layout = "ffg_raw21_5_4_4_4_4_v1"
        self.assertEqual(canonical_channel_names(LEGACY_CHANNEL_NAMES, layout), CHANNEL_NAMES)
        with self.assertRaises(ValueError):
            canonical_channel_names(tuple(reversed(LEGACY_CHANNEL_NAMES)), layout)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_single_stream_replays_the_embedded_side_and_holds_the_other(self):
        with tempfile.TemporaryDirectory() as folder:
            for side, other in (("left", "right"), ("right", "left")):
                with self.subTest(side=side):
                    path = Path(folder) / f"unrelated-name-{other}.h5"
                    with CaptureRecorder(path, stream_id=f"ffg_{side}",
                                         device_info=device(side), calibration=calibration(side)) as writer:
                        writer.append(sample(side, 10, 1, 0.1))
                        writer.append(sample(side, 20, 2, 0.2))
                        writer.append(sample(side, 30, 3, 0.9, valid=False))
                    states = replay(path)["parts"]
                    active, idle = states[f"{side}_hand"], states[f"{other}_hand"]
                    self.assertEqual(active["tracking"], 2)
                    self.assertEqual(active["holding"], 1)
                    self.assertGreater(active["joint_range_rad"]["thumb_cmc_pitch"], 0)
                    self.assertEqual(idle["initialized"], 3)
                    self.assertEqual(idle["max_excursion_rad"], 0)
                    self.assertEqual(active["max_readback_error_rad"], 0)

    def test_two_recorded_streams_share_timeline_but_keep_separate_sequence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dual.h5"
            with CaptureRecorder(path, stream_id="ffg_left", device_info=device("left"),
                                 calibration=calibration("left"),
                                 additional_streams={"ffg_right": (device("right"), calibration("right"))}) as writer:
                writer.append(sample("left", 10, 1, 0.1))
                writer.append(sample("right", 20, 1, 0.1))
                writer.append(sample("right", 30, 2, 0.2))
                writer.append(sample("left", 30, 2, 0.2))
                writer.append(sample("left", 50, 3, 0.3))
                with self.assertRaises(ValueError):
                    writer.append(sample("right", 35, 2, 0.2))
            recordings = load_ffg_session(path)
            self.assertEqual(recordings["right"][1]["device"]["side"], "right")
            timeline = [(stamp, {item.side: item.sequence for item in samples})
                        for stamp, samples in timed_samples(recordings)]
            self.assertEqual(timeline, [(10, {"left": 1}), (20, {"right": 1}),
                                        (30, {"left": 2, "right": 2}), (50, {"left": 3})])
            if importlib.util.find_spec("pybullet"):
                summary = replay(path)["parts"]
                self.assertEqual(summary["right_hand"]["initialized"], 1)
                self.assertEqual(summary["right_hand"]["holding"], 1)
                self.assertEqual(summary["left_hand"]["tracking"], 3)

    def test_dual_recording_with_one_disconnected_side_loads_as_single_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "partial.h5"
            with CaptureRecorder(path, stream_id="ffg_left", device_info=device("left"),
                                 additional_streams={"ffg_right": (device("right"), None)}) as writer:
                writer.append(sample("right", 20, 1, 0.1))
            self.assertEqual(set(load_ffg_session(path)), {"right"})

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_pair_guard_detects_overlapping_palms(self):
        group = SimulationGroup()
        try:
            spec = load_robot_control_spec(ROBOT_ID, resource_overrides={"parts": "hands"})
            backend = RobotPartSceneBuilder().build(spec, group=group, solve_arms=False)
            poses = L21ScenePoses(backend)
            self.assertIsNone(poses.pair.violation())
            p, cid = group.scene.p, group.scene.cid
            left, right = poses.pair.bodies
            pose = p.getBasePositionAndOrientation(left, physicsClientId=cid)
            p.resetBasePositionAndOrientation(right, *pose, physicsClientId=cid)
            self.assertIsNotNone(poses.pair.violation())
        finally:
            group.close()

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_right_thumb_matches_standalone_render_and_collision_geometry(self):
        def right_thumb(side):
            group = SimulationGroup()
            try:
                spec = load_robot_control_spec(
                    ROBOT_ID, resource_overrides={"parts": "hands", "side": side},
                )
                backend = RobotPartSceneBuilder().build(spec, group=group, solve_arms=False)
                bullet, client = group.scene.p, group.scene.cid
                body = backend.part_bodies["right_hand"]
                joints = backend.names[body]
                view = bullet.computeViewMatrixFromYawPitchRoll([0.13, 0.07, 0.36], 0.32, 45, -20, 0, 2)
                projection = bullet.computeProjectionMatrixFOV(48, 1, 0.01, 3)
                image = bullet.getCameraImage(
                    320, 320, view, projection, renderer=bullet.ER_TINY_RENDERER,
                    flags=bullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=client,
                )
                segmentation = np.asarray(image[4])
                masks = {
                    name: segmentation == (body + ((joints[name] + 1) << 24))
                    for name in ("thumb_cmc_pitch", "thumb_mcp", "thumb_ip")
                }
                contacts = bullet.getClosestPoints(
                    body, body, 0.1, linkIndexA=joints["thumb_mcp"], linkIndexB=joints["thumb_ip"],
                    physicsClientId=client,
                )
                return masks, min(contact[8] for contact in contacts)
            finally:
                group.close()

        standalone, standalone_distance = right_thumb("right")
        both, both_distance = right_thumb("both")
        for name, mask in standalone.items():
            with self.subTest(joint=name):
                self.assertTrue(mask.any())
                np.testing.assert_array_equal(both[name], mask)
        self.assertAlmostEqual(both_distance, standalone_distance, places=6)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_dual_hand_camera_exposes_left_index_segments(self):
        group = SimulationGroup()
        try:
            spec = load_robot_control_spec(ROBOT_ID, resource_overrides={"parts": "hands"})
            backend = RobotPartSceneBuilder().build(spec, group=group, solve_arms=False)
            poses = L21ScenePoses(backend)
            right = spec.parts["right_hand"]
            curled = [1.25 if name in ("index_mcp_pitch", "index_pip") else position
                      for name, position in zip(right.joint_names, right.reference)]
            poses.place_positions({"right_hand": curled})
            scene = group.scene
            bullet, client = scene.p, scene.cid
            left = backend.part_bodies["left_hand"]
            projection = bullet.computeProjectionMatrixFOV(55, 400 / 380, 0.01, 30)

            def left_index_pixels(yaw):
                view = bullet.computeViewMatrixFromYawPitchRoll(scene.camera_target, scene.camera_distance,
                                                               yaw, -20, 0, 2)
                image = bullet.getCameraImage(
                    400, 380, view, projection, renderer=bullet.ER_TINY_RENDERER,
                    flags=bullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=client,
                )
                mask = np.asarray(image[4])
                return np.array([
                    np.count_nonzero(mask == (left + ((backend.names[left][name] + 1) << 24)))
                    for name in ("index_mcp_roll", "index_mcp_pitch", "index_pip")
                ])

            previous = left_index_pixels(45)
            current = left_index_pixels(scene.camera_yaw)
            self.assertGreater(current[0], 0, "Index metacarpal should remain visible")
            self.assertTrue(np.all(current[1:] > previous[1:]), (previous, current))
        finally:
            group.close()
