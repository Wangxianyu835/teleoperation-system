"""Vision Pro 作为任务输入源的接线测试（不需要真 AVP）。"""

import unittest

import numpy as np

from teleoperation.inputs.visionpro_frames import (
    FOREARM_M, UPPER_ARM_M, VisionProFrameSource, _synthetic_arm,
    is_local_ipv4)


class FakeLatest(dict):
    """avp_stream 的 ``get_latest()`` 返回值：支持 .get() 和 head 键。"""


def _wrist(x: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    matrix[:3, 3] = [x, 1.1, 0.3]
    return matrix


class FakeStreamer:
    def __init__(self):
        head = np.eye(4)
        head[:3, 3] = [0.0, 1.6, 0.0]
        self.payload = FakeLatest(
            head=head, left_wrist=_wrist(-0.25), right_wrist=_wrist(0.25),
            left_fingers=None, right_fingers=None)

    def get_latest(self):
        return self.payload


class AddressValidationTests(unittest.TestCase):
    """填错 IP 格式必须在连网之前就报错（否则会被当成房间码走跨网）。"""

    def test_ipv4_is_accepted(self):
        self.assertTrue(is_local_ipv4("172.20.10.10"))
        self.assertTrue(is_local_ipv4("192.168.1.100"))

    def test_placeholders_and_room_codes_are_rejected(self):
        self.assertFalse(is_local_ipv4("192.168.x.x"))
        self.assertFalse(is_local_ipv4("ABC-1234"))
        self.assertFalse(is_local_ipv4(""))
        self.assertFalse(is_local_ipv4("1.2.3.256"))

    def test_source_refuses_a_non_ip_address(self):
        with self.assertRaises(ValueError):
            VisionProFrameSource(ip="192.168.x.x", side="right")


class SyntheticArmTests(unittest.TestCase):
    def test_zero_elbow_transform_is_not_used(self):
        source = VisionProFrameSource(side="right", streamer=FakeStreamer())
        latest = FakeLatest(right_arm=np.zeros((27, 4, 4)))

        class Streamer:
            def get_latest(self):
                return latest

        source._streamer = Streamer()
        observation = type("Observation", (), {"metadata": {}})()
        self.assertIsNone(source._elbow_position(observation, "right"))

    def test_elbow_keeps_both_bone_lengths(self):
        shoulder = np.array([0.0, 1.4, 0.0])
        wrist = np.array([0.25, 1.15, 0.20])
        arm = _synthetic_arm(shoulder, wrist)
        self.assertEqual((3, 3), arm.shape)
        upper = float(np.linalg.norm(arm[1] - arm[0]))
        fore = float(np.linalg.norm(arm[2] - arm[1]))
        self.assertAlmostEqual(UPPER_ARM_M, upper, places=6)
        self.assertAlmostEqual(FOREARM_M, fore, places=6)
        # 肘在肩和腕之间（不往回折）
        self.assertGreater(float(np.dot(arm[1] - arm[0], arm[2] - arm[0])), 0.0)

    def test_coincident_points_do_not_raise(self):
        arm = _synthetic_arm([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])
        self.assertEqual((3, 3), arm.shape)


class VisionProFrameSourceTests(unittest.TestCase):
    def test_zero_filled_avp_fingers_are_treated_as_missing(self):
        from types import SimpleNamespace

        from teleoperation.inputs.visionpro_frames import _hand_points_raw

        matrices = np.zeros((25, 4, 4), dtype=np.float64)
        matrices[:, 3, 3] = 1.0
        matrices[0] = np.eye(4)
        observation = SimpleNamespace(
            hands={"left": None, "right": matrices})
        self.assertIsNone(_hand_points_raw(observation, "right"))

    def test_wrist_roll_builds_a_mediapipe_palm_basis(self):
        from teleoperation.inputs.visionpro_frames import (
            _synthetic_wrist_hand)

        arm = np.array([[0.0, 0.0, 0.0],
                        [0.0, 0.0, -0.20],
                        [0.0, -0.20, -0.20]])
        neutral = _synthetic_wrist_hand(arm, 0.0)
        quarter = _synthetic_wrist_hand(arm, np.pi / 2.0)
        normal = lambda points: np.cross(
            points[5] - points[0], points[17] - points[0])
        first = normal(neutral)
        second = normal(quarter)
        first /= np.linalg.norm(first)
        second /= np.linalg.norm(second)
        forearm = np.array([0.0, -1.0, 0.0])
        self.assertAlmostEqual(float(first @ second), 0.0, places=9)
        self.assertAlmostEqual(float(np.cross(first, second) @ forearm),
                               1.0, places=9)
        # The synthetic palm includes the inverse of the bridge's fixed
        # 180-degree palm-face convention.
        neutral_plane = np.cross(arm[1] - arm[0],
                                 arm[2] - arm[1])
        neutral_plane /= np.linalg.norm(neutral_plane)
        self.assertAlmostEqual(float(first @ neutral_plane), -1.0, places=9)

    def test_wrist_roll_can_be_zeroed_at_the_first_pose(self):
        arm = np.array([[0.0, 0.0, 0.0],
                        [0.0, 0.0, -0.20],
                        [0.0, -0.20, -0.20]])
        from teleoperation.inputs.visionpro_frames import (
            _synthetic_wrist_hand)

        raw_base = -2.1
        raw_now = raw_base
        relative = (raw_now - raw_base + np.pi) % (2.0 * np.pi) - np.pi
        points = _synthetic_wrist_hand(arm, relative)
        normal = np.cross(points[5] - points[0],
                          points[17] - points[0])
        expected = _synthetic_wrist_hand(arm, 0.0)
        expected_normal = np.cross(expected[5] - expected[0],
                                   expected[17] - expected[0])
        np.testing.assert_allclose(normal, expected_normal, atol=1e-12)

    def test_avp_transforms_become_mediapipe_world_points(self):
        import os
        from types import SimpleNamespace

        from teleoperation.inputs.visionpro_frames import (
            AVP25_TO_MEDIAPIPE21, YUP_TO_MEDIAPIPE, _hand_points_raw)

        matrices = np.repeat(np.eye(4)[None, :, :], 25, axis=0)
        matrices[:, :3, 3] = np.arange(75, dtype=np.float64).reshape(25, 3)
        observation = SimpleNamespace(
            hands={"left": None, "right": matrices})
        previous = os.environ.get("VR_AXIS_MODE")
        os.environ["VR_AXIS_MODE"] = "yup"
        try:
            points = _hand_points_raw(observation, "right")
        finally:
            if previous is None:
                os.environ.pop("VR_AXIS_MODE", None)
            else:
                os.environ["VR_AXIS_MODE"] = previous

        expected = matrices[:, :3, 3] @ YUP_TO_MEDIAPIPE.T
        expected = expected[AVP25_TO_MEDIAPIPE21]
        expected -= expected.mean(axis=0, keepdims=True)
        np.testing.assert_allclose(points, expected, atol=1e-12)

    def test_frames_and_arms_use_the_visionpro_source(self):
        source = VisionProFrameSource(side="both", streamer=FakeStreamer())
        for _ in range(3):
            source.next_frame()
        raw = source.last_raw_frame
        self.assertIsNotNone(raw)
        self.assertEqual("visionpro", raw["metadata"]["source"])
        self.assertEqual("m", raw["metadata"]["world_length_unit"])
        # 没有手指数据：手判为未检到，但不许抛异常
        self.assertIsNone(raw["world_right"])
        self.assertIn("invalid_reasons", raw["metadata"])
        arms = source.arms()
        self.assertIsNotNone(arms)
        self.assertEqual({"left": False, "right": False}, dict(arms.valid))
        self.assertIsNone(arms.world_arms["right"])

    def test_source_without_frames_returns_none(self):
        class Empty:
            def get_latest(self):
                return None

        source = VisionProFrameSource(side="right", streamer=Empty())
        self.assertIsNone(source.next_frame())
        self.assertIsNone(source.arms())

class OperatorAxesTests(unittest.TestCase):
    """AVP vertical must reach the bridge's Y-down frame, not stay Y-up."""

    def test_both_axis_modes_preserve_a_proper_rotation(self):
        from teleoperation.inputs.visionpro_frames import AVP_TO_MEDIAPIPE, YUP_TO_MEDIAPIPE

        self.assertAlmostEqual(np.linalg.det(AVP_TO_MEDIAPIPE), 1.0)
        self.assertAlmostEqual(np.linalg.det(YUP_TO_MEDIAPIPE), 1.0)

    def test_up_maps_to_robot_up_in_both_axis_modes(self):
        from teleoperation.inputs.visionpro_frames import AVP_TO_MEDIAPIPE, YUP_TO_MEDIAPIPE
        from teleoperation.simulation.arm_realtime import AxisMap

        for matrix, raw_up in ((AVP_TO_MEDIAPIPE, [0.0, 0.0, 1.0]),
                               (YUP_TO_MEDIAPIPE, [0.0, 1.0, 0.0])):
            operator_up = matrix @ np.asarray(raw_up)
            robot_up = AxisMap().apply(operator_up)
            np.testing.assert_allclose(robot_up, [0.0, 0.0, 1.0], atol=1e-12)

    def test_paper_wrist_position_uses_head_yaw_and_waist_offset(self):
        from teleoperation.inputs.visionpro_frames import paper_wrist_position

        head = np.eye(4)
        head[:3, 3] = [0.0, 1.5, -0.2]
        wrist = np.eye(4)
        wrist[:3, 3] = [0.2, 1.0, -0.4]
        target = paper_wrist_position(head, wrist, "y", "g1")
        self.assertIsNotNone(target)
        # OpenXR +X right maps to robot +Y left; wrist is below/right of head.
        np.testing.assert_allclose(target, [0.35, -0.2, -0.05], atol=1e-12)

if __name__ == "__main__":
    unittest.main()

class UpAxisDetectionTests(unittest.TestCase):
    """2026-12-07 两次会话拿到两种约定，必须在第一帧上量出来。"""

    def test_z_up_stream(self):
        from teleoperation.inputs.visionpro_frames import detect_up_axis

        # 上午那组：腕 [0.063, 0.323, 0.873]，头在 z=1.6
        self.assertEqual("z", detect_up_axis([0.0, 0.0, 1.6],
                                             [0.063, 0.323, 0.873]))

    def test_openxr_y_up_stream(self):
        from teleoperation.inputs.visionpro_frames import detect_up_axis

        # 换热点后那组：腕 [-0.121, 1.137, -0.356]，头在 y=1.55
        self.assertEqual("y", detect_up_axis([0.0, 1.55, 0.0],
                                             [-0.121, 1.137, -0.356]))

    def test_head_origin_stream_is_not_mistaken_for_z_up(self):
        # 2026-12-07 15:28 现场：原点在头时 head-wrist ~ 0，曾被误判成 Z-up
        from teleoperation.inputs.visionpro_frames import detect_up_axis

        self.assertEqual('y', detect_up_axis([0.0, 0.0, 0.0],
                                             [-0.121, 1.137, -0.356]))

    def test_missing_or_absurd_input_returns_none(self):
        from teleoperation.inputs.visionpro_frames import detect_up_axis

        self.assertIsNone(detect_up_axis(None, [0, 0, 0]))
        self.assertIsNone(detect_up_axis([0, 0, 0], None))
        # 腕比头还高：哪一轴都不在窗口里
        self.assertIsNone(detect_up_axis([0, 0, 1.6], [0, 0, 2.6]))
