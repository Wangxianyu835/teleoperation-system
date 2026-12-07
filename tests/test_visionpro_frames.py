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


if __name__ == "__main__":
    unittest.main()

class AxisCalibrationTests(unittest.TestCase):
    """vr/calibrate_axes.py 的矩阵求解：已知映射必须能被原样恢复。"""

    @staticmethod
    def _solve():
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vr"))
        from calibrate_axes import solve_matrix

        return solve_matrix

    def test_solve_matrix_recovers_a_known_axis_map(self):
        solve_matrix = self._solve()
        expected = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0],
                             [0.0, -1.0, 0.0]])
        forward = np.array([0.0, 1.0, 0.0])     # AVP 前方
        up = np.array([0.0, 0.0, 1.0])          # AVP 上方
        right = np.array([1.0, 0.0, 0.0])       # AVP 右方
        matrix = solve_matrix(forward, up, right)
        np.testing.assert_allclose(matrix, expected, atol=1e-9)
        np.testing.assert_allclose(matrix @ forward, [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(matrix @ up, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(matrix @ right, [-1, 0, 0], atol=1e-9)

    def test_degenerate_samples_still_yield_a_rotation(self):
        solve_matrix = self._solve()
        matrix = solve_matrix([0, 0, 0], [0, 0, 0], [0, 0, 0])
        self.assertEqual((3, 3), matrix.shape)
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-6)
