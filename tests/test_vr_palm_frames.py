import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from teleoperation.retargeting.vr.calibration import (
    calibration_from_samples,
    rotation_angle_deg,
)
from teleoperation.retargeting.vr.frames import (
    _rotation_from_xyzw,
    source_palm_frame,
)


def _hand_transforms():
    hand = np.repeat(np.eye(4)[None], 25, axis=0)
    hand[6, :3, 3] = [0.10, 0.0, 0.0]
    hand[11, :3, 3] = [0.02, 0.10, 0.0]
    hand[21, :3, 3] = [0.02, -0.05, 0.0]
    return hand


class VRPalmFrameTests(unittest.TestCase):
    def test_pybullet_quaternion_axis_order(self):
        expected = Rotation.from_euler(
            "xyz", [10, 20, 30], degrees=True,
        ).as_matrix()
        xyzw = Rotation.from_matrix(expected).as_quat()
        np.testing.assert_allclose(
            _rotation_from_xyzw(xyzw), expected, atol=1e-12,
        )

    def test_source_palm_frame_combines_wrist_and_local_hand(self):
        wrist = np.eye(4)
        wrist[:3, 3] = [0.1, 0.2, 0.8]
        wrist[:3, :3] = Rotation.from_euler(
            "z", 35, degrees=True,
        ).as_matrix()
        forearm = np.repeat(np.eye(4)[None], 2, axis=0)
        forearm[1, :3, 3] = [0.0, 0.0, -0.24]
        frame = source_palm_frame(
            wrist, _hand_transforms(), forearm, "left", 1.0,
        )
        self.assertTrue(frame.valid, frame.reason)
        np.testing.assert_allclose(
            frame.world_rotation.T @ frame.world_rotation,
            np.eye(3), atol=1e-6,
        )
        self.assertAlmostEqual(np.linalg.norm(frame.normal), 1.0)
        self.assertIsNotNone(frame.forearm_direction)

    def test_calibration_maps_neutral_and_relative_source_rotation(self):
        source = Rotation.from_euler("z", 20, degrees=True).as_matrix()
        robot = Rotation.from_euler("x", -15, degrees=True).as_matrix()
        wrist = Rotation.from_euler("y", 10, degrees=True).as_matrix()
        calibration = calibration_from_samples(
            "h1_2", "left", [source], [robot], [wrist],
        )
        self.assertLess(
            rotation_angle_deg(
                calibration.target_palm_rotation(source), robot,
            ),
            1e-6,
        )
        moved = Rotation.from_euler(
            "y", 30, degrees=True,
        ).as_matrix() @ source
        target = calibration.target_palm_rotation(moved)
        self.assertLess(rotation_angle_deg(target, robot), 45.0)


if __name__ == "__main__":
    unittest.main()
