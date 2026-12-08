import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

import teleoperation.applications.vr_geometric_control as app
from teleoperation.applications.vr_native_mapping import build_mapping, map_angles
from teleoperation.contracts.observations import RawHandFrame
from teleoperation.contracts.wrist import WristObservation
from teleoperation.data.visionpro_live import VisionProLiveWriter
from teleoperation.inputs.visionpro import VisionProInput, VisionProReplayInput
from teleoperation.retargeting.hand.geometric import direct_thumb_like_angles


class VRNativeMappingTests(unittest.TestCase):
    def test_left_thumb_fallback_tracks_bone_bend(self):
        open_thumb = direct_thumb_like_angles(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.95, 0.1, 0.0]),
            np.array([0.95, 0.1, 0.0]),
        )
        bent_thumb = direct_thumb_like_angles(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.8, 0.6, 0.0]),
            np.array([0.5, 0.8, 0.0]),
        )
        self.assertIsNotNone(open_thumb)
        self.assertIsNotNone(bent_thumb)
        self.assertGreater(bent_thumb[0], open_thumb[0])
        self.assertGreater(bent_thumb[1], open_thumb[1])

    def test_mapping_uses_canonical_18_value_index_without_one_shift(self):
        ranges = {
            "L_index_proximal_joint": (0.0, 1.7),
            "L_index_intermediate_joint": (0.0, 1.7),
        }
        mapping = build_mapping("h1_2", "left", ranges)
        angles = np.zeros(18)
        angles[2] = 0.6  # index MCP pitch
        angles[3] = 0.3  # index PIP
        targets, clipped = map_angles(angles, mapping)
        self.assertEqual(clipped, 0)
        self.assertAlmostEqual(targets["L_index_proximal_joint"], 0.6)
        self.assertAlmostEqual(targets["L_index_intermediate_joint"], 0.3)

    def test_every_robot_uses_supported_native_joints_and_clamps(self):
        ranges = {
            "L_index_proximal_joint": (0.0, 1.7),
            "L_index_intermediate_joint": (0.0, 1.7),
            "L_middle_proximal_joint": (0.0, 1.7),
            "L_middle_intermediate_joint": (0.0, 1.7),
            "L_ring_proximal_joint": (0.0, 1.7),
            "L_ring_intermediate_joint": (0.0, 1.7),
            "L_pinky_proximal_joint": (0.0, 1.7),
            "L_pinky_intermediate_joint": (0.0, 1.7),
            "L_thumb_proximal_yaw_joint": (0.0, 1.6),
            "L_thumb_proximal_pitch_joint": (-1.0, 0.6),
            "L_thumb_intermediate_joint": (0.0, 1.2),
            "L_thumb_distal_joint": (0.0, 1.2),
        }
        mapping = build_mapping("h1_2", "left", ranges)
        angles = np.full(18, 3.0)
        targets, clipped = map_angles(angles, mapping)
        self.assertGreater(len(mapping), 0)
        self.assertGreater(clipped, 0)
        for _, joint, _, low, high in mapping:
            self.assertGreaterEqual(targets[joint], low)
            self.assertLessEqual(targets[joint], high)


class VisionProLiveWriterTests(unittest.TestCase):
    def test_recording_can_be_reopened_by_the_replay_input(self):
        matrices = np.repeat(np.eye(4, dtype=np.float32)[None], 25, axis=0)
        matrices[:, 0, 3] = np.arange(25) * 0.004
        matrices[:, 1, 3] = np.arange(25) * 0.003
        matrices[:, 2, 3] = np.arange(25) * 0.002
        wrist_matrix = np.eye(4, dtype=np.float32)
        wrist_matrix[:3, 3] = [0.1, 0.2, 1.3]
        wrists = {
            side: WristObservation(
                np.array([0.0, 0.0, 0.0, 1.0]),
                "visionpro_sdk_zup",
                "visionpro_wrist",
                "visionpro",
                10.0,
                np.array([0.1, 0.2, 1.3]),
                True,
                True,
            )
            for side in ("left", "right")
        }
        raw = RawHandFrame(
            {"left": matrices, "right": matrices},
            10.0,
            "visionpro",
            {"side": "both"},
            {"left": "transforms25", "right": "transforms25"},
            wrists=wrists,
        )
        angles = {"left": np.arange(18), "right": np.arange(18) + 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.h5"
            with VisionProLiveWriter(path) as writer:
                writer.append(0, raw, angles)
            with h5py.File(path, "r") as handle:
                self.assertEqual(handle["left_hand_transforms"].shape, (1, 25, 4, 4))
                self.assertEqual(handle["left_l21_angles"].shape, (1, 18))
            source = VisionProReplayInput(path, "both")
            try:
                replayed = source.next_observation()
            finally:
                source.close()
            self.assertEqual(replayed.hands["left"].shape, (25, 4, 4))
            self.assertTrue(replayed.wrists["left"].orientation_valid)

    def test_repeated_live_payload_becomes_missing_after_freshness_timeout(self):
        matrices = np.repeat(np.eye(4, dtype=np.float32)[None], 25, axis=0)
        matrices[:, 0, 3] = np.arange(25) * 0.004
        matrices[:, 1, 3] = np.arange(25) * 0.003
        matrices[:, 2, 3] = np.arange(25) * 0.002
        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = [0.1, 0.2, 1.3]
        payload = {
            "left_fingers": matrices,
            "right_fingers": matrices,
            "left_wrist": wrist,
            "right_wrist": wrist,
            "left_is_tracked": True,
            "right_is_tracked": True,
        }
        streamer = Mock()
        streamer.origin = "avp"
        streamer.get_latest.return_value = payload
        with patch(
            "teleoperation.inputs.visionpro.time.monotonic",
            side_effect=[0.0, 0.1, 1.2],
        ), patch(
            "teleoperation.inputs.visionpro.time.time",
            side_effect=[100.0, 100.1],
        ):
            source = VisionProInput("unused", "both", streamer=streamer)
            first = source.next_observation()
            second = source.next_observation()
        self.assertIsNotNone(first.hands["left"])
        self.assertTrue(first.metadata["tracked"]["left"])
        self.assertIsNone(second.hands["left"])
        self.assertFalse(second.metadata["tracked"]["left"])
        self.assertFalse(second.wrists["left"].orientation_valid)


class VRApplicationIntegrationTests(unittest.TestCase):
    def test_live_fake_stream_unthrottled_records_and_closes(self):
        from devtools.make_fake_vr_h5 import build as build_vr_recording

        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "visionpro.h5"
            build_vr_recording(sample, frames=12)
            with h5py.File(sample, "r") as handle:
                left = np.asarray(handle["left_hand_transforms"][:])
                right = np.asarray(handle["right_hand_transforms"][:])
                left_wrist = np.asarray(handle["left_wrist_transform"][:])
                right_wrist = np.asarray(handle["right_wrist_transform"][:])

        class Streamer:
            origin = "avp"

            def __init__(self):
                self.index = 0
                self.closed = False

            def get_latest(self):
                index = min(self.index, 11)
                self.index += 1
                return {
                    "left_fingers": left[index],
                    "right_fingers": right[index],
                    "left_wrist": left_wrist[index],
                    "right_wrist": right_wrist[index],
                    "left_is_tracked": True,
                    "right_is_tracked": True,
                }

            def close(self):
                self.closed = True

        streamer = Streamer()
        live_source = VisionProInput("unused", "both", streamer=streamer)
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / "live.h5"
            args = app.build_parser().parse_args([
                "--headless", "--frames", "12", "--fps", "0",
                "--calibration-frames", "5", "--robots", "g1",
                "--record-h5", str(record),
            ])
            with patch.object(app, "_source", return_value=(live_source, False)):
                code = app.run(args)
            self.assertEqual(code, 0)
            self.assertTrue(streamer.closed)
            with h5py.File(record, "r") as handle:
                self.assertEqual(len(handle["timestamps"]), 12)
                self.assertEqual(handle["left_l21_angles"].shape, (12, 18))


if __name__ == "__main__":
    unittest.main()
