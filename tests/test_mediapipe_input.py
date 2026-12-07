"""Raw MediaPipe contracts and camera lifecycle without hardware dependencies."""

import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from teleoperation.inputs.mediapipe import MediaPipeCameraInput, parse_result


def hand(offset=0.0):
    return [NS(x=0.1 + i * 0.01 + offset, y=0.2, z=-0.03) for i in range(21)]


def world_hand(offset=0.0):
    return [
        NS(x=0.001 + i * 0.0001 + offset, y=-0.002, z=0.003)
        for i in range(21)
    ]


def result(labels=(), hands=None, world_hands=None):
    detected_hands = (
        [hand(i * 0.3) for i in range(len(labels))]
        if hands is None else hands
    )
    if world_hands is None:
        world_hands = [world_hand(i * 0.003) for i in range(len(labels))]
    return NS(
        hand_landmarks=detected_hands,
        handedness=[[NS(category_name=label)] for label in labels],
        hand_world_landmarks=world_hands,
    )


class RawMediaPipeParsingTests(unittest.TestCase):
    def test_no_hand_frame_still_has_timestamp_and_metadata(self):
        frame = parse_result(result(), 1234, {"frame_index": 0})
        self.assertIsNone(frame["left"])
        self.assertIsNone(frame["right"])
        self.assertEqual(frame["timestamp"], 1234)
        self.assertEqual(frame["metadata"], {
            "frame_index": 0, "source_landmark_space": "mediapipe_normalized",
            "timestamp_unit": "unix_ms",
        })

    def test_single_hand_mapping_preserves_raw_xyz(self):
        for label, side, missing in (("Left", "left", "right"), ("Right", "right", "left")):
            with self.subTest(label=label):
                raw = hand()
                frame = parse_result(result([label], [raw]), 1234)
                points = frame[side]
                self.assertEqual(points.shape, (21, 3))
                self.assertEqual(points.dtype, np.float32)
                self.assertTrue(np.isfinite(points).all())
                np.testing.assert_array_equal(points, np.array(
                    [[lm.x, lm.y, lm.z] for lm in raw], dtype=np.float32
                ))
                self.assertIsNone(frame[missing])

    def test_two_hands_use_labels_in_either_detection_order(self):
        for labels in (("Left", "Right"), ("Right", "Left")):
            with self.subTest(labels=labels):
                detected = result(labels)
                frame = parse_result(detected, 1234)
                for index, label in enumerate(labels):
                    points = frame[label.lower()]
                    self.assertEqual(points.shape, (21, 3))
                    self.assertEqual(points.dtype, np.float32)
                    self.assertTrue(np.isfinite(points).all())
                    np.testing.assert_array_equal(points, np.array(
                        [[lm.x, lm.y, lm.z] for lm in detected.hand_landmarks[index]],
                        dtype=np.float32,
                    ))

    def test_world_landmarks_are_opt_in_and_keep_metre_values(self):
        detected = result(["Right"], [hand()], [world_hand()])
        normalized = parse_result(detected, 1234)
        self.assertNotIn("world_right", normalized)

        frame = parse_result(detected, 1234, include_world=True)
        self.assertEqual(frame["world_right"].shape, (21, 3))
        self.assertEqual(frame["world_right"].dtype, np.float32)
        np.testing.assert_array_equal(
            frame["world_right"],
            np.array([[lm.x, lm.y, lm.z] for lm in world_hand()], dtype=np.float32),
        )
        self.assertEqual(
            frame["metadata"]["world_landmark_space"],
            "mediapipe_world_meters",
        )
        self.assertEqual(frame["metadata"]["world_length_unit"], "m")
        self.assertEqual(frame["metadata"]["world_origin"], "hand_geometric_center")

    def test_requested_world_landmarks_require_matching_data(self):
        missing = NS(
            hand_landmarks=[hand()],
            handedness=[[NS(category_name="Left")]],
        )
        with self.assertRaisesRegex(ValueError, "world landmarks"):
            parse_result(missing, 1, include_world=True)

    def test_wrong_landmark_counts_raise(self):
        for count in (0, 20, 22, 25):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "shape"):
                parse_result(result(["Left"], [[NS(x=0.1, y=0.2, z=0.3)] * count]), 1)

    def test_nonfinite_and_float32_overflow_raise(self):
        for value in (np.nan, np.inf, -np.inf, 1e100):
            for axis in ("x", "y", "z"):
                points = hand()
                setattr(points[7], axis, value)
                with self.subTest(value=value, axis=axis), self.assertRaisesRegex(ValueError, "finite"):
                    parse_result(result(["Right"], [points]), 1)

    def test_unknown_or_duplicate_handedness_raise(self):
        for labels in (("Unknown",), ("left",), ("Left", "Left"), ("Right", "Right")):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "handedness"):
                parse_result(result(labels), 1)

    def test_realtime_opt_in_drops_only_invalid_known_side_with_explicit_reason(self):
        for bad_side, labels in (("left", ("Left", "Right")), ("right", ("Right", "Left"))):
            for invalid in (hand()[:20], [NS(x=np.nan, y=0.1, z=0.2)] * 21):
                with self.subTest(side=bad_side):
                    detected = result(labels, [invalid, hand()])
                    frame = parse_result(detected, 1, invalid_hand_as_missing=True)
                    self.assertIsNone(frame[bad_side])
                    other = "right" if bad_side == "left" else "left"
                    self.assertEqual(frame[other].shape, (21, 3))
                    self.assertTrue(np.isfinite(frame[other]).all())
                    self.assertIn(bad_side, frame["metadata"]["invalid_reasons"])
                    with self.assertRaises(ValueError):
                        parse_result(detected, 1)

    def test_realtime_opt_in_does_not_guess_unknown_handedness(self):
        with self.assertRaisesRegex(ValueError, "handedness"):
            parse_result(result(["Unknown"]), 1, invalid_hand_as_missing=True)

    def test_realtime_duplicate_known_labels_invalidate_side_without_overwriting(self):
        for label in ("Left", "Right"):
            with self.subTest(label=label):
                frame = parse_result(result([label, label]), 1, invalid_hand_as_missing=True)
                self.assertIsNone(frame["left"])
                self.assertIsNone(frame["right"])
                self.assertIn("Duplicate handedness", frame["metadata"]["invalid_reasons"][label.lower()])
                # Even if the first duplicate was malformed, do not take the second.
                frame = parse_result(result([label, label], [hand()[:20], hand()]), 1,
                                     invalid_hand_as_missing=True)
                self.assertIsNone(frame[label.lower()])

    def test_malformed_results_raise_instead_of_returning_partial_data(self):
        missing_xyz = hand()
        missing_xyz[3] = NS(x=0.2, y=0.1)
        nonnumeric_xyz = hand()
        nonnumeric_xyz[3].z = "invalid"
        invalid_results = [
            None, NS(), NS(hand_landmarks=None, handedness=[]),
            NS(hand_landmarks=[hand()], handedness=[]),
            NS(hand_landmarks=[], handedness=[[NS(category_name="Left")]]),
            NS(hand_landmarks=[hand()], handedness=[[]]),
            NS(hand_landmarks=[hand()], handedness=[[NS()]]),
            result(["Left", "Right", "Left"]),
            result(["Left"], [missing_xyz]),
            result(["Left"], [nonnumeric_xyz]),
            result(["Left", "Right"], [hand(), hand()[:20]]),
        ]
        for index, detected in enumerate(invalid_results):
            with self.subTest(index=index), self.assertRaises(ValueError):
                parse_result(detected, 1)


class MediaPipeCameraLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.asset = Path(directory.name) / "hand_landmarker.task"
        self.asset.touch()
        self.pose_asset = Path(directory.name) / "pose_landmarker_lite.task"
        self.pose_asset.touch()
        self.bgr = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        self.cap = Mock()
        self.cap.isOpened.return_value = True
        self.cap.read.return_value = (True, self.bgr)
        self.landmarker = Mock()
        self.landmarker.detect_for_video.return_value = result()
        self.pose_landmarker = Mock()
        self.pose_landmarker.detect_for_video.return_value = NS(
            pose_landmarks=[], pose_world_landmarks=[]
        )
        self.cv2 = NS(
            VideoCapture=Mock(return_value=self.cap),
            CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_FPS=5,
            COLOR_BGR2RGB=99,
            cvtColor=Mock(side_effect=lambda frame, mode: frame[..., ::-1].copy()),
        )
        self.mp = NS(
            Image=Mock(side_effect=lambda **kwargs: NS(**kwargs)),
            ImageFormat=NS(SRGB="SRGB"),
            tasks=NS(
                BaseOptions=Mock(side_effect=lambda **kwargs: NS(**kwargs)),
                vision=NS(
                    RunningMode=NS(VIDEO="VIDEO"),
                    HandLandmarkerOptions=Mock(side_effect=lambda **kwargs: NS(**kwargs)),
                    HandLandmarker=NS(create_from_options=Mock(return_value=self.landmarker)),
                    PoseLandmarkerOptions=Mock(side_effect=lambda **kwargs: NS(**kwargs)),
                    PoseLandmarker=NS(create_from_options=Mock(return_value=self.pose_landmarker)),
                ),
            ),
        )
        modules = patch.dict(sys.modules, {"cv2": self.cv2, "mediapipe": self.mp})
        modules.start()
        self.addCleanup(modules.stop)

    def camera(self):
        camera = MediaPipeCameraInput(self.asset)
        self.addCleanup(camera.release)
        return camera

    def test_reference_camera_and_landmarker_settings(self):
        self.camera()
        self.cv2.VideoCapture.assert_called_once_with(0)
        self.assertEqual(self.cap.set.call_args_list, [
            unittest.mock.call(3, 640), unittest.mock.call(4, 480), unittest.mock.call(5, 30),
        ])
        options = self.mp.tasks.vision.HandLandmarker.create_from_options.call_args.args[0]
        self.assertEqual(options.base_options.model_asset_path, self.asset.name)
        self.assertEqual(options.running_mode, "VIDEO")
        self.assertEqual(options.num_hands, 2)
        # 手部模型的门槛单独调低（2026-12-06：相机-手掌-手臂共线时 MediaPipe 会
        # 整段丢手，手掌置信度掉到 0.5 以下；见 MIN_HAND_DET_CONF 的注释）。
        self.assertEqual(options.min_hand_detection_confidence, 0.35)
        self.assertEqual(options.min_hand_presence_confidence, 0.35)
        self.assertEqual(options.min_tracking_confidence, 0.35)

    def test_rgb_video_timestamp_and_frame_metadata(self):
        camera = self.camera()
        with patch("teleoperation.inputs.mediapipe.time.time", return_value=100.125):
            output = camera.next_frame()
        self.cv2.cvtColor.assert_called_once_with(self.bgr, 99)
        image, timestamp = self.landmarker.detect_for_video.call_args.args
        np.testing.assert_array_equal(image.data, self.bgr[..., ::-1])
        self.assertEqual(image.image_format, "SRGB")
        self.assertEqual(timestamp, 100125)
        self.assertEqual(output["timestamp"], timestamp)
        self.assertEqual(output["metadata"]["camera_index"], 0)
        self.assertEqual(output["metadata"]["frame_index"], 0)
        self.assertEqual(output["metadata"]["image_width"], 2)
        self.assertEqual(output["metadata"]["image_height"], 1)
        self.assertIsNone(output["left"])
        self.assertIsNone(output["right"])

    def test_first_frame_returns_a_raw_hand_without_window_or_transform(self):
        self.landmarker.detect_for_video.return_value = result(["Left"])
        output = self.camera().next_frame()
        self.assertEqual(output["left"].shape, (21, 3))
        np.testing.assert_array_equal(output["left"][0], np.array([0.1, 0.2, -0.03], dtype=np.float32))

    def test_next_frame_can_return_world_landmarks_from_the_same_result(self):
        self.landmarker.detect_for_video.return_value = result(
            ["Left"], [hand()], [world_hand()]
        )
        output = self.camera().next_frame(include_world=True)
        self.assertEqual(output["world_left"].shape, (21, 3))
        np.testing.assert_array_equal(
            output["world_left"][0],
            np.array([0.001, -0.002, 0.003], dtype=np.float32),
        )
        self.assertEqual(
            output["metadata"]["world_landmark_space"],
            "mediapipe_world_meters",
        )

    def test_image_preview_survives_world_and_pose_capture(self):
        from tests.test_pose_mediapipe import result as pose_result

        self.landmarker.detect_for_video.return_value = result(["Left"])
        self.pose_landmarker.detect_for_video.return_value = pose_result()
        camera = MediaPipeCameraInput(
            self.asset, include_image=True, pose_model_asset_path=self.pose_asset,
        )
        self.addCleanup(camera.release)
        output = camera.next_frame(include_world=True, include_pose=True)
        self.assertIs(output["image_bgr"], self.bgr)
        self.assertEqual(output["world_left"].shape, (21, 3))
        self.assertEqual(output["left_arm_world_keypoints"].shape, (3, 3))
        self.landmarker.detect_for_video.assert_called_once()
        self.pose_landmarker.detect_for_video.assert_called_once()
        self.assertEqual(
            self.landmarker.detect_for_video.call_args.args[1],
            self.pose_landmarker.detect_for_video.call_args.args[1],
        )

    def test_combined_observation_captures_once_with_same_image_and_timestamp(self):
        from tests.test_pose_mediapipe import result as pose_result
        self.landmarker.detect_for_video.return_value = result(["Left", "Right"])
        self.pose_landmarker.detect_for_video.return_value = pose_result()
        with MediaPipeCameraInput(self.asset, pose_model_asset_path=self.pose_asset) as camera:
            raw = camera.next_teleop_observation()
        self.cap.read.assert_called_once()
        hand_image, timestamp = self.landmarker.detect_for_video.call_args.args
        pose_image, pose_timestamp = self.pose_landmarker.detect_for_video.call_args.args
        self.assertIs(hand_image, pose_image)
        self.assertEqual(timestamp, pose_timestamp)
        self.assertEqual(raw.hands.timestamp, timestamp)
        self.assertEqual(raw.upper_body.timestamp, timestamp)
        self.assertEqual(raw.hands.metadata["frame_index"], 0)
        self.assertEqual(raw.hands.metadata["timestamp_unit"], "unix_ms")
        self.assertEqual(raw.upper_body.coordinate_frame, "mediapipe_pose_normalized")
        self.assertEqual(raw.hands.metadata["arm_world_space"], "mediapipe_pose_world_meters")
        np.testing.assert_allclose(raw.upper_body.world_arms["left"][:, 0], [1.1, 1.3, 1.5])
        np.testing.assert_allclose(raw.upper_body.world_arms["right"][:, 0], [1.2, 1.4, 1.6])
        np.testing.assert_array_equal(raw.hands.hands["left"], parse_result(result(["Left"]), timestamp)["left"])
        self.assertEqual(raw.hands.world_hands["right"].shape, (21, 3))

    def test_combined_invalid_side_is_none_and_other_side_recovers(self):
        from tests.test_pose_mediapipe import result as pose_result, pose_landmarks
        for failure in ("occluded", "nan", "no_world", "missing"):
            with self.subTest(failure=failure):
                pose = pose_landmarks()
                if failure == "occluded":
                    pose[11].visibility = 0.01
                elif failure == "nan":
                    pose[11].x = np.nan
                detection = pose_result(landmarks=[pose])
                if failure == "no_world":
                    detection = pose_result(world=False)
                elif failure == "missing":
                    detection = pose_result(landmarks=False, world=False)
                self.pose_landmarker.detect_for_video.side_effect = [detection, pose_result()]
                with MediaPipeCameraInput(self.asset, pose_model_asset_path=self.pose_asset) as camera:
                    raw = camera.next_teleop_observation()
                    self.assertFalse(raw.upper_body.valid["left"])
                    self.assertIsNone(raw.upper_body.arms["left"])
                    self.assertIsNone(raw.upper_body.world_arms["left"])
                    self.assertEqual(raw.upper_body.valid["right"], failure in ("occluded", "nan"))
                    raw.upper_body.validate()
                    recovered = camera.next_teleop_observation()
                    self.assertTrue(all(recovered.upper_body.valid.values()))

    def test_old_next_observation_remains_hand_only_and_world_is_opt_in(self):
        from teleoperation.contracts.observations import RawHandFrame
        camera = self.camera()
        self.landmarker.detect_for_video.return_value = result(["Left"])
        raw = camera.next_observation()
        self.assertIsInstance(raw, RawHandFrame)
        self.assertIsNone(raw.world_hands)
        self.pose_landmarker.detect_for_video.assert_not_called()
        self.assertEqual(camera.next_observation(include_world=True).world_hands["left"].shape, (21, 3))

    def test_invalid_hand_world_side_keeps_body_and_other_side_available(self):
        from tests.test_pose_mediapipe import result as pose_result
        detection = result(["Left", "Right"])
        detection.hand_world_landmarks[0][3].x = np.nan
        self.landmarker.detect_for_video.return_value = detection
        self.pose_landmarker.detect_for_video.return_value = pose_result()
        with MediaPipeCameraInput(self.asset, pose_model_asset_path=self.pose_asset,
                                  invalid_hand_as_missing=True) as camera:
            raw = camera.next_teleop_observation()
        self.assertIsNotNone(raw.hands.hands["left"])
        self.assertIsNone(raw.hands.world_hands["left"])
        self.assertIsNotNone(raw.hands.world_hands["right"])
        self.assertTrue(all(raw.upper_body.valid.values()))

    def test_pose_resources_close_even_if_hand_close_fails_and_camera_can_reopen(self):
        camera = MediaPipeCameraInput(self.asset, pose_model_asset_path=self.pose_asset)
        self.landmarker.close.side_effect = RuntimeError("close failed")
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            camera.release()
        self.pose_landmarker.close.assert_called_once()
        self.cap.release.assert_called_once()
        camera.release()
        self.landmarker.close.side_effect = None
        with MediaPipeCameraInput(self.asset, pose_model_asset_path=self.pose_asset):
            pass

    def test_next_frame_can_return_pose_arm_fields(self):
        from tests.test_pose_mediapipe import result as pose_result

        self.pose_landmarker.detect_for_video.return_value = pose_result()
        camera = MediaPipeCameraInput(
            self.asset,
            pose_model_asset_path=self.pose_asset,
        )
        output = camera.next_frame(include_pose=True)
        self.assertEqual(output["left_arm_keypoints"].shape, (3, 3))
        self.assertEqual(output["left_arm_world_keypoints"].shape, (3, 3))
        self.assertEqual(output["pose_visibility"].shape, (6,))
        self.assertTrue(output["left_arm_valid"])
        self.assertEqual(output["metadata"]["arm_world_origin"], "hip_midpoint")

    def test_realtime_invalid_hand_policy_keeps_camera_running_and_other_hand_valid(self):
        invalid = hand()
        invalid[3].x = np.nan
        self.landmarker.detect_for_video.side_effect = [result(["Left", "Right"], [invalid, hand()]), result(["Left", "Right"])]
        with MediaPipeCameraInput(self.asset, invalid_hand_as_missing=True) as camera:
            first = camera.next_frame()
            self.assertIsNone(first["left"])
            self.assertEqual(first["right"].shape, (21, 3))
            self.cap.release.assert_not_called()
            second = camera.next_frame()
            self.assertEqual(second["left"].shape, (21, 3))
            self.assertEqual(second["right"].shape, (21, 3))

    def test_repeated_or_backward_clock_keeps_video_timestamps_increasing(self):
        camera = self.camera()
        with patch("teleoperation.inputs.mediapipe.time.time", side_effect=[100, 100, 99, 101]):
            frames = [camera.next_frame() for _ in range(4)]
        self.assertEqual([frame["timestamp"] for frame in frames], [100000, 100001, 100002, 101000])
        self.assertEqual([frame["metadata"]["frame_index"] for frame in frames], [0, 1, 2, 3])

    def test_camera_open_failure_releases_capture(self):
        self.cap.isOpened.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Cannot open camera"):
            MediaPipeCameraInput(self.asset)
        self.cap.release.assert_called_once()
        self.mp.tasks.vision.HandLandmarker.create_from_options.assert_not_called()

    def test_landmarker_initialization_failure_releases_capture(self):
        self.mp.tasks.vision.HandLandmarker.create_from_options.side_effect = RuntimeError("model failure")
        with self.assertRaisesRegex(RuntimeError, "model failure"):
            MediaPipeCameraInput(self.asset)
        self.cap.release.assert_called_once()

    def test_missing_asset_does_not_open_camera(self):
        with self.assertRaises(FileNotFoundError):
            MediaPipeCameraInput(self.asset.with_name("missing.task"))
        self.cv2.VideoCapture.assert_not_called()

    def test_read_failures_release_both_resources(self):
        for read_result in ((False, None), (True, None), (True, np.empty((0, 0, 3), dtype=np.uint8))):
            with self.subTest(read_result=read_result):
                self.cap.release.reset_mock()
                self.landmarker.close.reset_mock()
                camera = self.camera()
                self.cap.read.return_value = read_result
                with self.assertRaisesRegex(RuntimeError, "Frame read failed"):
                    camera.next_frame()
                self.cap.release.assert_called_once()
                self.landmarker.close.assert_called_once()

    def test_detection_failure_releases_both_resources(self):
        camera = self.camera()
        self.landmarker.detect_for_video.side_effect = RuntimeError("detection failure")
        with self.assertRaisesRegex(RuntimeError, "detection failure"):
            camera.next_frame()
        self.cap.release.assert_called_once()
        self.landmarker.close.assert_called_once()

    def test_invalid_detection_releases_both_resources(self):
        camera = self.camera()
        self.landmarker.detect_for_video.return_value = result(["Unknown"])
        with self.assertRaises(ValueError):
            camera.next_frame()
        self.cap.release.assert_called_once()
        self.landmarker.close.assert_called_once()

    def test_context_exit_release_is_idempotent_and_closed_input_raises(self):
        camera = self.camera()
        with camera:
            camera.next_frame()
        camera.release()
        self.cap.release.assert_called_once()
        self.landmarker.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            camera.next_frame()

    def test_nonblocking_release_closes_landmarker_in_background(self):
        camera = self.camera()
        camera.release(wait_for_mediapipe=False)
        for _ in range(1000):
            if self.landmarker.close.called:
                break
            time.sleep(0.001)
        self.landmarker.close.assert_called_once()

    def test_fast_exit_release_can_skip_landmarker_cleanup(self):
        camera = self.camera()
        camera.release(wait_for_mediapipe=False, close_landmarker=False)
        self.landmarker.close.assert_not_called()

    def test_context_exception_releases_both_resources(self):
        with self.assertRaisesRegex(RuntimeError, "consumer failure"):
            with self.camera():
                raise RuntimeError("consumer failure")
        self.cap.release.assert_called_once()
        self.landmarker.close.assert_called_once()

    def test_landmarker_closes_even_if_capture_release_raises(self):
        camera = self.camera()
        self.cap.release.side_effect = RuntimeError("release failure")
        with self.assertRaisesRegex(RuntimeError, "release failure"):
            camera.release()
        self.landmarker.close.assert_called_once()
        camera.release()


if __name__ == "__main__":
    unittest.main()
