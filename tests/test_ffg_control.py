import importlib.util
import json
import logging
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "gloves" / "src")]

from ffg_capture.api import FFGSample
from ffg_capture.config import DeviceConfig
from ffg_capture.device import FFGConnectionError, FFGSource
from ffg_capture.frames import CHANNEL_NAMES, FFGChannelLayout
from teleoperation.retargeting.hand.ffg_mapping import FFGJointMapper, make_mapper
from teleoperation.robots.hand_spec import load_hand_spec


class FFGSerialTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("serial"), "pyserial is required")
    def test_reopen_after_waiting_for_pending_wireless_position_reply(self):
        from ffg_capture.transport.vendor import linkerforce

        version_frame = linkerforce.FrameHandler.pack_data(0x01, struct.pack("<IB", 20105, 1))
        position_frame = bytes.fromhex(
            "5d 05 2a 1a 52 55 58 1d 41 f3 57 80 48 bd 20 ad 28 65 7d ef 4b 80 21 07 26 "
            "61 7e 13 56 d0 1d 98 29 24 7d c2 55 37 21 03 27 99 7c 19 4e 5d"
        )
        sessions = []

        class WirelessSerial:
            def __init__(self, **kwargs):
                self.is_open = True
                self.reply = b""
                self.polls_before_reply = 0
                self.position_requests = 0
                self.second_position_requested = Event()
                self.commands = []
                self.overlapping_requests = 0
                self.closed_with_pending_reply = False
                sessions.append(self)

            @property
            def in_waiting(self):
                if self.polls_before_reply:
                    self.polls_before_reply -= 1
                    return 0
                return len(self.reply)

            def read(self, size):
                data, self.reply = self.reply[:size], self.reply[size:]
                return data

            def write(self, data):
                command = data[1]
                self.commands.append(command)
                if self.reply:
                    self.overlapping_requests += 1
                    return len(data)
                self.reply = version_frame if command == 0x01 else position_frame
                self.polls_before_reply = 10
                if command == 0x05:
                    self.position_requests += 1
                    if self.position_requests == 2:
                        self.second_position_requested.set()
                return len(data)

            def reset_input_buffer(self):
                self.reply = b""

            def reset_output_buffer(self):
                pass

            def close(self):
                self.closed_with_pending_reply = bool(self.reply)
                self.is_open = False

        config = DeviceConfig(port="COM18", side="right", baudrates=(1_000_000,))
        with patch.object(linkerforce.serial, "Serial", WirelessSerial):
            for _ in range(2):
                source = FFGSource(config, logging.getLogger(__name__))
                try:
                    source.start()
                    self.assertIsNotNone(source.read(timeout_s=0.5))
                    self.assertTrue(sessions[-1].second_position_requested.wait(0.5))
                finally:
                    source.stop()

        for session in sessions:
            self.assertEqual(session.commands, [0x01, 0x05, 0x05])
            self.assertEqual(session.overlapping_requests, 0)
            self.assertFalse(session.closed_with_pending_reply)
            self.assertFalse(session.is_open)

    @unittest.skipUnless(importlib.util.find_spec("serial"), "pyserial is required")
    def test_open_error_is_reported_through_the_vendor_log_callback(self):
        import serial

        logger = logging.getLogger(__name__)
        source = FFGSource(DeviceConfig(port="COM10", baudrates=(2_000_000,)), logger)
        self.addCleanup(source.stop)
        with (patch.object(serial, "Serial", side_effect=serial.SerialException("port unavailable")),
              self.assertLogs(logger, level="ERROR") as logs,
              self.assertRaises(FFGConnectionError) as raised):
            source.start()
        self.assertIn("port unavailable", logs.output[0])
        self.assertNotIn("CallbackLogger", str(raised.exception))


class FFGMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_hand_spec("l21", "left")

    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        directory = Path(temporary_directory.name)
        self.calibration_path = directory / "calibration.json"
        self.mapping_path = directory / "mapping.json"
        self.first_channel = CHANNEL_NAMES.index("index_root_flex")
        self.second_channel = CHANNEL_NAMES.index("middle_root_flex")
        self.open_angles = np.full(len(CHANNEL_NAMES), 1.0)
        self.open_angles[[self.first_channel, self.second_channel]] = [6.1, 3.0]
        self.fist_angles = self.open_angles.copy()
        self.fist_angles[[self.first_channel, self.second_channel]] = [0.3, 1.0]
        self.profile = {
            "schema_version": "ffg_l21_mapping_v1",
            "layout_id": FFGChannelLayout().layout_id,
            "hand_model": "l21",
            "side": "left",
            "bindings": [
                {"channel": "index_root_flex", "joint": "index_mcp_pitch", "fist_target_rad": 0.8},
                {"channel": "middle_root_flex", "joint": "middle_mcp_pitch", "fist_target_rad": 1.0},
            ],
        }

    def make_mapper(self):
        self.calibration_path.write_text(json.dumps({
            "schema_version": "ffg_raw_calibration_v2",
            "device": {"side": "left"},
            "unit": "rad",
            "channel_names": list(CHANNEL_NAMES),
            "anchors": {
                "open": {"stable": True, "positions_rad": self.open_angles.tolist()},
                "fist": {"stable": True, "positions_rad": self.fist_angles.tolist()},
            },
        }), encoding="utf-8")
        self.mapping_path.write_text(json.dumps(self.profile), encoding="utf-8")
        return FFGJointMapper(self.spec, self.calibration_path, self.mapping_path)

    def test_wrap_and_reverse_produce_named_targets_without_moving_other_joints(self):
        mapper = self.make_mapper()
        angles = self.open_angles.copy()
        angles[self.first_channel] = ((6.1 + 0.3 + 2 * np.pi) / 2) % (2 * np.pi)
        angles[self.second_channel] = 0.8
        result, fraction = mapper.map(FFGSample(2_000_000_000, 1, "left", angles))

        self.assertEqual(result.spec_hash, self.spec.spec_hash)
        self.assertEqual(result.joint_names, self.spec.independent_joint_names)
        self.assertEqual(result.timestamp, 2.0)
        expected = dict(zip(self.spec.independent_joint_names, self.spec.q_reference))
        expected.update(index_mcp_pitch=0.4, middle_mcp_pitch=1.0)
        np.testing.assert_allclose(result.positions, list(expected.values()), rtol=0, atol=1e-12)
        np.testing.assert_allclose(fraction, [0.5, 1.1], rtol=0, atol=1e-12)

    def test_default_l21_thumb_opposition_matches_on_both_sides(self):
        yaw_channel = CHANNEL_NAMES.index("thumb_rotation_side_1")
        index_tip_channel = CHANNEL_NAMES.index("index_tip_flex")
        open_angles = np.ones(len(CHANNEL_NAMES))
        commands = {}
        for side, direction in (("left", -1), ("right", 1)):
            fist_angles = open_angles + direction * 0.5
            calibration = {
                "schema_version": "ffg_raw_calibration_v2",
                "device": {"side": side},
                "unit": "rad",
                "channel_names": list(CHANNEL_NAMES),
                "anchors": {
                    "open": {"stable": True, "positions_rad": open_angles},
                    "fist": {"stable": True, "positions_rad": fist_angles},
                },
            }
            profile = ROOT / "gloves" / "configs" / f"ffg_l21_{side}_mapping.example.json"
            mapper = FFGJointMapper(load_hand_spec("l21", side), calibration, profile)
            opposed = open_angles.copy()
            opposed[yaw_channel] = fist_angles[yaw_channel]
            bending = opposed.copy()
            bending[index_tip_channel] += direction * 0.5 * 0.33 / 1.25
            for angles, expected_yaw in ((open_angles, 0.0), (opposed, 1.6), (bending, 1.0), (fist_angles, 0.75)):
                result, _ = mapper.map(FFGSample(0, 0, side, angles))
                self.assertAlmostEqual(result.named_positions()["thumb_cmc_yaw"], expected_yaw)
            commands[side] = result.named_positions()
            self.assertAlmostEqual(commands[side]["thumb_cmc_pitch"], 0.45)
            self.assertAlmostEqual(commands[side]["thumb_mcp"], 0.75)
            self.assertAlmostEqual(commands[side]["thumb_ip"], 0.87)
        self.assertEqual(commands["left"], commands["right"])

    def test_right_opose_span_drives_full_thumb_yaw_only_with_extended_fingers(self):
        yaw_channel = CHANNEL_NAMES.index("thumb_rotation_side_1")
        open_angles = np.zeros(len(CHANNEL_NAMES))
        fist_angles = np.ones(len(CHANNEL_NAMES))
        opose_angles = fist_angles.copy()
        opose_angles[yaw_channel] = 0.8
        calibration = {
            "schema_version": "ffg_raw_calibration_v2",
            "device": {"side": "right"},
            "unit": "rad",
            "channel_names": list(CHANNEL_NAMES),
            "anchors": {
                name: {"stable": True, "positions_rad": angles}
                for name, angles in (("open", open_angles), ("opose", opose_angles), ("fist", fist_angles))
            },
        }
        profile = ROOT / "gloves" / "configs" / "ffg_l21_right_mapping.example.json"
        spec = load_hand_spec("l21", "right")
        mapper = FFGJointMapper(spec, calibration, profile)
        extended = open_angles.copy()
        extended[yaw_channel] = 0.8
        result, fractions = mapper.map(FFGSample(0, 0, "right", extended))
        self.assertAlmostEqual(result.named_positions()["thumb_cmc_yaw"], 1.6)
        self.assertAlmostEqual(fractions[mapper.channels.index("thumb_rotation_side_1")], 0.8)

        closed, _ = mapper.map(FFGSample(0, 0, "right", opose_angles))
        del calibration["anchors"]["opose"]
        with self.assertLogs("teleoperation.retargeting.hand.ffg_mapping", level="WARNING"):
            legacy_mapper = FFGJointMapper(spec, calibration, profile)
        legacy_extended, _ = legacy_mapper.map(FFGSample(0, 0, "right", extended))
        legacy_closed, _ = legacy_mapper.map(FFGSample(0, 0, "right", opose_angles))
        self.assertAlmostEqual(legacy_extended.named_positions()["thumb_cmc_yaw"], 1.28)
        np.testing.assert_allclose(closed.positions, legacy_closed.positions, atol=1e-12, rtol=0)

    def test_native_thumb_opposition_reduces_travel_as_either_finger_bends(self):
        endpoints = {
            "h1_2": ((1.0, 0.4), (1.0, 0.4)),
            "gr1_t2": ((-1.55, -1.4), (-1.55, -1.4)),
            "g1": ((-0.8, -0.4), (0.8, 0.4)),
        }
        yaw_channel = CHANNEL_NAMES.index("thumb_rotation_side_1")
        for model, targets in endpoints.items():
            for side, input_direction, (full_yaw, flexed_yaw) in zip(("left", "right"), (-1, 1), targets):
                with self.subTest(model=model, side=side):
                    open_angles = np.ones(len(CHANNEL_NAMES))
                    fist_angles = open_angles + input_direction * 0.5
                    calibration = {
                        "schema_version": "ffg_raw_calibration_v2",
                        "device": {"side": side},
                        "unit": "rad",
                        "channel_names": list(CHANNEL_NAMES),
                        "anchors": {
                            "open": {"stable": True, "positions_rad": open_angles},
                            "fist": {"stable": True, "positions_rad": fist_angles},
                        },
                    }
                    spec = load_hand_spec(model, side)
                    mapper = make_mapper(spec, calibration)
                    yaw = mapper.joints[mapper.channels.index("thumb_rotation_side_1")]
                    opposed = open_angles.copy()
                    opposed[yaw_channel] = fist_angles[yaw_channel]

                    def yaw_at(angles):
                        result, _ = mapper.map(FFGSample(0, 0, side, angles))
                        return result.named_positions()[yaw]

                    self.assertAlmostEqual(yaw_at(open_angles), 0.0)
                    self.assertAlmostEqual(yaw_at(opposed), full_yaw)
                    flexed = fist_angles.copy()
                    flexed[CHANNEL_NAMES.index("thumb_flex_2")] = open_angles[CHANNEL_NAMES.index("thumb_flex_2")]
                    self.assertAlmostEqual(yaw_at(flexed), flexed_yaw)
                    segment = "tip" if model == "g1" else "root"
                    for finger in ("index", "middle"):
                        channel = CHANNEL_NAMES.index(f"{finger}_{segment}_flex")
                        bending = opposed.copy()
                        bending[channel] += input_direction * 0.5 * 0.25
                        self.assertLess(abs(flexed_yaw), abs(yaw_at(bending)))
                        self.assertLess(abs(yaw_at(bending)), abs(full_yaw))
                        bending[channel] = fist_angles[channel]
                        self.assertAlmostEqual(yaw_at(bending), flexed_yaw)

    def test_gr1_distinguishes_thumb_targets_for_wrap_grasp_and_index_pinch(self):
        for side, sign in (("left", -1), ("right", 1)):
            with self.subTest(side=side):
                spec = load_hand_spec("gr1_t2", side)
                open_angles = np.ones(len(CHANNEL_NAMES))
                fist_angles = open_angles + sign * 0.5
                opose_angles = fist_angles.copy()
                opose_angles[CHANNEL_NAMES.index("thumb_rotation_side_1")] = 1 + sign * 0.4
                opose_angles[CHANNEL_NAMES.index("thumb_flex_2")] = 1 + sign * 0.2
                calibration = {
                    "schema_version": "ffg_raw_calibration_v2",
                    "device": {"side": side},
                    "unit": "rad",
                    "channel_names": list(CHANNEL_NAMES),
                    "anchors": {
                        name: {"stable": True, "positions_rad": angles}
                        for name, angles in (("open", open_angles), ("opose", opose_angles),
                                             ("fist", fist_angles))
                    },
                }
                mapper = make_mapper(spec, calibration)
                prefix = side[0].upper()
                yaw_name = f"{prefix}_thumb_proximal_yaw_joint"
                pitch_name = f"{prefix}_thumb_proximal_pitch_joint"
                pinch_angles = open_angles.copy()
                for channel, closure in (("thumb_rotation_side_1", 0.85),
                                         ("thumb_flex_2", 0.49), ("index_root_flex", 0.65)):
                    pinch_angles[CHANNEL_NAMES.index(channel)] += sign * 0.5 * closure
                pinch_yaw, pinch_pitch = (-0.56, 0.74) if side == "left" else (-0.45, 0.85)
                wrap_angles = fist_angles.copy()
                wrap_angles[CHANNEL_NAMES.index("thumb_flex_2")] = 1 + sign * 0.5 * 0.49
                for angles, yaw_target, pitch_target in (
                    (open_angles, 0.0, 0.0), (wrap_angles, -1.74, 0.70),
                    (fist_angles, -1.74, 0.77),
                    (pinch_angles, pinch_yaw, pinch_pitch),
                ):
                    result, _ = mapper.map(FFGSample(0, 0, side, angles))
                    named = result.named_positions()
                    self.assertAlmostEqual(named[yaw_name], yaw_target)
                    self.assertAlmostEqual(named[pitch_name], pitch_target)

    def test_invalid_status_and_wrong_side_cannot_produce_joint_targets(self):
        mapper = self.make_mapper()
        result, fraction = mapper.map(
            FFGSample(1, 0, "left", self.open_angles, status="disconnected")
        )
        self.assertFalse(result.valid)
        self.assertIsNone(result.positions)
        self.assertIsNone(fraction)
        with self.assertRaisesRegex(ValueError, "Expected a left FFG sample"):
            mapper.map(FFGSample(2, 1, "right", self.open_angles))

    def test_rejects_binding_beyond_robot_limit_and_degenerate_calibration(self):
        binding = self.profile["bindings"][0]
        binding["fist_target_rad"] = 10.0
        with self.assertRaisesRegex(ValueError, "fit URDF limits"):
            self.make_mapper()
        binding["fist_target_rad"] = 0.8
        self.fist_angles[self.first_channel] = self.open_angles[self.first_channel]
        with self.assertRaisesRegex(ValueError, "below 0.05 rad"):
            self.make_mapper()

    def test_optional_flat_thumb_calibration_keeps_reference_and_other_bindings(self):
        self.profile["bindings"].append({
            "channel": "thumb_tip_4", "joint": "thumb_ip", "fist_target_rad": 0.6,
            "hold_reference_on_small_span": True,
        })
        with self.assertLogs("teleoperation.retargeting.hand.ffg_mapping", level="WARNING") as logs:
            mapper = self.make_mapper()
        self.assertIn("holding thumb_ip at reference", logs.output[0])
        angles = self.fist_angles.copy()
        angles[CHANNEL_NAMES.index("thumb_tip_4")] = 2.0
        result, progress = mapper.map(FFGSample(1, 0, "left", angles))
        self.assertEqual(result.named_positions()["thumb_ip"], 0.0)
        self.assertEqual(result.named_positions()["index_mcp_pitch"], 0.8)
        np.testing.assert_allclose(progress, [1.0, 1.0], rtol=0, atol=1e-12)
