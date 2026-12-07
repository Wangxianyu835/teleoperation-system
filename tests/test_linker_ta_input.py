import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "gloves" / "src")]

from teleoperation.applications.ffg_ta_teleop import update_part
from teleoperation.contracts.robot_control import RobotPartCommand
from teleoperation.inputs.linker_ta import TA_NAMES, decode_joint_state
from teleoperation.retargeting.arm.linker_ta_mapping import LinkerTAArmMapper


class LinkerTAInputTests(unittest.TestCase):
    def setUp(self):
        self.names = TA_NAMES["right"] + TA_NAMES["left"]
        self.message = SimpleNamespace(
            name=self.names, position=np.arange(14) / 10,
            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
        )
        self.clock = dict(ros_now_ns=1_015_000_000, received_ns=3_000_000_000,
                          sequence=5, max_age_ns=100_000_000)

    def test_decode_shuffled_axes_and_age_using_ros_stamp(self):
        sample = decode_joint_state(self.message, **self.clock)
        self.assertEqual(sample.positions_rad["joint51"], 0)
        self.assertEqual(sample.positions_rad["joint61"], 0.7)
        self.assertEqual(sample.host_time_ns, 2_985_000_000)

    def test_reject_incomplete_nonfinite_future_or_stale_snapshots(self):
        variants = (
            (self.names[:-1], self.message.position, {}),
            (self.names, np.full(14, np.nan), {}),
            (self.names, self.message.position, {"ros_now_ns": 999_999_999}),
            (self.names, self.message.position, {"ros_now_ns": 1_150_000_000}),
        )
        for names, q, clock in variants:
            with self.subTest(names=len(names), clock=clock), self.assertRaises(ValueError):
                self.message.name, self.message.position = names, q
                decode_joint_state(self.message, **{**self.clock, **clock})

    def test_explicit_axis_map_respects_sign_zero_name_and_limits(self):
        spec = SimpleNamespace(parts={})
        mapping = {"schema": "linker_ta_tron2a_v1", "source": "linker_ta_v2_ros_joint_states_rad"}
        for side in TA_NAMES:
            targets = tuple(f"{side}_{axis}" for axis in range(7))
            spec.parts[f"{side}_arm"] = SimpleNamespace(joint_names=targets, limits=[(-0.3, 0.3)] * 7)
            mapping[side] = list(reversed([
                dict(source=source, target=target, source_zero_rad=0.1, target_zero_rad=0.0, gain=-1)
                for source, target in zip(TA_NAMES[side], targets)
            ]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.json"
            path.write_text(json.dumps(mapping), encoding="utf-8")
            mapper = LinkerTAArmMapper(spec, path)
            sample = decode_joint_state(self.message, **self.clock)
            np.testing.assert_allclose(mapper.map(sample, "right"), [0.1, 0, -0.1, -0.2, -0.3, -0.3, -0.3])

    def test_live_rate_limit_preserves_provenance_and_expires(self):
        old = RobotPartCommand(("a",), [0], None, "none", False, "initialized")
        times = dict(origin_ns=0, ttl_ns=100, stamp_ns=10, sequence=1, dt=0.1, speeds=np.ones(1))
        first = update_part(old, np.ones(1), now_ns=20, **times)
        second = update_part(first, np.ones(1), now_ns=30, **times)
        self.assertTrue(first.source_is_new)
        self.assertFalse(second.source_is_new)
        np.testing.assert_allclose(first.positions, [0.1])
        np.testing.assert_allclose(second.positions, [0.2])
        self.assertIsNone(update_part(second, np.ones(1), now_ns=111, **times))
