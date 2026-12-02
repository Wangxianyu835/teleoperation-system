from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_ffg_replay import calibration, sample, TARGETS
from teleoperation.applications.robot_control import preflight
from teleoperation.cli import build_parser, main
from teleoperation.data.robot_command_recording import load_robot_recording
from teleoperation.simulation.robot_output import RobotOutput


class SerialSnapshots:
    def __init__(self):
        self.started = self.closed = False
        self.index = 0

    def start(self):
        self.started = True

    def latest(self):
        if not self.started or self.closed:
            raise AssertionError("FFG snapshots require an open source")
        now = time.monotonic_ns()
        self.index += 1
        if self.index == 1:
            self.first_left = sample("left", now - 1_000_000, 20, 0.4)
            return {"left": self.first_left, "right": sample("right", now, 1, 0.4)}
        if self.index == 2:
            return {"left": self.first_left, "right": sample("right", now, 2, 0.6)}
        if self.index == 3:
            return {"left": sample("left", now, 21, 1.0, valid=False),
                    "right": sample("right", now - 2_000_000_000, 3, 1.0)}
        return {"left": sample("left", now, 0, 0.8)}

    def close(self):
        self.closed = True


class FFGRobotControlTests(unittest.TestCase):
    def test_requires_explicit_calibration_and_distinct_port_for_each_selected_side(self):
        base = ["robot", "control", "--source", "ffg", "--robot", "g1", "--parts", "hands"]
        with self.assertRaisesRegex(ValueError, "for each selected side"):
            preflight(build_parser().parse_args([*base, "--side", "left", "--left-port", "COM4"]))
        with self.assertRaisesRegex(ValueError, "distinct serial port"):
            preflight(build_parser().parse_args([
                *base, "--left-port", "COM4", "--right-port", "com4",
                "--left-calibration", "left.json", "--right-calibration", "right.json",
            ]))

    def test_rejects_swapped_calibration_before_opening_serial_or_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong_side.json"
            path.write_text(json.dumps(calibration("right")), encoding="utf-8")
            with (patch("teleoperation.inputs.ffg.LiveFFG") as source,
                  patch("teleoperation.simulation.robot_backends.SimulationGroup") as scene,
                  self.assertRaisesRegex(ValueError, "left FFG radians")):
                main(["robot", "control", "--source", "ffg", "--robot", "g1",
                      "--parts", "hands", "--side", "left", "--left-port", "COM4",
                      "--left-calibration", str(path), "--headless"])
            source.assert_not_called()
            scene.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_unified_entrypoint_drives_three_native_hands_and_records_holds(self):
        source = SerialSnapshots()
        measured = []
        submit = RobotOutput.submit

        def submit_and_read(output, frames, *, steps):
            receipt = submit(output, frames, steps=steps)
            self.assertEqual(len(receipt.steps), 1)
            measured.append(output.read_state())
            return receipt

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root / "commands.h5"
            args = ["robot", "control", "--source", "ffg", "--robots", *TARGETS, "--parts", "hands",
                    "--side", "both", "--headless", "--frames", "4", "--fps", "30",
                    "--ffg-age-ms", "1000", "--record-results", str(recording)]
            for side, port in (("left", "COM10"), ("right", "COM11")):
                path = root / f"{side}.json"
                path.write_text(json.dumps(calibration(side)), encoding="utf-8")
                args.extend([f"--{side}-port", port, f"--{side}-calibration", str(path)])
            stdout = io.StringIO()
            with (patch("teleoperation.inputs.ffg.LiveFFG", return_value=source) as live_ffg,
                  patch.object(RobotOutput, "submit", new=submit_and_read),
                  patch("teleoperation.applications.hand_backend.build_target_hand_retargeters") as landmarks,
                  redirect_stdout(stdout)):
                self.assertEqual(main(args), 0)
            live_ffg.assert_called_once()
            self.assertEqual(live_ffg.call_args.args[0], {"left": "COM10", "right": "COM11"})
            landmarks.assert_not_called()
            self.assertTrue(source.closed)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["physics_frames"], 4)
            self.assertEqual(report["ffg"]["sides"]["left"]["repeated_or_out_of_order"], 1)
            self.assertEqual(report["ffg"]["sides"]["left"]["invalid"], 1)
            self.assertEqual(report["ffg"]["sides"]["right"]["stale"], 1)
            accepted = load_robot_recording(recording, TARGETS)
            self.assertEqual(accepted.metadata["backend"], "ffg")
            frames = [batch for batch, _ in accepted.iter_frames()]
            for target in TARGETS:
                with self.subTest(target=target):
                    left = [batch[target].parts["left_hand"] for batch in frames]
                    right = [batch[target].parts["right_hand"] for batch in frames]
                    self.assertEqual([part.status for part in left], ["tracking", "holding", "holding", "tracking"])
                    self.assertEqual([part.status for part in right], ["tracking", "tracking", "holding", "holding"])
                    self.assertEqual(left[3].source_timebase, "ffg_host_monotonic_s")
                    np.testing.assert_array_equal(left[0].positions, left[2].positions)
                    np.testing.assert_array_equal(right[1].positions, right[3].positions)
                    self.assertGreater(float(np.max(np.abs(measured[-1][target]["left_hand"]
                                                           - measured[0][target]["left_hand"]))), 0.001)
