from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_ffg_replay import TARGETS, calibration, sample
from teleoperation.cli import main
from teleoperation.data.robot_command_recording import load_robot_recording
from teleoperation.inputs.linker_ta_can import LinkerTACANReplay, LinkerTACANSource, decode_poll
from teleoperation.retargeting.arm.linker_ta_mapping import NativeLinkerTAArmMapper
from teleoperation.simulation.robot_output import RobotOutput


ROOT = Path(__file__).resolve().parents[1]


def block(values):
    return b"".join(value.to_bytes(2, "big", signed=True) for value in values)


def make_poll(stamp, *, left=None, right=None, right_pitch=0):
    frames = []
    for first, angle in ((0x65, left), (0x67, right)):
        if angle is not None:
            pitch = right_pitch if first == 0x67 else 0
            frames.extend([
                [first + 1, stamp + 1, block([0, 0, 0]).hex() + "00"],
                [first, stamp + 2, block([pitch, 0, 0, angle]).hex()],
            ])
    return json.dumps(dict(request_ns=stamp, finished_ns=stamp + 3, frames=frames))


class LinkerTACANTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_live_pushcube_uses_lta_motion_and_reports_the_physics_result(self):
        class OpenGloves:
            def start(self):
                self.seq = 0

            def latest(self):
                self.seq += 1
                return {side: sample(side, time.monotonic_ns(), self.seq, 0.)
                        for side in ("left", "right")}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = json.loads((ROOT / "configs/lta/h1_2-dual-elbow-hanging.json").read_text())
            for side in ("left", "right"):
                for row in profile[side]:
                    if row.get("enabled", True):
                        row["source_zero_rad"] = 0.
            profile["right"].append({
                "source": "joint51", "target": "right_shoulder_pitch_joint",
                "source_zero_rad": 0., "gain": -1.,
            })
            mapping = root / "map.json"
            mapping.write_text(json.dumps(profile), encoding="utf-8")
            lta = root / "ta.jsonl"
            lta.write_text("\n".join(
                make_poll(frame * 33_333_333, left=0, right=0,
                          right_pitch=round(372 * min(1, max(0, frame - 8) / 48)))
                for frame in range(96)
            ), encoding="utf-8")
            report_path = root / "report.json"
            args = ["robot", "control", "--robot", "h1_2", "--task", "pushcube", "--source", "ffg",
                    "--headless", "--frames", "95", "--fps", "0", "--ta-replay", str(lta),
                    "--ta-map", "h1_2", str(mapping), "--report", str(report_path)]
            for side, port in (("left", "COM10"), ("right", "COM11")):
                local = root / f"{side}.json"
                local.write_text(json.dumps(calibration(side)), encoding="utf-8")
                args.extend([f"--{side}-port", port, f"--{side}-calibration", str(local)])
            stamps = iter(range(0, 96 * 33_333_333, 33_333_333))
            with (patch("teleoperation.inputs.ffg.LiveFFG", return_value=OpenGloves()),
                  patch("teleoperation.applications.robot_control.monotonic_ns",
                        side_effect=lambda: next(stamps)),
                  redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                self.assertEqual(main(args), 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["physics_frames"], 95)
            self.assertEqual(report["task"]["name"], "pushcube")
            self.assertTrue(report["task"]["success"])
            self.assertGreater(report["task"]["completion_s"], 0.35)
            self.assertLessEqual(report["task"]["final_distance_xy_m"], 0.045)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_guided_recording_waits_for_selected_side_and_prompts_for_selected_action(self):
        class CAN:
            def __init__(self, side):
                self.side = side

            def start(self):
                pass

            def latest(self, now_ns):
                if now_ns < 4_000_000_000:
                    other_side = "right" if self.side == "left" else "left"
                    return {other_side: SimpleNamespace(fault_mask=0, host_time_ns=now_ns)}
                return {self.side: SimpleNamespace(fault_mask=None, host_time_ns=now_ns)}

            def close(self):
                pass

            def summary(self):
                return {}

        cases = (
            ("left", "elbow", (), "慢慢弯曲左肘", "慢慢伸回左肘"),
            ("left", "shoulder-pitch", ("--ta-calibration-action", "shoulder-pitch"),
             "慢慢向前抬起左臂", "慢慢放下左臂"),
            ("right", "shoulder-pitch", ("--ta-calibration-action", "shoulder-pitch"),
             "慢慢向前抬起右臂", "慢慢放下右臂"),
        )
        for side, action, options, move_out, move_back in cases:
            with self.subTest(side=side, action=action), tempfile.TemporaryDirectory() as directory:
                clock = iter(range(0, 20_000_000_000, 1_000_000_000))
                path = Path(directory) / "recording.jsonl"
                stdout, stderr = io.StringIO(), io.StringIO()
                with (patch("teleoperation.applications.robot_control.monotonic_ns",
                            side_effect=lambda: next(clock)),
                      patch.object(LinkerTACANSource, "from_adapter", return_value=CAN(side)),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    self.assertEqual(main([
                        "robot", "control", "--source", "ffg", "--robot", "h1_2", "--parts", "arms",
                        "--side", side, "--headless", "--fps", "0", "--ta-can", "fake", "0",
                        "--ta-record", str(path), *options,
                    ]), 0)
                self.assertTrue(path.is_file())
                report = json.loads(stdout.getvalue())
                self.assertEqual(report["ta"]["capture_guide"], {
                    "action": action, "side": side, "complete": True,
                    "stage_starts_ns": [i * 1_000_000_000 for i in range(4, 15, 2)],
                })
                prompts = stderr.getvalue()
                self.assertEqual(prompts.count(move_out), 2)
                self.assertEqual(prompts.count(move_back), 2)
                self.assertIn("录制完成。文件已保存", prompts)

    def test_live_poll_discards_queued_frames_sends_query_and_records_the_result(self):
        recording = io.StringIO()

        def message(can_id, data):
            return SimpleNamespace(arbitration_id=can_id, data=data, is_extended_id=False,
                                   is_remote_frame=False, is_error_frame=False, is_fd=False)

        class Bus:
            def __init__(self):
                self.queue = iter((message(0x65, b""), None))

            def recv(self, timeout):
                return next(self.queue, None)

            def send(self, query, timeout):
                self.sent = query
                self.queue = iter((message(0x65, block([0, 0, 0, 111])),
                                   message(0x66, block([0, 0, 0]) + b"\x00")))

        bus = Bus()
        clock = iter(range(1000, 1200))
        source = LinkerTACANSource(lambda: bus, 0x04, rate_hz=10, timeout_ms=10,
                                  recording=recording, clock=lambda: next(clock))
        source._poll(bus)
        self.assertEqual(bus.sent, 0x04)
        self.assertEqual(source.summary(), {"polls": 1, "left_complete": 1, "right_incomplete": 1})
        actual = source.latest(1100)["left"]
        self.assertAlmostEqual(actual.positions_rad["joint64"], math.radians(11.1))
        recording.seek(0)
        replay = LinkerTACANReplay(recording)
        replay.latest(10_000)
        decoded = replay.latest(10_200)
        self.assertEqual(decoded["left"].positions_rad, actual.positions_rad)

    def test_decode_out_of_order_and_independent_loss_with_fault_status(self):
        frames = [
            (0x66, 201, block([90, 1800, -90]) + b"\x04\xff"),
            (0x65, 202, block([-125, 25, 0, 900])),
            (0x68, 203, block([0, 0, 0])),
        ]
        samples = decode_poll(frames, sequence=7)
        self.assertEqual(set(samples), {"left"})
        left = samples["left"]
        self.assertEqual((left.host_time_ns, left.sequence, left.fault_mask), (201, 7, 4))
        self.assertAlmostEqual(left.positions_rad["joint61"], math.radians(-12.5))
        self.assertAlmostEqual(left.positions_rad["joint66"], -math.pi)
        frames.extend([(0x65, 204, b""), (0x67, 205, block([0]*4))])
        samples = decode_poll(frames, sequence=8)
        self.assertEqual(set(samples), {"right"})
        self.assertIsNone(samples["right"].fault_mask)

    def test_replay_respects_poll_time_and_removes_a_missing_side(self):
        source = LinkerTACANReplay([
            make_poll(500, left=100, right=100),
            make_poll(550, right=-200),
        ])
        self.assertEqual(source.latest(1000), {})
        both = source.latest(1003)
        self.assertEqual(set(both), {"left", "right"})
        self.assertEqual(both["left"].host_time_ns, 1001)
        self.assertEqual(set(source.latest(1052)), {"left", "right"})
        right = source.latest(1053)
        self.assertEqual(set(right), {"right"})
        self.assertAlmostEqual(right["right"].positions_rad["joint54"], math.radians(-20))

    def test_native_mapping_takes_the_small_delta_across_the_encoder_boundary(self):
        spec = SimpleNamespace(robot_id="g1", parts={"left_arm": SimpleNamespace(
            joint_names=("left_elbow_joint", "left_wrist_roll_joint"), limits=((-2, 2), (-1, 1)),
        )})
        profile = {
            "schema": "linker_ta_native_v1", "source": "linker_ta_can_device_rad", "robot": "g1",
            "left": [{"source": "joint64", "target": "left_elbow_joint",
                      "source_zero_rad": math.radians(179), "gain": -1}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            path.write_text(json.dumps(profile))
            mapper = NativeLinkerTAArmMapper(spec, path)
        normalized = SimpleNamespace(positions_rad={"joint64": math.radians(-179)})
        q, clipped = mapper.map(normalized, "left", np.array([0.8, 0.5]))
        np.testing.assert_allclose(q, [0.8 - math.radians(2), 0.5])
        self.assertEqual(clipped, 0)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_three_hanging_profiles_start_at_rest_and_use_it_for_first_can_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = root / "can.jsonl"
            capture.write_text("\n".join((
                make_poll(0, left=-47, right=-19),
                make_poll(40_000_000, left=-77, right=11),
                make_poll(115_000_000),
            )), encoding="utf-8")
            recording = root / "commands.h5"
            args = ["robot", "control", "--source", "ffg", "--robots", *TARGETS,
                    "--parts", "arms", "--side", "both", "--headless", "--frames", "6",
                    "--ta-replay", str(capture), "--record-results", str(recording)]
            profiles = {}
            for model in TARGETS:
                path = ROOT / "configs" / "lta" / f"{model}-dual-elbow-hanging.json"
                profiles[model] = json.loads(path.read_text(encoding="utf-8"))
                args.extend(["--ta-map", model, str(path)])
            initial = {}
            write = RobotOutput.submit

            def capture_initial(output, frames, *, steps):
                if not initial:
                    initial.update(output.read_state())
                return write(output, frames, steps=steps)

            # Drive deterministic 30 ms control ticks without changing the replay adapter.
            clock = iter(range(0, 210_000_000, 30_000_000))
            with (patch("teleoperation.applications.robot_control.monotonic_ns",
                        side_effect=lambda: next(clock)),
                  patch.object(RobotOutput, "submit", new=capture_initial), redirect_stdout(io.StringIO())):
                self.assertEqual(main([*args, "--fps", "0"]), 0)
            accepted = load_robot_recording(recording, TARGETS)
            frames = [batch for batch, _ in accepted.iter_frames()]
            self.assertEqual(len(frames), 6)
            for model, profile in profiles.items():
                self.assertEqual(accepted.metadata["execution_config"][model]["arm_rest_pose_rad"],
                                 profile["rest_pose_rad"])
                for side in ("left", "right"):
                    with self.subTest(model=model, side=side):
                        key = f"{side}_arm"
                        commands = [batch[model].parts[key] for batch in frames]
                        rest = profile["rest_pose_rad"][side]
                        for name, angle in rest.items():
                            self.assertAlmostEqual(initial[model][key][commands[0].joint_names.index(name)], angle)
                        self.assertEqual([p.status for p in commands[:5]],
                                         ["initialized", "tracking", "tracking", "tracking", "holding"])
                        np.testing.assert_allclose(commands[0].positions, initial[model][key])
                        np.testing.assert_allclose(commands[1].positions, initial[model][key])
                        elbow = commands[0].joint_names.index(profile[side][0]["target"])
                        self.assertLess(commands[3].positions[elbow], commands[1].positions[elbow])
                        np.testing.assert_allclose(commands[4].positions, commands[3].positions)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["robot", "replay", "--robots", *TARGETS, "--headless",
                                       "--input", str(recording)]), 0)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "PyBullet is required")
    def test_three_robots_replay_arms_while_live_ffg_path_drives_both_hands(self):
        class Gloves:
            def start(self):
                self.seq = 0

            def latest(self):
                self.seq += 1
                return {side: sample(side, time.monotonic_ns(), self.seq, min(self.seq / 18, 1))
                        for side in ("left", "right")}

            def close(self):
                pass

        actual = []
        submit = RobotOutput.submit

        def record_actual(output, frames, *, steps):
            receipt = submit(output, frames, steps=steps)
            self.assertEqual(len(receipt.steps), 1)
            actual.append(output.read_state())
            return receipt

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lta = root / "ta.jsonl"
            lta.write_text("\n".join(
                make_poll(i * 25_000_000, left=250 if not 6 <= i < 15 else None, right=-250)
                for i in range(28)
            ), encoding="utf-8")
            recording = root / "commands.h5"
            args = ["robot", "control", "--source", "ffg", "--robots", *TARGETS, "--parts", "both",
                    "--headless", "--frames", "20", "--fps", "0", "--ta-replay", str(lta),
                    "--record-results", str(recording)]
            for model in TARGETS:
                profile = json.loads((ROOT / "configs" / "lta" / f"{model}.example.json").read_text())
                for side in ("left", "right"):
                    profile[side][3].update(enabled=True, source_zero_rad=0,
                                            gain=-1 if model == "gr1_t2" else 1)
                local = root / f"{model}.json"
                local.write_text(json.dumps(profile), encoding="utf-8")
                args.extend(["--ta-map", model, str(local)])
            for side, port in (("left", "COM10"), ("right", "COM11")):
                local = root / f"{side}.json"
                local.write_text(json.dumps(calibration(side)), encoding="utf-8")
                args.extend([f"--{side}-port", port, f"--{side}-calibration", str(local)])

            stdout = io.StringIO()
            clock = iter(range(0, 21 * 33_000_000, 33_000_000))
            with (patch("teleoperation.inputs.ffg.LiveFFG", return_value=Gloves()),
                  patch("teleoperation.applications.robot_control.monotonic_ns",
                        side_effect=lambda: next(clock)),
                  patch.object(RobotOutput, "submit", new=record_actual), redirect_stdout(stdout)):
                self.assertEqual(main(args), 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["arm_mode"], "lta-can-joints")
            self.assertGreater(report["ta"]["polls_replayed"], 15)
            accepted = load_robot_recording(recording, TARGETS)
            frames = [batch for batch, _ in accepted.iter_frames()]
            for model in TARGETS:
                with self.subTest(model=model):
                    parts = [batch[model].parts for batch in frames]
                    held = [i for i, p in enumerate(parts) if p["left_arm"].status == "holding"]
                    self.assertTrue(held)
                    self.assertTrue(any(p["left_arm"].status == "tracking" for p in parts[held[-1] + 1:]))
                    for index in held:
                        self.assertEqual(parts[index]["right_arm"].status, "tracking")
                        self.assertEqual(parts[index]["left_hand"].status, "tracking")
                        self.assertEqual(parts[index]["right_hand"].status, "tracking")
                        np.testing.assert_allclose(parts[index]["left_arm"].positions,
                                                   parts[index - 1]["left_arm"].positions)
                    for key in ("left_arm", "right_arm", "left_hand", "right_hand"):
                        self.assertGreater(float(np.max(np.abs(actual[-1][model][key] - actual[0][model][key]))),
                                           0.005)
