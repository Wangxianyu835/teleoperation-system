from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from teleoperation.applications.lta_calibration import SCHEMA, STEPS
from teleoperation.cli import main
from teleoperation.inputs.linker_ta_can import LinkerTACANReplay, LinkerTACANSource


class CalibrationCAN:
    def __init__(self, recording):
        self.recording = recording
        self.time_ns = 0
        self.current_file = None
        self.closed = False

    def start(self):
        pass

    def close(self):
        self.closed = True

    def advance(self, seconds):
        self.time_ns += round(seconds * 1e9)

    def latest(self, now_ns):
        handle = self.recording.file
        stamp = self.time_ns
        if handle is not self.current_file:
            self.current_file, self.started = handle, stamp
        frames = []
        for side, first in (("left", 0x65), ("right", 0x67)):
            values = [0] * 7
            if handle is not None and Path(handle.name).name.startswith(side + "-"):
                elapsed = (stamp - self.started) / 1e9
                for index, action in enumerate(("shoulder-pitch", "shoulder-roll", "shoulder-yaw", "elbow",
                                                 "forearm-twist", "wrist-pitch", "wrist-deviation")):
                    if f"-{action}-" in Path(handle.name).name:
                        if 2.4 <= elapsed < 3.8 or 6.4 <= elapsed < 7.8:
                            values[index] = (1 if side == "left" else -1) * 240
                        if action == "elbow" and Path(handle.name).name == "left-elbow-001.jsonl":
                            values[index] = 0
            frames.extend([
                [first, stamp, _block(values[:4])],
                [first + 1, stamp, _block(values[4:]) + "00"],
            ])
        from teleoperation.inputs.linker_ta_can import decode_poll
        samples = decode_poll([(can_id, t, bytes.fromhex(data)) for can_id, t, data in frames], stamp)
        self.recording.write(json.dumps({
            "request_ns": stamp, "finished_ns": stamp, "frames": frames,
            "positions_rad": {side: sample.positions_rad for side, sample in samples.items()},
        }) + "\n")
        return samples


def _block(values):
    return b"".join(value.to_bytes(2, "big", signed=True) for value in values).hex()


class LTACalibrationSessionTests(unittest.TestCase):
    def test_bent_elbow_actions_review_with_the_exported_zero_and_rest_pose(self):
        model = "h1_2"
        actions = {"shoulder-yaw": 3, "forearm-twist": 5, "wrist-pitch": 6, "wrist-deviation": 7}
        state = {
            "schema": SCHEMA, "reuse_elbows": False, "confirmed": {}, "accepted": {},
            "neutral": {"positions_rad": {"left": {}, "right": {}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for side, first in (("left", 60), ("right", 50)):
                for action, axis in actions.items():
                    source = f"joint{first + axis}"
                    state["neutral"]["positions_rad"][side][source] = 0.2 if side == "left" else -0.3
                    state["accepted"][f"{side}/{action}"] = {
                        "source": source, "local_zero_rad": 1.0, "recording": f"{side}-{action}-001.jsonl",
                    }
            (folder / "session.json").write_text(json.dumps(state), encoding="utf-8")

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                for side in ("left", "right"):
                    for action in actions:
                        with self.subTest(side=side, action=action):
                            args = ["robot", "calibrate-ta", "--resume", str(folder)]
                            selection = [model, side, action, "1"]
                            self.assertEqual(main([*args, "--review", *selection]), 0)
                            self.assertEqual(main([*args, "--confirm", *selection]), 0)
                            preview = folder / f"{model}-{side}-{action}-review.json"
                            exported = folder / f"{model}-calibrated.json"
                            review = json.loads(preview.read_text(encoding="utf-8"))
                            final = json.loads(exported.read_text(encoding="utf-8"))
                            row, = review[side]
                            self.assertEqual(row["source_zero_rad"], state["neutral"]["positions_rad"][side][row["source"]])
                            self.assertIn(row, final[side])
                            self.assertEqual(review["rest_pose_rad"], final["rest_pose_rad"])

    def test_q_records_one_action_and_resume_retries_then_finishes_all_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "lta"
            bootstraps = []

            def run_session(options, commands):
                def connect(*_, recording, **kwargs):
                    source = CalibrationCAN(recording)
                    bootstraps.append(source)
                    return source

                def read_command(prompt):
                    if not commands:
                        raise EOFError
                    value = commands.pop(0)
                    if value == "?":
                        self.assertEqual(list(folder.glob("*.jsonl")), [])
                    return value

                def clock():
                    return bootstraps[-1].time_ns

                def sleep(duration):
                    bootstraps[-1].advance(duration)

                with (patch.object(LinkerTACANSource, "from_adapter", side_effect=connect),
                      patch("teleoperation.applications.lta_calibration.monotonic_ns", side_effect=clock),
                      patch("teleoperation.applications.lta_calibration.sleep", side_effect=sleep),
                      patch("builtins.input", side_effect=read_command), redirect_stdout(io.StringIO()),
                      redirect_stderr(io.StringIO())):
                    return main(["robot", "calibrate-ta", "--ta-can", "fake", "0", *options])

            self.assertEqual(run_session(["--output-dir", str(folder)], ["?", "q", "q"]), 130)
            state = json.loads((folder / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(list(state["accepted"]), ["left/elbow"])
            self.assertEqual([x["status"] for x in state["attempts"]["left/elbow"]], ["retry", "accepted"])
            self.assertEqual(run_session(["--resume", str(folder)], ["q"] * 13), 0)
            state = json.loads((folder / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(list(state["accepted"]), [f"{side}/{motion.action}" for side, motion in STEPS])
            self.assertEqual(len(bootstraps), 2)
            self.assertTrue(all(source.closed for source in bootstraps))
            self.assertEqual(len(list(folder.glob("neutral-*.jsonl"))), 1)
            name = state["accepted"]["left/shoulder-pitch"]["recording"]
            with (folder / name).open(encoding="utf-8") as file:
                replay = LinkerTACANReplay(file)
                self.assertIn("left", replay.latest(1000))

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                for model in ("h1_2", "gr1_t2", "g1"):
                    review = [model, "left", "shoulder-pitch", "-1"]
                    self.assertEqual(main(["robot", "calibrate-ta", "--resume", str(folder), "--review", *review]), 0)
                    self.assertEqual(main(["robot", "calibrate-ta", "--resume", str(folder), "--confirm", *review]), 0)
                    mapping = json.loads((folder / f"{model}-calibrated.json").read_text(encoding="utf-8"))
                    self.assertEqual(mapping["left"], [{
                        "source": "joint61", "target": "left_shoulder_pitch_joint",
                        "source_zero_rad": 0, "gain": -1,
                    }])
                    self.assertEqual(mapping["right"], [])

            folder = Path(directory) / "remaining"
            self.assertEqual(run_session(["--output-dir", str(folder), "--remaining"], ["q"]), 130)
            state = json.loads((folder / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(list(state["accepted"]), ["left/shoulder-pitch"])
            self.assertTrue(state["reuse_elbows"])
            mapping = json.loads((folder / "h1_2-calibrated.json").read_text(encoding="utf-8"))
            self.assertEqual(mapping["left"][0]["source"], "joint64")
            self.assertEqual(mapping["right"][0]["source"], "joint54")
