import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from devtools.make_fake_vr_h5 import build as build_vr_recording
from teleoperation.applications import vr_task_experiment
from teleoperation.applications.vr_task_experiment import build_parser, run


class VRTaskExperimentTests(unittest.TestCase):
    def test_h5_smoke_run_writes_trial_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "visionpro.h5"
            build_vr_recording(sample)
            output = Path(directory) / "results"
            args = build_parser().parse_args([
                "--input-h5", str(sample),
                "--task", "pushcube",
                "--trials", "1",
                "--max-sim-seconds", "0.2",
                "--calibration-frames", "5",
                "--headless",
                "--no-manual-next",
                "--output-dir", str(output),
            ])
            self.assertEqual(run(args), 0)
            payload = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["trials"]), 1)
            self.assertEqual(payload["trials"][0]["task"], "pushcube")
            self.assertTrue(payload["trials"][0]["released_to_physics"])
            self.assertEqual(
                payload["metadata"]["workspace_layout"],
                "shared_task_registry",
            )
            self.assertTrue((output / "summary.csv").is_file())

    def test_source_closes_when_simulation_initialization_fails(self):
        class FakeSource:
            closed = False

            def close(self):
                self.closed = True

        source = FakeSource()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            args = build_parser().parse_args([
                "--input-h5", "unused.h5",
                "--task", "pushcube",
                "--headless",
                "--output-dir", str(output),
            ])
            with (
                mock.patch.object(
                    vr_task_experiment,
                    "_source",
                    return_value=(source, "h5"),
                ),
                mock.patch.object(
                    vr_task_experiment,
                    "SimulationEnv",
                    side_effect=RuntimeError("simulation failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulation failed"):
                    run(args)

            self.assertTrue(source.closed)
            self.assertTrue((output / "summary.json").is_file())

    def test_keyboard_interrupt_writes_partial_summary_and_closes_resources(self):
        class FakeSource:
            closed = False

            def close(self):
                self.closed = True

        class FakeEnvironment:
            _render = False
            sim_time = 0.0
            task_name = None
            action_joint_indices = []
            action_joint_names = []
            client = 0
            closed = False

            def reset(self, randomize=True, *, success_hold_seconds=0.0):
                return None

            def close(self):
                self.closed = True

        class InterruptingPolicy:
            ready = False

            def __init__(self, *args, **kwargs):
                self.closed = False

            def update(self):
                raise KeyboardInterrupt

            def close(self):
                self.closed = True

        source = FakeSource()
        environment = FakeEnvironment()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            args = build_parser().parse_args([
                "--input-h5", "unused.h5",
                "--task", "pushcube",
                "--headless",
                "--output-dir", str(output),
            ])
            with (
                mock.patch.object(
                    vr_task_experiment,
                    "_source",
                    return_value=(source, "h5"),
                ),
                mock.patch.object(
                    vr_task_experiment,
                    "SimulationEnv",
                    return_value=environment,
                ),
                mock.patch.object(
                    vr_task_experiment,
                    "VrTaskPolicy",
                    InterruptingPolicy,
                ),
            ):
                self.assertEqual(run(args), 130)

            payload = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(payload["metadata"]["interrupted"])
            self.assertEqual(payload["trials"], [])
            self.assertTrue(source.closed)
            self.assertTrue(environment.closed)


if __name__ == "__main__":
    unittest.main()
