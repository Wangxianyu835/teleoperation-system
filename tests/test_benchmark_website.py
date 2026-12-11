"""Integration checks for the interactive benchmark website."""
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "benchmark_website"
sys.path.insert(0, str(WEB))

import catalog  # noqa: E402
from run_manager import RunManager, RunManagerError  # noqa: E402
from runtime_config import RuntimeConfig  # noqa: E402


class CatalogTests(unittest.TestCase):
    def test_task_and_robot_catalog_match_runtime_registry(self):
        from teleoperation.simulation.tasks import list_tasks, register_builtin_tasks

        register_builtin_tasks()
        site_tasks = catalog.load_tasks()
        self.assertEqual({item["slug"] for item in site_tasks}, set(list_tasks()))
        self.assertEqual(len(site_tasks), 30)
        self.assertEqual(
            {item["id"] for item in catalog.load_robots()},
            {"h1_2", "gr1_t2", "g1"},
        )

    def test_suite_results_use_registered_tasks(self):
        task_by_slug = {item["slug"]: item for item in catalog.load_tasks()}
        results = catalog.load_results()
        self.assertEqual(len(results["per_task"]), 10)
        for row in results["per_task"]:
            self.assertIn(row["slug"], task_by_slug)
            self.assertEqual(row["suite_id"], task_by_slug[row["slug"]]["suite"])


class RunValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = RuntimeConfig.discover()
        cls.manager = RunManager(cls.config)

    def test_visionpro_recording_request_is_valid(self):
        run = self.manager._validated_request(
            {
                "input_mode": "visionpro",
                "source": "recording",
                "recording_id": "abc",
                "robot": "h1_2",
                "task": "pushcube",
                "max_sim_s": 2,
                "success_hold_ms": 100,
            }
        )
        self.assertEqual(run["input_mode"], "visionpro")
        self.assertEqual(run["source"], "recording")

    def test_unknown_task_is_rejected(self):
        with self.assertRaises(RunManagerError):
            self.manager._validated_request(
                {
                    "input_mode": "visionpro",
                    "source": "recording",
                    "recording_id": "abc",
                    "robot": "h1_2",
                    "task": "not-a-task",
                }
            )

    def test_ffg_requires_calibration_for_selected_hand(self):
        with self.assertRaises(RunManagerError):
            self.manager._validated_request(
                {
                    "input_mode": "ffg",
                    "source": "recording",
                    "robot": "g1",
                    "task": "pushcube",
                    "ffg_left_recording_id": "left",
                }
            )


if __name__ == "__main__":
    unittest.main()
