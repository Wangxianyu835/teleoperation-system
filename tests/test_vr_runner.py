"""VR 列批跑脚本的纯逻辑测试（不起仿真、不连头显）。"""

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_ENTRIES = ROOT / "devtools" / "task_entries"
MANIFEST_PATH = ROOT / "devtools" / "camera30_manifest.json"
sys.path.insert(0, str(ROOT / "vr"))
sys.path.insert(0, str(ROOT / "devtools"))

import run_vr_all  # noqa: E402
import run_camera_task  # noqa: E402
import run_vr_arm_quickcheck  # noqa: E402


class TaskParsingTests(unittest.TestCase):
    def test_empty_means_all_thirty(self):
        self.assertEqual(list(range(1, 31)), run_vr_all._parse_tasks(""))

    def test_ranges_and_lists(self):
        self.assertEqual([1, 2, 3, 7, 9, 10],
                         run_vr_all._parse_tasks("1-3,7,9-10"))

    def test_duplicates_and_out_of_range_are_dropped(self):
        self.assertEqual([2, 5], run_vr_all._parse_tasks("2,2,5,0,31"))


class OutputLayoutTests(unittest.TestCase):
    def test_vr_outputs_do_not_collide_with_camera_outputs(self):
        camera = run_camera_task._output_root("g1", "camera")
        vr = run_camera_task._output_root("g1", "vr")
        self.assertNotEqual(camera, vr)
        self.assertIn("vr30", vr.name)
        self.assertIn("camera30", camera.name)

    def test_vr_figures_are_a_separate_library(self):
        camera = run_camera_task._figure_root("h1_2", "camera")
        vr = run_camera_task._figure_root("h1_2", "vr")
        self.assertNotEqual(camera, vr)
        self.assertEqual("vr_h1_2", vr.name)

    def test_vr_run_requires_a_source(self):
        with self.assertRaises(ValueError):
            run_camera_task.run_task(1, source="vr")


class BatchEnvironmentTests(unittest.TestCase):
    def test_environment_keeps_repo_src_on_the_path(self):
        env = run_vr_all._environment()
        parts = env["PYTHONPATH"].split(";")
        self.assertIn(str(ROOT / "src"), parts)


class TaskCommandTests(unittest.TestCase):
    """相机列和 VR 列的命令行只差数据源那几个开关（回归保护）。"""

    ENTRY = {"id": 2, "task": "pickcube", "side": "right",
             "strategy": "cube_two_finger"}
    FIGURES = {"final": Path("fig/final"), "process": Path("fig/process")}

    def _command(self, source: str, **kwargs) -> list:
        return run_camera_task.task_command(
            dict(self.ENTRY), robot="g1", source=source,
            report=Path("r.json"), telemetry=Path("t.jsonl"),
            figure_paths=dict(self.FIGURES), **kwargs)

    def test_camera_command_keeps_its_original_flags(self):
        command = self._command("camera")
        self.assertIn("--camera-backend", command)
        self.assertIn("dshow", command)
        self.assertIn("--preview", command)
        self.assertIn("--render", command)
        self.assertNotIn("--vr-ip", command)
        self.assertNotIn("--vr-h5", command)

    def test_vr_command_uses_the_vision_pro_source(self):
        command = self._command("vr", vr_ip="192.168.1.100")
        self.assertIn("--vr-ip", command)
        self.assertIn("192.168.1.100", command)
        self.assertNotIn("--camera-backend", command)
        self.assertNotIn("--preview", command)

    def test_vr_replay_command_uses_the_recording(self):
        command = self._command("vr", vr_h5="fake.h5")
        self.assertIn("--vr-h5", command)
        self.assertNotIn("--camera-backend", command)

    def test_headless_drops_both_windows(self):
        camera = self._command("camera", render=False)
        self.assertNotIn("--render", camera)
        self.assertNotIn("--preview", camera)
        vr = self._command("vr", vr_ip="1.2.3.4", render=False)
        self.assertNotIn("--render", vr)


class VRArmQuickcheckTests(unittest.TestCase):
    def test_direction_error_uses_the_angle_between_segments(self):
        self.assertAlmostEqual(
            run_vr_arm_quickcheck.direction_error_deg([1, 0, 0], [0, 1, 0]),
            90.0)
        self.assertIsNone(
            run_vr_arm_quickcheck.direction_error_deg([0, 0, 0], [0, 1, 0]))

    def test_paper_target_aligns_neutral_frames_without_scaling(self):
        import numpy as np

        target = run_vr_arm_quickcheck.aligned_paper_target(
            [0.30, 1.00, 0.50], [0.20, 0.90, 0.40], [0.16, -0.10, 0.82])
        np.testing.assert_allclose(target, [0.26, 0.0, 0.92])


class VREntryTests(unittest.TestCase):
    """The 3x30 VR entries must mirror the MediaPipe task manifest."""

    @staticmethod
    def _entry_common():
        path = TASK_ENTRIES / "_entry_common.py"
        spec = importlib.util.spec_from_file_location(
            "_vr_entry_common_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_three_robot_sets_cover_every_manifest_task(self):
        entries = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8"))["tasks"]
        for prefix, runner in (("vr_task_", "run_vr"),
                               ("vr_h1_2_task_", "run_vr_h1_2"),
                               ("vr_gr1_t2_task_", "run_vr_gr1_t2")):
            wrappers = sorted(TASK_ENTRIES.glob(prefix + "*.py"))
            self.assertEqual(30, len(wrappers), prefix)
            for entry in entries:
                path = TASK_ENTRIES / (
                    prefix + f"{entry['id']:02d}_{entry['task']}.py")
                self.assertTrue(path.is_file(), path.name)
                self.assertEqual(
                    f"from _entry_common import {runner}\n\n"
                    f"{runner}({entry['id']})\n",
                    path.read_text(encoding="utf-8"))

    def test_command_line_entry_selects_visionpro_and_g1(self):
        module = self._entry_common()
        module._vr_config = lambda: {}
        calls = []
        module.main = lambda argv: calls.append(argv) or 0
        with self.assertRaises(SystemExit) as stopped:
            module.run_vr(9)
        self.assertEqual(0, stopped.exception.code)
        argv = calls[0]
        self.assertEqual("vr", argv[argv.index("--source") + 1])
        self.assertEqual("g1", argv[argv.index("--robot") + 1])
        self.assertIn("--vr-ip", argv)

    def test_vr_h5_overrides_the_live_ip(self):
        module = self._entry_common()
        calls = []
        module.main = lambda argv: calls.append(argv) or 0
        previous = os.environ.get("VR_H5")
        os.environ["VR_H5"] = "fake.h5"
        try:
            with self.assertRaises(SystemExit):
                module.run_vr(1)
        finally:
            if previous is None:
                os.environ.pop("VR_H5", None)
            else:
                os.environ["VR_H5"] = previous
        argv = calls[0]
        self.assertIn("--vr-h5", argv)
        self.assertNotIn("--vr-ip", argv)

    def test_central_vr_entry_files_exist(self):
        self.assertTrue((ROOT / "devtools" / "run_vr_task.ps1").is_file())
        self.assertTrue((ROOT / "devtools" / "vr30_config.json").is_file())
        self.assertTrue((TASK_ENTRIES / "README-vr-30-tasks.md").is_file())


if __name__ == "__main__":
    unittest.main()
