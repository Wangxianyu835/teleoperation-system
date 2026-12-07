"""VR 列批跑脚本的纯逻辑测试（不起仿真、不连头显）。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


class ShoulderShiftTests(unittest.TestCase):
    def test_vr_keeps_the_shoulder_link_motion(self):
        import numpy as np
        import task_eval

        class VisionPro:
            is_visionpro = True

        applied, observed = task_eval.target_shoulder_shift(
            [0.2, -0.1, 1.1], [0.0, 0.0, 0.9], VisionPro())
        np.testing.assert_allclose(applied, [0.2, -0.1, 0.2])
        np.testing.assert_allclose(observed, [0.2, -0.1, 0.2])

    def test_camera_keeps_its_dynamic_shoulder_shift(self):
        import numpy as np
        import task_eval

        applied, observed = task_eval.target_shoulder_shift(
            [0.2, -0.1, 1.1], [0.0, 0.0, 0.9], object())
        np.testing.assert_allclose(applied, [0.2, -0.1, 0.2])
        np.testing.assert_allclose(applied, observed)

    def test_vr_uses_wrist_only_ik(self):
        import task_eval

        class VisionPro:
            is_visionpro = True

        self.assertTrue(task_eval.source_uses_wrist_only_ik(VisionPro()))
        self.assertFalse(task_eval.source_uses_wrist_only_ik(object()))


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


if __name__ == "__main__":
    unittest.main()
