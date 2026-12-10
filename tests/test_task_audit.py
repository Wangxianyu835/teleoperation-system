"""``devtools/audit_tasks.py`` + ``devtools/task_eval.py`` 的口径保护。

为什么需要这些用例
------------------
审计工具本身就是一把尺子：它说 OK，我们才敢把任务拿去给人做成功率。所以
最该被测试的不是任务，而是**尺子**：

1. 30 个任务名必须都有 ORACLE 条目 —— 队友改判据时这里先炸，而不是等到现场
   跑出 100% 成功率才发现；
2. ``pushcube`` 必须被判 OK（稳定 / 无假成功 / 判据可触发）；
3. 已知在 reset 时就成立的 ``liftmug`` 必须被判 FALSE_POSITIVE —— 这条保护的是
   **检测逻辑**：工具把坏的看成好的，比任务本身坏更危险；
4. 批次 2 的场景层：``solve_shift`` 只许往里拉、不许往外推；套上场景层后
   ``pushcube`` 必须 稳定 + 无假成功 + 全在可达圈内；10 个代表任务**一个都不许**
   落进排除名单（否则批次 3 的试点就没任务了）。

运行::

    E:\\python3.11.7\\python.exe -m unittest tests.test_task_audit -v
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

AUDIT_PATH = Path(__file__).resolve().parents[1] / "devtools" / "audit_tasks.py"
EVAL_PATH = Path(__file__).resolve().parents[1] / "devtools" / "task_eval.py"
FIGURES_PATH = Path(__file__).resolve().parents[1] / "devtools" / "paper_figures.py"
RUNNER_PATH = (Path(__file__).resolve().parents[1]
               / "devtools" / "run_camera_task.py")

#: op 名 -> 这条 op 应有的字段数（见 ORACLE 表上面的注释）
OP_ARITY = {"copy_pose": 3, "align": 3, "above": 4, "set_pos": 3,
            "set_z": 3, "raise": 3, "move_by": 3, "rotate": 3, "upright": 3}


def load_audit():
    """按路径加载 ``devtools/audit_tasks.py``（它不在安装包里，不靠 sys.path）。"""
    spec = importlib.util.spec_from_file_location("audit_tasks_under_test", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_eval():
    """按路径加载 ``devtools/task_eval.py``（它 import audit_tasks，自己也加 devtools 到 sys.path）。"""
    spec = importlib.util.spec_from_file_location("task_eval_under_test", EVAL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_figures():
    spec = importlib.util.spec_from_file_location(
        "paper_figures_under_test", FIGURES_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_camera_task_under_test", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load_audit()
EVAL = load_eval()
FIGURES = load_figures()
RUNNER = load_runner()


class FFGTaskStartupTests(unittest.TestCase):
    def test_ffg_worker_passes_mouse_picking_and_physics_substeps_to_the_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "ffg.json"
            config.write_text("{}", encoding="utf-8")
            summary = {"successes": 0, "trials": 1, "mean_completion_s": None}
            with patch.object(EVAL, "evaluate_task", return_value={"summary": summary}) as evaluate:
                result = EVAL.main([
                    "--task", "pushcube", "--robot", "gr1_t2", "--policy", "camera",
                    "--left-port", "COM1", "--right-port", "COM2",
                    "--left-calibration", str(config), "--right-calibration", str(config),
                    "--ta-can", "virtual", "test", "--ta-map", str(config),
                    "--ffg-physics-substeps", "2",
                    "--render", "--allow-gui-mouse-picking",
                    "--json", str(Path(directory) / "report.json"),
                ])

        self.assertEqual(result, 0)
        self.assertTrue(evaluate.call_args.kwargs["render"])
        self.assertTrue(evaluate.call_args.kwargs["allow_gui_mouse_picking"])
        self.assertEqual(evaluate.call_args.kwargs["policy_options"]["ffg"][
            "--ffg-physics-substeps"], 2)

    def test_gr1_pushcube_starts_both_elbows_at_calibrated_rest(self):
        from tests.test_ffg_replay import calibration

        with (tempfile.TemporaryDirectory() as directory,
              patch("teleoperation.inputs.ffg.LiveFFG") as ffg,
              patch("teleoperation.inputs.linker_ta_can.LinkerTACANSource.from_adapter") as ta):
            ffg.return_value.latest.return_value = {}
            ta.return_value.latest.return_value = {}
            telemetry = Path(directory) / "telemetry.jsonl"
            mapping = EVAL.ROOT / "configs/lta/gr1_t2-dual-elbow-hanging.json"
            profile = json.loads(mapping.read_text(encoding="utf-8"))
            config = {"--ta-map": mapping, "--ta-can": ("mock", "mock")}
            for side in ("left", "right"):
                path = Path(directory) / f"{side}.json"
                path.write_text(json.dumps(calibration(side)), encoding="utf-8")
                config[f"--{side}-port"] = side
                config[f"--{side}-calibration"] = path
            report = EVAL.evaluate_task(
                "gr1_t2", "pushcube", 1, "camera", max_steps=25,
                verbose=False, policy_options={
                    "side": "right", "ffg": config, "arm_force": 300,
                    "hand_force": 600, "telemetry_path": str(telemetry),
                },
            )
            frames = [json.loads(line)["parts"] for line in telemetry.read_text().splitlines()]

        clearance = report["trials"][0]["scene"]["ffg_pushcube_clearance"]
        self.assertAlmostEqual(clearance["after_m"] - clearance["before_m"], 0.1, places=4)
        self.assertFalse(report["trials"][0]["scene"]["criteria_at_reset"])
        self.assertEqual(len(frames), 4)
        for side in ("left", "right"):
            joint = f"{side}_elbow_pitch_joint"
            expected = profile["rest_pose_rad"][side][joint]
            for frame in frames:
                with self.subTest(side=side):
                    arm = frame[f"{side}_arm"]
                    index = arm["joint_names"].index(joint)
                    self.assertEqual(arm["status"], "initialized")
                    self.assertAlmostEqual(arm["target_rad"][index], expected)
                    self.assertLess(abs(arm["actual_rad"][index] - expected), np.deg2rad(1))

    def test_h1_pushcube_does_not_snap_mimic_joints_on_first_frame(self):
        from tests.test_ffg_replay import calibration

        with (tempfile.TemporaryDirectory() as directory,
              patch("teleoperation.inputs.ffg.LiveFFG") as ffg,
              patch("teleoperation.inputs.linker_ta_can.LinkerTACANSource.from_adapter") as ta):
            ffg.return_value.latest.return_value = {}
            ta.return_value.latest.return_value = {}
            telemetry = Path(directory) / "telemetry.jsonl"
            config = {"--ta-map": EVAL.ROOT / "configs/lta/h1_2-dual-elbow-hanging.json",
                      "--ta-can": ("mock", "mock")}
            for side in ("left", "right"):
                path = Path(directory) / f"{side}.json"
                path.write_text(json.dumps(calibration(side)), encoding="utf-8")
                config[f"--{side}-port"] = side
                config[f"--{side}-calibration"] = path
            EVAL.evaluate_task("h1_2", "pushcube", 1, "camera", max_steps=25,
                               verbose=False, policy_options={
                                   "side": "right", "ffg": config, "arm_force": 200,
                                   "hand_force": 600, "telemetry_path": str(telemetry),
                               })
            frames = [json.loads(line)["parts"] for line in telemetry.read_text().splitlines()]

        self.assertEqual(len(frames), 4)
        for frame in frames:
            for side in ("left", "right"):
                part = frame[f"{side}_hand"]
                self.assertEqual(part["status"], "initialized")
                np.testing.assert_allclose(part["actual_rad"], part["target_rad"], atol=np.deg2rad(1))

    def test_startup_collision_resumes_after_separation(self):
        from task_ffg import TaskRobotBackend

        bullet = EVAL.p
        client = bullet.connect(bullet.DIRECT)
        try:
            shape = bullet.createCollisionShape(
                bullet.GEOM_BOX, halfExtents=[0.05] * 3, physicsClientId=client)
            robot = bullet.createMultiBody(
                baseCollisionShapeIndex=shape, physicsClientId=client)
            prop = bullet.createMultiBody(
                baseMass=1, baseCollisionShapeIndex=shape,
                basePosition=[0.09, 0, 0], physicsClientId=client)
            env = SimpleNamespace(
                robot_id=robot, client=client, robot_loader=SimpleNamespace(all_joints={}),
                task=SimpleNamespace(objects={"prop": prop}),
            )
            backend = TaskRobotBackend(env, None, arm_force=300, hand_force=8)
            backend.physics_group.advance(1)
            self.assertFalse(bullet.getContactPoints(robot, prop, physicsClientId=client))

            bullet.resetBasePositionAndOrientation(
                prop, [0.2, 0, 0], [0, 0, 0, 1], physicsClientId=client)
            backend.physics_group.advance(1)
            bullet.resetBasePositionAndOrientation(
                prop, [0.09, 0, 0], [0, 0, 0, 1], physicsClientId=client)
            bullet.performCollisionDetection(physicsClientId=client)
            self.assertTrue(bullet.getContactPoints(robot, prop, physicsClientId=client))
        finally:
            bullet.disconnect(client)

    def test_pottray_arms_hold_still_before_input_arrives(self):
        from tests.test_ffg_replay import calibration

        with (tempfile.TemporaryDirectory() as directory,
              patch("teleoperation.inputs.ffg.LiveFFG") as ffg,
              patch("teleoperation.inputs.linker_ta_can.LinkerTACANSource.from_adapter") as ta):
            ffg.return_value.latest.return_value = {}
            ta.return_value.latest.return_value = {}
            path = Path(directory) / "telemetry.jsonl"
            config = {
                "--ta-map": EVAL.ROOT / "configs/lta/g1-dual-elbow-hanging.json",
                "--ta-can": ("mock", "mock"),
            }
            for side in ("left", "right"):
                calibration_path = Path(directory) / f"{side}.json"
                calibration_path.write_text(json.dumps(calibration(side)), encoding="utf-8")
                config[f"--{side}-port"] = side
                config[f"--{side}-calibration"] = calibration_path
            EVAL.evaluate_task(
                "g1", "pottray", 1, "camera", max_steps=25, settle_steps=600,
                verbose=False, policy_options={
                    "side": "both", "ffg": config, "arm_force": 300,
                    "hand_force": 8, "telemetry_path": str(path),
                },
            )
            frames = [json.loads(line)["parts"] for line in path.read_text().splitlines()]

        self.assertEqual(len(frames), 4)
        for side in ("left", "right"):
            with self.subTest(side=side):
                arm = [frame[f"{side}_arm"] for frame in frames]
                self.assertTrue(all(part["status"] == "initialized" for part in arm))
                errors = np.array([np.subtract(part["actual_rad"], part["target_rad"])
                                   for part in arm])
                self.assertLess(np.degrees(np.max(np.abs(errors))), 1.0)


class RunnerLockTests(unittest.TestCase):
    def test_pid_liveness_distinguishes_current_and_missing_processes(self):
        self.assertTrue(RUNNER._pid_running(os.getpid()))
        self.assertFalse(RUNNER._pid_running(2_000_000_000))

    def test_stale_run_lock_is_archived_before_a_new_task_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            lock_path = Path(folder) / "camera30.lock"
            lock_path.write_text(
                "pid=2000000000 task=2\n", encoding="utf-8")
            lock = RUNNER._open_run_lock(lock_path)
            try:
                self.assertTrue(lock_path.exists())
                stale = list(Path(folder).glob("camera30.lock.stale-*"))
                self.assertEqual(1, len(stale))
                self.assertIn("pid=2000000000", stale[0].read_text(
                    encoding="utf-8"))
            finally:
                lock.close()

    def test_live_run_lock_still_blocks_a_second_runner(self):
        with tempfile.TemporaryDirectory() as folder:
            lock_path = Path(folder) / "camera30.lock"
            lock_path.write_text(
                f"pid={os.getpid()} task=2\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                RUNNER._open_run_lock(lock_path)

    def test_previous_trial_is_archived_before_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = root / "outputs" / "vision_06_ballmug.json"
            telemetry = root / "outputs" / "telemetry_06_ballmug_right.jsonl"
            report.parent.mkdir(parents=True)
            report.write_text('{"success": true}\n', encoding="utf-8")
            telemetry.write_text('{"frame": 1}\n', encoding="utf-8")
            figure_paths = {"legacy": root / "figures" / "legacy"}
            for stage in ("process/start", "process/grasp",
                          "process/release", "final"):
                path = root / "figures" / stage
                path.mkdir(parents=True)
                (path / f"{stage.replace('/', '_')}.png").write_bytes(b"png")
                figure_paths[stage] = path

            moved = RUNNER._archive_previous_trial(
                report, telemetry, figure_paths, "20261203_140000")

            self.assertEqual(6, len(moved))
            self.assertFalse(report.exists())
            self.assertFalse(telemetry.exists())
            self.assertTrue(any(
                path.name.startswith("vision_06_ballmug.previous_")
                for path in (report.parent / "legacy").iterdir()))
            self.assertEqual(
                4, len(list((root / "figures" / "legacy").glob("*.png"))))


class PolicyOptionTests(unittest.TestCase):
    """摄像头专用参数不能泄漏到无人脚本策略。"""

    def test_scripted_policy_ignores_camera_view_option(self):
        captured = {}

        class _ScriptedPolicy:
            def __init__(self, _env, task_name=None, **options):
                captured.update(options)
                captured["task_name"] = task_name

            def meta(self):
                return {}

        fake_module = SimpleNamespace(ScriptedPolicy=_ScriptedPolicy)
        env = SimpleNamespace(task_name="pushcube")
        with patch.dict(sys.modules, {"task_scripted": fake_module}):
            EVAL.build_actions(
                "scripted", env, camera_view_path="camera_view_h1_2.json")

        self.assertEqual("pushcube", captured["task_name"])
        self.assertNotIn("camera_view_path", captured)

    def test_camera_arm_calibration_defaults_to_quickcheck_track(self):
        args = EVAL.build_parser().parse_args([])
        self.assertEqual("track", args.camera_arm_calibrate_mode)
        hold = EVAL.build_parser().parse_args(
            ["--camera-arm-calibrate-mode", "hold"])
        self.assertEqual("hold", hold.camera_arm_calibrate_mode)

    def test_camera_parser_accepts_separate_process_snapshots(self):
        args = EVAL.build_parser().parse_args(
            ["--event-snapshot-dir", "paper_figures/task_06_ballmug/process"])
        self.assertEqual(
            "paper_figures/task_06_ballmug/process",
            args.event_snapshot_dir)


class CameraHandPolicyTests(unittest.TestCase):
    """摄像头任务策略必须把 18D 手角度落到原生手 joint，而不是只驱动手臂。"""

    def test_gui_camera_view_is_saved_and_restored_relative_to_robot(self):
        import tempfile

        env = SimpleNamespace(render=True, _render=True, robot_id=7, client=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "view.json"
            with patch.object(
                    EVAL.p, "getBasePositionAndOrientation",
                    return_value=([0.0, 0.0, 0.8], [0, 0, 0, 1])), \
                    patch.object(EVAL.p, "resetDebugVisualizerCamera") as reset:
                restored = EVAL.apply_camera_view(env, "h1_2", path)
            self.assertEqual("default", restored["source"])
            reset.assert_called_once()

            view = [640, 480, None, None, None, None, None, None,
                    62.0, -21.0, 1.7, [0.4, 0.1, 1.1]]
            with patch.object(EVAL.p, "isConnected", return_value=True), \
                    patch.object(EVAL.p, "getBasePositionAndOrientation",
                                 return_value=([0.0, 0.0, 0.8], [0, 0, 0, 1])), \
                    patch.object(EVAL.p, "getDebugVisualizerCamera",
                                 return_value=view):
                self.assertTrue(EVAL.save_camera_view(env, "h1_2", path))
            payload = __import__("json").loads(
                path.read_text(encoding="utf-8"))
            self.assertEqual("task_eval_gui_camera_v1", payload["schema"])
            self.assertEqual(62.0, payload["yaw"])
            self.assertEqual([0.4, 0.1, 0.3],
                             payload["target_offset_from_robot_base_m"])

    def test_dex_backend_writes_native_joint_results_directly(self):
        from teleoperation.contracts.hand_control import HandJointResult

        result = HandJointResult(
            "h1_2", "right", "a" * 64, ("R_index_proximal_joint",),
            np.array([0.42]), 0.0, solve_ms=1.2)

        class _Retargeter:
            def retarget(self, _window):
                return {("h1_2", "right"): result}

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.hand_enabled = True
        policy.hand_backend_name = "dex"
        policy.hand_backend_note = "dex test"
        policy.hand_limit_mode = "native"
        policy.hand_retargeter = _Retargeter()
        policy.native_hand_spec = SimpleNamespace(
            expand=lambda positions: {
                "R_index_proximal_joint": float(positions[0])})
        policy.hand_names = ["R_index_proximal_joint"]
        policy.names = {"R_index_proximal_joint": 0}
        policy.action = np.zeros(1, dtype=np.float64)
        policy.env = SimpleNamespace(robot_type="h1_2")
        policy.source = SimpleNamespace(last_raw_frame={})
        policy._pinch_signal = lambda *_points: {
            "selected": ("index", 1.0, 0.0),
            "source": "test", "world": None, "image": None,
        }
        from teleoperation.robots.native_hand import PinchSignalStabilizer
        policy._pinch_stabilizer = PinchSignalStabilizer(hold_frames=8)
        policy.calibrated = True
        policy.tracking_started = True
        policy.hand_valid_frames = 0
        policy.hand_invalid_frames = 0
        policy.hand_clipped = 0
        policy.hand_calibration_status = {}
        policy.last_hand = {}
        policy.last_valid_hand = {}
        policy.pinch_finger_frames = {}
        policy.max_pinch_strength = 0.0
        policy.max_fist_strength = 0.0
        policy.last_pinch = None
        policy.last_raw_pinch = None

        policy._update_hand(object())
        self.assertAlmostEqual(0.42, policy.action[0])
        self.assertEqual("dex", policy.last_hand["backend"])
        self.assertIsNone(policy.last_hand["l21_angles"])
        self.assertEqual(1.2, policy.last_hand["solve_ms"])

    def test_dex_pinch_correction_moves_index_target_to_contact_pose(self):
        from teleoperation.contracts.hand_control import HandJointResult
        from teleoperation.robots.hand_spec import load_hand_spec

        spec = load_hand_spec("h1_2", "right")
        input_positions = np.zeros(spec.dof)
        input_positions[spec.independent_joint_names.index(
            "R_index_proximal_joint")] = 0.6
        result = HandJointResult(
            "h1_2", "right", spec.spec_hash, spec.independent_joint_names,
            input_positions, 0.0, solve_ms=1.2)
        endpoint = np.zeros(spec.dof)
        endpoint[spec.independent_joint_names.index(
            "R_index_proximal_joint")] = 1.7

        class _Retargeter:
            def retarget(self, _window):
                return {("h1_2", "right"): result}

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.hand_enabled = True
        policy.hand_backend_name = "dex"
        policy.hand_backend_note = "dex test"
        policy.hand_limit_mode = "native"
        policy.hand_retargeter = _Retargeter()
        policy.native_hand_spec = spec
        policy.pinch_contact_poses = {"index": endpoint}
        policy.pinch_correction_alpha = 0.0
        policy.pinch_correction_frames = 0
        policy.hand_names = list(spec.joint_names)
        policy.names = {name: index for index,
                        name in enumerate(spec.independent_joint_names)}
        policy.action = np.zeros(spec.dof, dtype=np.float64)
        policy.env = SimpleNamespace(robot_type="h1_2")
        policy.source = SimpleNamespace(last_raw_frame={})
        policy._pinch_signal = lambda *_points: {
            "selected": ("index", 1.0, 0.0),
            "source": "test", "world": None, "image": None,
        }
        from teleoperation.robots.native_hand import PinchSignalStabilizer
        policy._pinch_stabilizer = PinchSignalStabilizer(hold_frames=2)
        policy.calibrated = True
        policy.tracking_started = True
        policy.hand_valid_frames = 0
        policy.hand_invalid_frames = 0
        policy.hand_clipped = 0
        policy.hand_calibration_status = {}
        policy.last_hand = {}
        policy.last_valid_hand = {}
        policy.pinch_finger_frames = {}
        policy.max_pinch_strength = 0.0
        policy.max_fist_strength = 0.0
        policy.last_pinch = None
        policy.last_raw_pinch = None

        for _ in range(4):
            policy._update_hand(object())
        index = policy.names["R_index_proximal_joint"]
        self.assertAlmostEqual(1.7, policy.action[index])
        self.assertEqual(1.0, policy.last_hand["pinch_correction_alpha"])
        self.assertGreater(policy.pinch_correction_frames, 0)

    def test_closed_dex_fingers_select_the_full_fist_contact_pose(self):
        from teleoperation.contracts.hand_control import HandJointResult
        from teleoperation.robots.hand_spec import load_hand_spec

        spec = load_hand_spec("h1_2", "right")
        closed = np.array(spec.q_reference)
        for index, name in enumerate(spec.independent_joint_names):
            if any(finger in name.lower() for finger in
                   ("index", "middle", "ring", "pinky")):
                closed[index] = spec.bounds[index, 1]
        result = HandJointResult(
            "h1_2", "right", spec.spec_hash, spec.independent_joint_names,
            closed, 0.0, solve_ms=1.0)
        fist = np.array(closed)
        fist[spec.independent_joint_names.index(
            "R_thumb_proximal_yaw_joint")] = 1.3

        class _Retargeter:
            def retarget(self, _window):
                return {("h1_2", "right"): result}

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.hand_enabled = True
        policy.hand_backend_name = "dex"
        policy.hand_backend_note = "dex test"
        policy.hand_limit_mode = "native"
        policy.hand_retargeter = _Retargeter()
        policy.native_hand_spec = spec
        policy.pinch_contact_poses = {"fist": fist}
        policy.pinch_correction_alpha = 0.0
        policy.pinch_correction_frames = 0
        policy.max_dex_raw_closure = 0.0
        policy.max_dex_corrected_closure = 0.0
        policy.hand_names = list(spec.joint_names)
        policy.names = {name: index for index,
                        name in enumerate(spec.independent_joint_names)}
        policy.action = np.zeros(spec.dof, dtype=np.float64)
        policy.env = SimpleNamespace(robot_type="h1_2")
        policy.source = SimpleNamespace(last_raw_frame={})
        policy._pinch_signal = lambda *_points: {
            "selected": ("index", 1.0, 0.0),
            "source": "test", "world": None, "image": None,
        }
        from teleoperation.robots.native_hand import PinchSignalStabilizer
        policy._pinch_stabilizer = PinchSignalStabilizer(hold_frames=2)
        policy.calibrated = True
        policy.tracking_started = True
        policy.hand_valid_frames = 0
        policy.hand_invalid_frames = 0
        policy.hand_clipped = 0
        policy.hand_calibration_status = {}
        policy.last_hand = {}
        policy.last_valid_hand = {}
        policy.pinch_finger_frames = {}
        policy.max_pinch_strength = 0.0
        policy.max_fist_strength = 0.0
        policy.last_pinch = None
        policy.last_raw_pinch = None

        for _ in range(3):
            policy._update_hand(object())
        self.assertEqual("fist", policy.last_hand["pinch_correction_gesture"])
        self.assertGreaterEqual(policy.last_hand["dex_raw_finger_closure"], 0.8)
        self.assertGreater(policy.pinch_correction_alpha, 0.0)

    def test_dex_open_guard_reopens_without_confirmed_grip_intent(self):
        from teleoperation.contracts.hand_control import HandJointResult
        from teleoperation.robots.hand_spec import load_hand_spec

        spec = load_hand_spec("h1_2", "right")
        closed = np.array(spec.q_reference)
        for index, name in enumerate(spec.independent_joint_names):
            if any(finger in name.lower() for finger in
                   ("index", "middle", "ring", "pinky")):
                closed[index] = spec.bounds[index, 1]
        result = HandJointResult(
            "h1_2", "right", spec.spec_hash, spec.independent_joint_names,
            closed, 0.0, solve_ms=1.0)
        fist = np.array(closed)

        class _Retargeter:
            def retarget(self, _window):
                return {("h1_2", "right"): result}

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.hand_enabled = True
        policy.hand_backend_name = "dex"
        policy.hand_backend_note = "dex test"
        policy.hand_limit_mode = "native"
        policy.hand_retargeter = _Retargeter()
        policy.native_hand_spec = spec
        policy.pinch_contact_poses = {"fist": fist}
        policy.pinch_correction_alpha = 0.0
        policy.pinch_correction_frames = 0
        policy.open_guard_alpha = 0.0
        policy.max_dex_raw_closure = 0.0
        policy.max_dex_corrected_closure = 0.0
        policy.hand_names = list(spec.joint_names)
        policy.names = {name: index for index,
                        name in enumerate(spec.independent_joint_names)}
        policy.action = np.zeros(spec.dof, dtype=np.float64)
        policy.env = SimpleNamespace(robot_type="h1_2")
        policy.source = SimpleNamespace(last_raw_frame={})
        policy._pinch_signal = lambda *_points: {
            "selected": (None, 0.0, 0.9),
            "source": "image-open", "world": None, "image": None,
        }
        from teleoperation.robots.native_hand import PinchSignalStabilizer
        policy._pinch_stabilizer = PinchSignalStabilizer(hold_frames=2)
        policy.calibrated = True
        policy.tracking_started = True
        policy.hand_valid_frames = 0
        policy.hand_invalid_frames = 0
        policy.hand_clipped = 0
        policy.hand_calibration_status = {}
        policy.last_hand = {}
        policy.last_valid_hand = {}
        policy.pinch_finger_frames = {}
        policy.max_pinch_strength = 0.0
        policy.max_fist_strength = 0.0
        policy.last_pinch = None
        policy.last_raw_pinch = None

        for _ in range(10):
            policy._update_hand(object())
        index = policy.names["R_index_proximal_joint"]
        self.assertIsNone(policy.last_hand["pinch_correction_gesture"])
        self.assertEqual(1.0, policy.last_hand["open_guard_alpha"])
        self.assertAlmostEqual(0.0, policy.action[index])

    def test_contact_grip_stops_fingers_without_attaching_the_object(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": "index", "strength": 1.0}
        policy.grasp_constraint = None
        policy.grasp_feedback = {"object": "cube"}
        policy.contact_grip_active = False
        policy.contact_grip_object = None
        policy.contact_grip_targets = {}
        policy.contact_grip_links = []
        policy.contact_grip_count = 0
        policy.contact_grip_open_steps = 0
        policy.grasp_release_confirm_steps = 3
        policy.frames = 0
        policy._ball_force_closure = False
        policy._ball_slip_ratio = None
        policy._ball_slip_margin_ok = False
        policy.hand_names = ["R_thumb_distal_joint", "R_index_intermediate_joint"]
        policy.names = {name: index for index, name in enumerate(policy.hand_names)}
        policy.action = np.zeros(3, dtype=np.float64)
        env = SimpleNamespace(
            robot_id=1, client=0, task=SimpleNamespace(objects={"cube": 2}),
            action_joint_indices=[10, 11])
        link_names = {10: b"R_thumb_distal", 11: b"R_index_intermediate"}

        def joint_info(_body, link, **_kwargs):
            info = [0] * 13
            info[12] = link_names[link]
            return info

        with patch.object(EVAL.p, "getContactPoints",
                          return_value=[{3: 10}, {3: 11}]), \
                patch.object(EVAL.p, "getJointInfo", side_effect=joint_info), \
                patch.object(EVAL.p, "getJointState",
                             return_value=[0.7, 0.0, 0.0]):
            policy._update_contact_grip(env)
        self.assertTrue(policy.contact_grip_active)
        self.assertEqual("cube", policy.contact_grip_object)
        self.assertEqual(1, policy.contact_grip_count)
        self.assertEqual(0.7, policy.action[0])
        self.assertIsNone(policy.grasp_constraint,
                          "contact grip must never create a hand-object constraint")

        policy.last_pinch = {"finger": None, "strength": 0.0}
        for _ in range(3):
            policy._update_contact_grip(env)
        self.assertFalse(policy.contact_grip_active)
        self.assertEqual({}, policy.contact_grip_targets)

    def test_contact_grip_requires_both_thumb_and_finger_links(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": "index", "strength": 1.0}
        policy.grasp_constraint = None
        policy.grasp_feedback = {"object": "cube"}
        policy.contact_grip_active = False
        policy.contact_grip_targets = {}
        policy.contact_grip_links = []
        policy.hand_names = ["R_index_proximal_joint"]
        policy.names = {"R_index_proximal_joint": 0}
        policy.action = np.zeros(1, dtype=np.float64)
        env = SimpleNamespace(
            robot_id=1, client=0, task=SimpleNamespace(objects={"cube": 2}),
            action_joint_indices=[10])

        def joint_info(_body, link, **_kwargs):
            info = [0] * 13
            info[12] = (b"R_index_intermediate" if link == 10
                        else b"R_index_proximal")
            return info

        with patch.object(EVAL.p, "getContactPoints",
                          return_value=[{3: 10}, {3: 11}]), \
                patch.object(EVAL.p, "getJointInfo", side_effect=joint_info):
            policy._update_contact_grip(env)
        self.assertFalse(policy.contact_grip_active)

    def test_cup_weld_requires_an_enclosure_and_prefers_palm_contact(self):
        self.assertTrue(EVAL.cup_grasp_contact_ready([
            "R_thumb_distal", "R_index_intermediate",
            "R_middle_intermediate"]))
        self.assertTrue(EVAL.cup_grasp_contact_ready([
            "R_thumb_intermediate", "R_index_distal",
            "R_ring_intermediate"]))
        self.assertFalse(EVAL.cup_grasp_contact_ready([
            "R_thumb_distal", "R_index_intermediate"]))
        self.assertFalse(EVAL.cup_grasp_contact_ready([
            "R_index_intermediate", "R_middle_intermediate",
            "R_ring_intermediate"]))
        self.assertGreater(
            EVAL.cup_grasp_anchor_priority("R_hand_base_link"),
            EVAL.cup_grasp_anchor_priority("R_index_distal"))
        self.assertGreater(
            EVAL.cup_grasp_anchor_priority("R_index_distal"),
            EVAL.cup_grasp_anchor_priority("R_index_proximal"))
        self.assertEqual(
            EVAL.CUP_WELD_RELEASE_CONFIRM_STEPS,
            EVAL.weld_release_confirm_steps("cup", 1))
        self.assertEqual(1, EVAL.weld_release_confirm_steps("ball", 1))
        self.assertFalse(EVAL.cup_weld_open_confirmed({
            "valid": True, "grasp_release_requested": True,
            "open_hand_streak": EVAL.CUP_WELD_OPEN_STREAK_FRAMES - 1}))
        self.assertTrue(EVAL.cup_weld_open_confirmed({
            "valid": True, "grasp_release_requested": True,
            "open_hand_streak": EVAL.CUP_WELD_OPEN_STREAK_FRAMES}))

    def test_explicit_fist_never_freezes_at_a_partial_contact_pose(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": "fist", "strength": 1.0}
        policy.contact_grip_active = True
        policy.contact_grip_object = "cube"
        policy.contact_grip_targets = {"R_index_proximal_joint": 0.4}
        policy.contact_grip_links = ["R_thumb_distal", "R_index_intermediate"]
        policy.contact_grip_open_steps = 0
        policy._update_contact_grip(object())
        self.assertFalse(policy.contact_grip_active)
        self.assertEqual({}, policy.contact_grip_targets)

    def test_attached_ball_preserves_the_validated_three_finger_shape(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": "fist", "strength": 1.0}
        policy.last_hand = {"valid": True}
        policy.grasp_constraint = 99
        policy._ball_finger_servo = {
            "thumb": {"targets": {"R_thumb_proximal_yaw_joint": 1.25}},
            "index": {"targets": {"R_index_proximal_joint": 1.45}},
            "middle": {"targets": {"R_middle_proximal_joint": 1.60}},
        }
        policy.names = {
            "R_thumb_proximal_yaw_joint": 0,
            "R_index_proximal_joint": 1,
            "R_middle_proximal_joint": 2,
        }
        policy.action = np.array([0.30, 0.40, 0.50], dtype=np.float64)
        env = SimpleNamespace(
            task_name="balltrashcan", task=SimpleNamespace(objects={"ball": 7}))

        policy._update_contact_grip(env)

        np.testing.assert_allclose(policy.action, [1.25, 1.45, 1.60])

    def test_five_finger_ball_grasp_keeps_closing_after_sidewall_touch(self):
        from types import SimpleNamespace

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.last_pinch = {"finger": "fist", "strength": 0.8}
        policy._ball_pinch_active = True
        policy._ball_thumb_gate_open = False
        policy.grasp_constraint = None
        policy.grasp_feedback = {"object": None}
        policy.contact_grip_active = False
        policy.contact_grip_object = None
        policy.contact_grip_targets = {}
        policy.contact_grip_links = []
        policy.contact_grip_count = 0
        policy.contact_grip_open_steps = 0
        policy.grasp_release_confirm_steps = 3
        policy.hand_names = [
            "R_thumb_distal_joint", "R_index_intermediate_joint",
            "R_middle_intermediate_joint", "R_ring_intermediate_joint",
            "R_pinky_intermediate_joint"]
        policy.names = {name: index for index, name in enumerate(policy.hand_names)}
        policy.action = np.ones(5, dtype=np.float64)
        env = SimpleNamespace(
            robot_id=1, client=0, task=SimpleNamespace(objects={"ball": 2}),
            action_joint_indices=[10, 11, 12, 13, 14])
        link_names = {
            10: b"R_thumb_distal",
            11: b"R_index_intermediate",
            12: b"R_middle_intermediate",
            13: b"R_ring_intermediate",
            14: b"R_pinky_intermediate",
        }

        def joint_info(_body, link, **_kwargs):
            info = [0] * 13
            info[12] = link_names[link]
            return info

        contact_rows = []
        for link in range(10, 15):
            contact = [0] * 14
            contact[3] = link
            contact[9] = 1.0
            contact_rows.append(contact)

        with patch.object(EVAL.p, "getContactPoints",
                          return_value=contact_rows), \
                patch.object(EVAL.p, "getJointInfo", side_effect=joint_info), \
                patch.object(EVAL, "contact_wrench_force_closure",
                             return_value=True), \
                patch.object(
                    EVAL.p, "getBasePositionAndOrientation",
                    return_value=([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])), \
                patch.object(EVAL.p, "getJointState",
                             return_value=[0.6, 0.0, 0.0, 0.0, 0.0]):
            for frame in (1, 2, 3):
                policy.frames = frame
                policy._update_contact_grip(env)
        self.assertTrue(policy.contact_grip_active)
        self.assertEqual("ball", policy.contact_grip_object)
        self.assertEqual({}, policy.contact_grip_targets)
        self.assertTrue(np.all(policy.action >= 0.6))
        self.assertTrue(np.all(policy.action <= 1.0))
        self.assertEqual(EVAL.BALL_GRASP_SETTLE_FRAMES,
                         policy._grasp_settle_frames)

    def test_capture_precloses_thumb_index_and_middle_without_contact(self):
        for finger in ("thumb", "index", "middle"):
            self.assertTrue(EVAL.ball_enclosure_finger_assist(
                finger, needs_enclosure=True, assist_sidewalls=True,
                capture_active=True, pinch_active=True,
                has_contact=False, capture_centered=False))
        self.assertFalse(EVAL.ball_enclosure_finger_assist(
            "index", needs_enclosure=True, assist_sidewalls=True,
            capture_active=False, pinch_active=False,
            has_contact=True, capture_centered=True))
        self.assertFalse(EVAL.ball_enclosure_finger_assist(
            "ring", needs_enclosure=True, assist_sidewalls=True,
            capture_active=True, pinch_active=True,
            has_contact=True, capture_centered=True))
        self.assertTrue(EVAL.ball_enclosure_finger_assist(
            "pinky", needs_enclosure=True, assist_sidewalls=True,
            capture_active=True, pinch_active=True,
            has_contact=True, capture_centered=True))

    def test_cube_grasp_uses_only_thumb_and_index_pads(self):
        for name in (
                "R_thumb_distal", "R_thumb_intermediate",
                "R_index_distal", "R_index_intermediate"):
            self.assertTrue(EVAL.cube_two_finger_tip_link(name), name)
        for name in (
                "R_hand_base_link", "R_thumb_proximal",
                "R_index_proximal", "R_middle_distal",
                "R_middle_intermediate", "R_ring_intermediate",
                "R_pinky_intermediate"):
            self.assertFalse(EVAL.cube_two_finger_tip_link(name), name)
        self.assertTrue(EVAL.two_finger_grasp_contact_ready([
            "R_thumb_distal", "R_index_intermediate"]))
        self.assertFalse(EVAL.two_finger_grasp_contact_ready([
            "R_thumb_distal"]))
        self.assertFalse(EVAL.two_finger_grasp_contact_ready([
            "R_index_distal", "R_middle_distal"]))

    def test_g1_hand_links_are_classified_like_the_word_named_hands(self):
        """g1 names its hand segments with digits; the pads must still be found.

        2026-12-05: only the words ``distal`` / ``intermediate`` / ``proximal`` were
        read, so every g1 hand link scored 0 and the camera policy filtered *all* of
        them against the grasped object (the run report said
        ``ball_tip_collision_links = 0``): the fingers closed straight through the cube
        and nothing could be picked up.
        """
        self.assertEqual("proximal", EVAL.hand_link_segment("R_index_proximal"))
        self.assertEqual("intermediate",
                         EVAL.hand_link_segment("right_hand_index_1_link"))
        self.assertEqual("distal", EVAL.hand_link_segment("right_hand_thumb_2_joint"))
        self.assertEqual("palm", EVAL.hand_link_segment("right_hand_palm_link"))
        self.assertEqual("", EVAL.hand_link_segment("right_wrist_yaw_link"))
        # 手指垫：g1 的两个指节手指 + 三节拇指的远端
        for name in ("right_hand_thumb_1_link", "right_hand_thumb_2_link",
                     "right_hand_index_1_link", "right_hand_middle_1_link"):
            self.assertTrue(EVAL.ball_tip_collision_link(name), name)
            self.assertTrue(EVAL.cube_two_finger_tip_link(name, "g1"), name)
        # 根部、掌心不给抓取垫
        for name in ("right_hand_thumb_0_link", "right_hand_index_0_link",
                     "right_hand_middle_0_link", "right_hand_palm_link"):
            self.assertFalse(EVAL.ball_tip_collision_link(name), name)
            self.assertFalse(EVAL.cube_two_finger_tip_link(name, "g1"), name)
        # 两根手指的手：中指也是夹爪，h1_2/gr1_t2 的同类规则不变
        self.assertFalse(EVAL.cube_two_finger_tip_link(
            "right_hand_middle_1_link"), "g1 pads default to thumb/index")
        self.assertFalse(EVAL.cube_two_finger_tip_link("R_middle_intermediate", "h1_2"))
        self.assertTrue(EVAL.cube_two_finger_tip_link("R_index_intermediate", "h1_2"))
        # 焊接触发要用的优先级与「可当抓取锚点」判据
        self.assertEqual(5, EVAL.grasp_contact_link_priority("right_hand_index_1_link"))
        self.assertEqual(4, EVAL.grasp_contact_link_priority("right_hand_index_0_link"))
        self.assertTrue(EVAL.grasp_anchor_link_valid("right_hand_index_1_link"))
        self.assertGreater(
            EVAL.ball_grasp_anchor_priority("right_hand_index_1_link"),
            EVAL.ball_grasp_anchor_priority("right_hand_thumb_1_link"))
        # policy 里「这对接触能不能焊」的那条链：拇指 + 食指都在，且至少一个
        # 达到 CONTACT_WELD_OBJECTS 的优先级下限（2）。
        contact_names = ["right_hand_index_1_link", "right_hand_thumb_2_link"]
        self.assertTrue(EVAL.two_finger_grasp_contact_ready(contact_names))
        self.assertGreaterEqual(
            max(EVAL.ball_grasp_anchor_priority(name) for name in contact_names), 2)

    def test_attached_cube_holds_the_thumb_and_index_targets(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_hand = {"valid": True}
        policy.last_pinch = {"finger": "index", "strength": 0.5}
        policy.grasp_constraint = 99
        policy.grasp_hold_targets = {
            "R_thumb_proximal_yaw_joint": 1.1,
            "R_index_proximal_joint": 0.8,
        }
        policy.names = {
            "R_thumb_proximal_yaw_joint": 0,
            "R_index_proximal_joint": 1,
        }
        policy.action = np.zeros(2, dtype=np.float64)
        env = SimpleNamespace(
            task_name="pickcube",
            task=SimpleNamespace(objects={"cube": 7}))

        policy._update_contact_grip(env)

        np.testing.assert_allclose(policy.action, [1.1, 0.8])

    def test_cube_does_not_freeze_after_two_contacts_before_weld(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_hand = {"valid": True}
        policy.last_pinch = {"finger": "index", "strength": 0.7}
        policy.grasp_assist_enabled = True
        policy.manual_grasp = False
        policy.side = "right"
        policy.grasp_min_contacts = 2
        policy.manual_grasp = False
        policy.grasp_constraint = None
        policy.contact_grip_active = True
        policy.contact_grip_object = "cube"
        policy.contact_grip_targets = {"R_index_proximal_joint": 0.4}
        policy.contact_grip_links = ["R_thumb_distal", "R_index_distal"]
        policy.contact_grip_open_steps = 0
        policy.action = np.array([0.6], dtype=np.float64)
        env = SimpleNamespace(
            task_name="pickcube",
            task=SimpleNamespace(objects={"cube": 7}))

        policy._update_contact_grip(env)

        self.assertFalse(policy.contact_grip_active)
        self.assertEqual({}, policy.contact_grip_targets)
        self.assertEqual([0.6], policy.action.tolist())

    def test_contact_wrench_requires_opposing_force_directions(self):
        center = np.zeros(3, dtype=np.float64)
        directions = (
            # PyBullet contactNormalOnB points from the ball toward the hand.
            ([0.03, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([-0.03, 0.0, 0.0], [-1.0, 0.0, 0.0]),
            ([0.0, 0.03, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, -0.03, 0.0], [0.0, -1.0, 0.0]),
            ([0.0, 0.0, 0.03], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, -0.03], [0.0, 0.0, -1.0]),
        )
        enclosed = []
        for point, normal in directions:
            contact = [0] * 11
            contact[6] = point
            contact[7] = normal
            contact[8] = 0.0
            contact[9] = 1.0
            contact[10] = 2.0
            enclosed.append(contact)
        self.assertTrue(EVAL.contact_wrench_force_closure(
            enclosed, center, moment_scale_m=0.03))
        one_sided = []
        for point in ([0.0, 0.0, 0.03], [0.02, 0.0, 0.03]):
            contact = [0] * 11
            contact[6] = point
            contact[7] = [0.0, 0.0, 1.0]
            contact[9] = 1.0
            contact[10] = 2.0
            one_sided.append(contact)
        self.assertFalse(EVAL.contact_wrench_force_closure(
            one_sided, center, moment_scale_m=0.03))
        self.assertFalse(EVAL.contact_wrench_force_closure(
            enclosed, center, friction_coefficient=0.0,
            moment_scale_m=0.03))

    def test_contact_slip_ratio_uses_tangential_and_normal_forces(self):
        contact = [0] * 14
        contact[9] = 4.0
        contact[10] = 2.0
        contact[12] = 2.0
        self.assertAlmostEqual(
            EVAL.contact_tangential_force(contact),
            np.sqrt(8.0))
        self.assertAlmostEqual(
            EVAL.contact_slip_ratio(contact), np.sqrt(8.0) / 4.0)
        contact[9] = 0.0
        self.assertEqual(EVAL.contact_slip_ratio(contact), 0.0)
        contact[8] = -0.0015
        self.assertAlmostEqual(
            EVAL.contact_penetration_m(contact), 0.0015)
        self.assertLess(
            EVAL.contact_servo_target(
                0.40, 0.80, 0.0, penetration_m=0.0015),
            0.40)
        self.assertGreater(
            EVAL.contact_servo_target(
                0.40, 0.80, 0.0, penetration_m=0.0005),
            0.40)

    def test_contact_servo_preloads_without_freezing_after_touch(self):
        self.assertGreater(
            EVAL.contact_servo_target(0.40, 0.80, 1.0), 0.40)
        self.assertAlmostEqual(
            EVAL.contact_servo_target(0.40, 0.80, 3.0), 0.40)
        self.assertLess(
            EVAL.contact_servo_target(0.40, 0.80, 150.0), 0.40)

    def test_ball_capture_latches_with_one_contact_and_survives_frames(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.frames = 300
        policy.contact_grip_active = False
        policy.last_hand = {"valid": True}
        locked = np.diag([1.0, -1.0, -1.0])
        prepose = np.eye(3, dtype=np.float64)
        policy.ball_prepose_hand_frame_base = prepose
        policy.adapter = SimpleNamespace(
            hand_geometry_base=lambda side: locked)
        policy.bridge = SimpleNamespace(
            hand_frame_target=lambda: {
                "right": np.zeros((3, 3), dtype=np.float64)})

        target = np.array([0.42, -0.18, 1.14])
        self.assertTrue(policy._latch_ball_capture(
            300, 0.014, 1, ball_position=target))
        self.assertEqual(
            300 + EVAL.BALL_CAPTURE_LATCH_FRAMES,
            policy._ball_capture_until_frame)
        self.assertEqual(1, policy._ball_capture_trigger_contacts)
        np.testing.assert_allclose(policy._ball_capture_hand_frame, locked)
        self.assertFalse(np.allclose(
            policy._ball_capture_hand_frame, prepose),
            "capture must store the current hand frame, not the build-time frame")
        np.testing.assert_allclose(
            policy._ball_capture_target_position, target)

        policy.frames = 301
        self.assertTrue(policy._latch_ball_capture(301, 0.080, 0))
        self.assertEqual(
            300 + EVAL.BALL_CAPTURE_LATCH_FRAMES,
            policy._ball_capture_until_frame)
        self.assertTrue(EVAL.ball_capture_is_active(
            301, policy._ball_capture_until_frame))
        self.assertFalse(EVAL.ball_capture_is_active(
            policy._ball_capture_until_frame + 1,
            policy._ball_capture_until_frame))

    def test_ball_capture_does_not_latch_outside_the_grasp_center(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.frames = 40
        policy.contact_grip_active = False
        policy.last_hand = {"valid": True}
        policy._ball_capture_until_frame = -1

        self.assertFalse(policy._latch_ball_capture(40, 0.061, 2))
        self.assertEqual(-1, policy._ball_capture_until_frame)

    def test_ball_capture_has_contact_entry_and_centering_phases(self):
        self.assertTrue(EVAL.ball_capture_entered(0.060, 0))
        self.assertTrue(EVAL.ball_capture_entered(0.014, 0))
        self.assertFalse(EVAL.ball_capture_entered(0.061, 2))
        self.assertFalse(EVAL.ball_capture_entered(None, 2))

    def test_capture_uses_ball_position_snapshot(self):
        current = np.array([0.5, 0.0, 1.1])
        latched = np.array([0.42, -0.18, 1.14])
        np.testing.assert_allclose(
            EVAL.ball_capture_target_position(current, latched), latched)
        np.testing.assert_allclose(
            EVAL.ball_capture_target_position(current, None), current)

    def test_ball_contact_servo_uses_a_lightweight_motor_budget(self):
        self.assertLessEqual(EVAL.BALL_CONTACT_MOTOR_FORCE_N, 6.0)
        self.assertGreater(EVAL.BALL_CONTACT_MOTOR_FORCE_N, 0.0)
        self.assertEqual(
            EVAL.BALL_RING_MOTOR_FORCE_N,
            EVAL.ball_finger_motor_force("R_ring_intermediate_joint", 600.0))
        self.assertEqual(
            EVAL.BALL_PINKY_MOTOR_FORCE_N,
            EVAL.ball_finger_motor_force("R_pinky_intermediate_joint", 600.0))
        self.assertEqual(
            EVAL.BALL_CONTACT_MOTOR_FORCE_N,
            EVAL.ball_finger_motor_force("R_index_intermediate_joint", 600.0))
        self.assertAlmostEqual(
            0.30, EVAL.ball_ring_gentle_target([1.2, 1.2]))

    def test_ball_contact_servo_is_decimated_to_reduce_chatter(self):
        self.assertFalse(EVAL.contact_grip_update_due(
            "balltrashcan", 1, 3))
        self.assertTrue(EVAL.contact_grip_update_due(
            "balltrashcan", 3, 3))
        self.assertTrue(EVAL.contact_grip_update_due("pickcube", 1, 3))
        self.assertTrue(EVAL.contact_grip_object_allowed(
            "balltrashcan", "ball"))
        self.assertFalse(EVAL.contact_grip_object_allowed(
            "balltrashcan", "trashcan"))
        self.assertTrue(EVAL.contact_grip_object_allowed(
            "pickcube", "cube"))

    def test_contact_force_filter_decays_instead_of_resetting(self):
        held = EVAL.filter_contact_force(4.0, 0.0)
        self.assertGreater(held, 0.0)
        self.assertAlmostEqual(
            held, 4.0 * EVAL.BALL_CONTACT_FORCE_DECAY)
        rising = EVAL.filter_contact_force(0.0, 5.0)
        self.assertGreater(rising, 0.0)
        self.assertLess(rising, 5.0)

    def test_capture_holds_commanded_palm_orientation(self):
        current = np.eye(3, dtype=np.float64)
        locked = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(
            EVAL.ball_capture_hand_frame(current, locked, True), locked)
        np.testing.assert_allclose(
            EVAL.ball_capture_hand_frame(current, locked, False), current)

    def test_ball_servo_keeps_uncontacted_fingers_closing(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.frames = 7
        policy.last_pinch = {"finger": "fist", "strength": 1.0}
        policy.last_hand = {"valid": True}
        policy.bridge = SimpleNamespace(
            hand_frame_target=lambda: {
                "right": np.eye(3, dtype=np.float64)})
        policy._ball_pinch_active = True
        policy.grasp_constraint = None
        policy.contact_grip_active = False
        policy.contact_grip_object = None
        policy.contact_grip_targets = {}
        policy.contact_grip_links = []
        policy.contact_grip_count = 0
        policy.contact_grip_open_steps = 0
        policy._ball_finger_holds = {}
        policy._ball_finger_held_groups = set()
        policy._ball_finger_servo = {}
        policy._ball_finger_forces = {}
        policy._ball_finger_commands = {}
        policy._ball_finger_servo_frame = -1
        policy.ball_enclosure_targets = {
            "R_thumb_distal_joint": 0.9,
            "R_ring_intermediate_joint": 1.2,
            "R_pinky_intermediate_joint": 1.1,
        }
        policy.grasp_link = 1
        policy.ball_pinch_center_local = np.zeros(3, dtype=np.float64)
        policy._grasp_settle_frames = 0
        policy._grasp_settle_hand_frame = None
        policy._ball_grasp_lift_z = None
        policy.hand_names = [
            "R_thumb_distal_joint", "R_index_intermediate_joint",
            "R_middle_intermediate_joint", "R_ring_intermediate_joint",
            "R_pinky_intermediate_joint"]
        policy.names = {name: index for index, name in enumerate(policy.hand_names)}
        policy.action = np.array([0.2, 0.8, 0.8, 0.8, 0.8])
        env = SimpleNamespace(
            robot_id=1, client=0, task_name="balltrashcan",
            task=SimpleNamespace(objects={"ball": 2}),
            robot_loader=SimpleNamespace(all_joints={
                "R_thumb_proximal_yaw_joint": 100,
                "R_thumb_proximal_pitch_joint": 101}),
            action_joint_indices=list(range(10, 15)))
        link_names = {
            10: b"R_thumb_intermediate",
            11: b"R_index_intermediate",
        }

        def joint_info(_body, link, **_kwargs):
            info = [0] * 13
            info[12] = link_names[link]
            return info

        thumb_contact = [0] * 11
        thumb_contact[3] = 10
        thumb_contact[9] = 1.0
        index_contact = [0] * 11
        index_contact[3] = 11
        index_contact[9] = 1.0

        def joint_state(_body, joint, **_kwargs):
            if joint == 100:
                return [1.20, 0.0, 0.0]
            if joint == 101:
                return [0.50, 0.0, 0.0]
            return [0.4, 0.0, 0.0, 0.0, 0.0]

        with patch.object(EVAL.p, "getContactPoints",
                          side_effect=([
                              [thumb_contact, index_contact],
                              [thumb_contact, index_contact],
                              [index_contact],
                              [index_contact]])), \
                patch.object(EVAL.p, "getJointInfo", side_effect=joint_info), \
                patch.object(
                    EVAL.p, "getBasePositionAndOrientation",
                    return_value=([0.0, 0.0, 0.0],
                                  [0.0, 0.0, 0.0, 1.0])), \
                patch.object(
                    EVAL.p, "getLinkState",
                    return_value=[[0, 0, 0], [0, 0, 0, 1],
                                  [0, 0, 0], [0, 0, 0],
                                  [0, 0, 0], [0, 0, 0, 1]]), \
                patch.object(
                    EVAL.p, "multiplyTransforms",
                    return_value=([0.0, 0.0, 0.0],
                                  [0.0, 0.0, 0.0, 1.0])), \
                patch.object(EVAL.p, "getJointState", side_effect=joint_state):
            policy._update_contact_grip(env)
            policy.frames = 8
            policy._update_contact_grip(env)
            self.assertTrue(
                policy._ball_thumb_gate_open,
                "thumb opposition must open after the capture latch is active")
            self.assertIn("index", policy._ball_finger_held_groups)
            self.assertEqual(
            {"pinky"}, policy._ball_sidewall_assist)
            self.assertEqual(
                {"thumb", "pinky"},
                policy._ball_enclosure_assist)
            self.assertAlmostEqual(policy.action[1], 0.4)
            self.assertGreater(policy.action[2], 0.4)
            self.assertLess(policy.action[2], 0.8)
            policy.frames = 9
            policy._update_contact_grip(env)
            self.assertTrue(
                policy._ball_thumb_gate_open,
                "thumb opposition must stay latched after contact jitter")
            policy.frames = 10
            policy._ball_pinch_active = False
            policy.last_hand = {"valid": True}
            policy.last_pinch = {"finger": "fist", "strength": 1.0}
            policy._update_contact_grip(env)
        self.assertEqual(
            7 + EVAL.BALL_CAPTURE_LATCH_FRAMES,
            policy._ball_capture_until_frame)
        self.assertGreater(policy._ball_capture_until_frame, policy.frames)
        self.assertEqual(2, policy._ball_capture_trigger_contacts)
        self.assertIsNotNone(policy._ball_capture_hand_frame)
        self.assertTrue(policy._ball_thumb_gate_open)

    def test_camera_objects_stay_dynamic_in_manual_mouse_demo(self):
        self.assertFalse(EVAL.camera_objects_frozen("on", True))
        self.assertTrue(EVAL.camera_objects_frozen("on", False))
        self.assertFalse(EVAL.camera_objects_frozen("off", False))
        args = EVAL.build_parser().parse_args(["--allow-gui-mouse-picking"])
        self.assertTrue(args.allow_gui_mouse_picking)

    def test_dual_camera_policy_merges_each_side_by_joint_name(self):
        from types import SimpleNamespace

        dual = object.__new__(EVAL.DualCameraPolicy)
        dual.action = np.zeros(4, dtype=np.float64)
        dual.left = SimpleNamespace(
            arm_names={"left_arm"}, hand_names={"left_hand"},
            names={"left_arm": 0, "left_hand": 2},
            action=np.array([0.3, 9.0, 0.7, 9.0]))
        dual.right = SimpleNamespace(
            arm_names={"right_arm"}, hand_names={"right_hand"},
            names={"right_arm": 1, "right_hand": 3},
            action=np.array([8.0, 0.4, 8.0, 0.8]))
        np.testing.assert_allclose(
            dual._merged_action(), [0.3, 0.4, 0.7, 0.8])

    def test_camera_task_accepts_both_sides_and_routes_dual_policy(self):
        from types import SimpleNamespace

        args = EVAL.build_parser().parse_args(["--side", "both"])
        self.assertEqual("both", args.side)
        fake = SimpleNamespace(meta=lambda: {"camera": {"side": "both"}})
        with patch.object(
                EVAL, "DualCameraPolicy", return_value=fake) as dual, \
                patch.object(EVAL, "CameraPolicy") as single:
            actions, metadata = EVAL.build_actions(
                "camera", object(), side="both")
        self.assertIs(fake, actions)
        self.assertEqual("both", metadata["camera"]["side"])
        dual.assert_called_once()
        single.assert_not_called()

    def test_native_hand_targets_are_written_before_arm_motion_gate_opens(self):
        class _Angles:
            values = np.zeros(18, dtype=np.float64)

            def native_mapping_dofs(self):
                return self.values[1:]

        class _Retargeter:
            def retarget(self, _window):
                return SimpleNamespace(right_angles=_Angles(), right_valid=True)

        class _Adapter:
            def map(self, _dofs, pinch=None):
                return {"R_index_proximal_joint": 0.7,
                        "R_middle_proximal_joint": -0.4}, 2

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.hand_enabled = True
        policy.hand_retargeter = _Retargeter()
        policy.hand_adapter = _Adapter()
        policy.hand_backend_name = "geometric"
        policy.hand_limit_mode = "clamp"
        policy.action = np.zeros(4, dtype=np.float64)
        policy.names = {"R_index_proximal_joint": 1,
                        "R_middle_proximal_joint": 3}
        policy.hand_valid_frames = 0
        policy.hand_invalid_frames = 0
        policy.hand_clipped = 0
        policy.last_hand = {}
        policy._pinch_signal = lambda *_points: {
            "selected": (None, 0.0, None),
            "source": "none", "world": None, "image": None,
        }
        from teleoperation.robots.native_hand import PinchSignalStabilizer
        policy._pinch_stabilizer = PinchSignalStabilizer(hold_frames=8)
        policy.calibrated = True
        policy.tracking_frames = policy.startup_hold_frames = 12
        policy.tracking_started = False

        policy._update_hand(object())
        self.assertAlmostEqual(policy.action[1], 0.7)
        self.assertAlmostEqual(policy.action[3], -0.4)
        self.assertEqual(policy.hand_valid_frames, 1)
        self.assertEqual(policy.hand_clipped, 2)
        self.assertTrue(policy.last_hand["valid"])

    def test_cli_defaults_enable_camera_hands_with_faithful_limits(self):
        args = EVAL.build_parser().parse_args([])
        self.assertEqual(args.camera_hand, "on")
        self.assertEqual(args.hand_backend, "dex")
        self.assertEqual(args.hand_limit_mode, "clamp")
        self.assertEqual(args.camera_pinch_correction, "on")
        self.assertEqual(args.camera_table_clearance_mm, 60.0)
        self.assertEqual(args.camera_width, 640)
        self.assertEqual(args.camera_height, 480)
        self.assertEqual(args.camera_backend, "dshow")
        self.assertEqual(args.camera_arm_force, 200.0)
        self.assertEqual(args.camera_hand_force, 200.0)
        self.assertEqual(args.camera_ik_mode, "pose")
        self.assertEqual(args.camera_ik_solver, "paper")
        self.assertEqual(args.camera_wrist_pose, "on")
        self.assertEqual(args.camera_grasp_assist, "on")
        self.assertEqual(args.camera_freeze_objects, "on")
        self.assertEqual(args.camera_startup_motion_mm, 50.0)
        self.assertEqual(args.camera_startup_orientation_deg, 15.0)
        self.assertEqual(args.camera_startup_confirm_frames, 3)
        self.assertEqual(args.camera_target_deadband_mm, 2.0)
        self.assertEqual(args.camera_target_speed_mm_s, 600.0)
        self.assertFalse(args.camera_table_guard)
        self.assertFalse(args.allow_gui_mouse_picking)
        self.assertFalse(args.setup_gui_mouse_picking)

    def test_cli_accepts_lower_camera_resolution_for_cpu_frame_rate(self):
        args = EVAL.build_parser().parse_args([
            "--camera-width", "480", "--camera-height", "360"])
        self.assertEqual(args.camera_width, 480)
        self.assertEqual(args.camera_height, 360)

    def test_camera_meta_reports_the_directshow_backend(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.substeps = 12
        policy.input_npz = None
        policy.telemetry_path = None
        policy.arm_map = "posture"
        policy.arm_calibrate_mode = "track"
        policy.bridge = SimpleNamespace(calibration_frames=30)
        policy.hand_enabled = True
        policy.hand_backend_name = "dex"
        policy.hand_backend_note = "test"
        policy.hand_limit_mode = "clamp"
        policy.camera_resolution = [640, 480]
        policy.camera_backend = "dshow"
        policy.pinch_correction_enabled = True
        policy.mouse_setup = False
        policy.hand_names = []
        policy.table_clearance_m = 0.06
        policy.table_guard_enabled = False
        policy.grasp_assist_enabled = False
        policy.manual_grasp = False
        policy.sphere_cage_gap_m = 0.12
        policy.grasp_min_contacts = 2
        policy.grasp_pinch_threshold = 0.35
        policy.grasp_assist_excluded = set()
        policy.arm_force = 200.0
        policy.hand_force = 600.0
        policy.hand_smoothing = 0.25
        policy.ik_mode = "pose"
        policy.ik_solver = "paper"
        policy.wrist_pose = True
        policy.target_speed_m_s = 0.6
        policy.startup_hold_frames = 12
        policy.startup_motion_m = 0.05
        policy.startup_confirm_frames = 3
        policy.target_deadband_m = 0.002
        policy.freeze_objects = True
        policy.unmapped = []
        self.assertEqual(
            "dshow", policy.meta()["camera"]["camera_backend"])
        self.assertEqual(
            "track", policy.meta()["camera"]["calibrate_mode"])

    def test_pickplace_destination_plate_is_not_a_grasp_assist_candidate(self):
        self.assertEqual({"plate"}, set(EVAL.grasp_assist_excluded(
            "pickplacecube")))
        self.assertEqual(set(), set(EVAL.grasp_assist_excluded("pickcube")))
        self.assertEqual({"tray"}, set(EVAL.grasp_assist_excluded("pottray")))

    def test_pottray_pot_uses_fast_real_contact_confirmation(self):
        self.assertEqual(
            EVAL.BALL_GRASP_WELD_CONFIRM_STEPS,
            EVAL.fast_grasp_confirm_steps("pottray", "pot", 24))
        self.assertEqual(
            24, EVAL.fast_grasp_confirm_steps("pottray", "tray", 24))

    def test_sphere_cage_requires_fist_and_a_nearby_ball(self):
        self.assertTrue(EVAL.sphere_cage_applies("fist", True, True))
        self.assertFalse(EVAL.sphere_cage_applies("index", True, True))
        self.assertFalse(EVAL.sphere_cage_applies("middle", True, True))
        self.assertFalse(EVAL.sphere_cage_applies("fist", True, False))
        self.assertFalse(EVAL.sphere_cage_applies("fist", False, True))
        self.assertAlmostEqual(
            EVAL.sphere_cage_distance_limit([0.05, 0.10, 0.02]), 0.163578,
            places=5)

    def test_fist_hysteresis_bridges_a_short_classification_dropout(self):
        self.assertEqual(
            ("fist", 8), EVAL.hold_fist_gesture("fist", 0.3, 0))
        self.assertEqual(
            ("fist", 3), EVAL.hold_fist_gesture("index", 0.4, 4))
        self.assertEqual(
            ("index", 0), EVAL.hold_fist_gesture("index", 0.19, 4))

    def test_occluded_fist_at_palm_centre_still_requests_grasp(self):
        self.assertTrue(EVAL.grasp_intent_from_hand(None, 0.0, 0.65))
        self.assertFalse(EVAL.grasp_intent_from_hand(None, 0.0, 0.10))
        self.assertTrue(EVAL.grasp_intent_from_hand("fist", 0.8, 0.2))
        self.assertTrue(EVAL.explicit_open_requested(None, 0.05))
        self.assertTrue(EVAL.explicit_open_requested(None, 0.29))
        self.assertFalse(EVAL.explicit_open_requested(None, 0.31))
        self.assertFalse(EVAL.explicit_open_requested(None, 0.40))
        self.assertFalse(EVAL.explicit_open_requested("fist", 0.05))
        self.assertFalse(EVAL.ball_grasp_intent_from_hand(
            "index", 1.0, 0.23, "image"))
        self.assertTrue(EVAL.ball_grasp_intent_from_hand(
            "index", 1.0, 0.40, "image"))
        self.assertTrue(EVAL.ball_grasp_intent_from_hand(
            "index", 1.0, 0.10, "world"))

    def test_open_hand_releases_contact_grip_without_waiting(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": "fist", "strength": 1.0}
        policy.last_hand = {"grasp_release_requested": True}
        policy.contact_grip_active = True
        policy.contact_grip_object = "ball"
        policy.contact_grip_targets = {"R_index_proximal_joint": 0.4}
        policy.contact_grip_links = ["R_thumb_distal", "R_index_intermediate"]
        policy.contact_grip_open_steps = 0
        policy._update_contact_grip(object())
        self.assertFalse(policy.contact_grip_active)
        self.assertEqual({}, policy.contact_grip_targets)

    def test_ball_release_delays_collision_restore_while_fingers_open(self):
        policy = object.__new__(EVAL.CameraPolicy)
        self.assertGreaterEqual(EVAL.RELEASED_COLLISION_HOLD_STEPS, 48)
        policy._deferred_collision_body = 7
        policy._deferred_collision_links = [11, 12]
        policy._deferred_collision_steps = 2
        policy.ball_tip_collision_indices = {11}
        env = SimpleNamespace(robot_id=3, client=0)
        with patch.object(EVAL.p, "setCollisionFilterPair") as restore:
            policy._update_deferred_release_collisions(env)
            policy._update_deferred_release_collisions(env)
            restore.assert_not_called()
            policy._update_deferred_release_collisions(env)
        restore.assert_any_call(3, 7, 11, -1, 1, physicsClientId=0)
        restore.assert_any_call(3, 7, 12, -1, 0, physicsClientId=0)
        self.assertIsNone(policy._deferred_collision_body)
        self.assertEqual([], policy._deferred_collision_links)

    def test_ball_release_discards_weld_horizontal_and_spin_impulses(self):
        np.testing.assert_allclose(
            EVAL.gravity_only_release_velocity([0.4, -0.3, -0.2]),
            [0.0, 0.0, -0.2])

    def test_ball_force_closure_does_not_remain_stale_without_contacts(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_pinch = {"finger": None, "strength": 0.0}
        policy.last_hand = {"valid": True}
        policy._ball_pinch_active = False
        policy.contact_grip_active = False
        policy.contact_grip_object = None
        policy.contact_grip_targets = {}
        policy.contact_grip_links = []
        policy.contact_grip_open_steps = 0
        policy._ball_force_closure = True
        policy._ball_slip_ratio = 0.2
        policy._ball_slip_margin_ok = True
        env = SimpleNamespace(
            task_name="balltrashcan",
            task=SimpleNamespace(objects={"ball": 2}))
        policy._update_contact_grip(env)
        self.assertFalse(policy._ball_force_closure)
        self.assertFalse(policy._ball_slip_margin_ok)
        self.assertIsNone(policy._ball_slip_ratio)

    def test_ball_lift_step_is_limited_until_clear_of_the_table(self):
        limited, changed = EVAL.limit_pose_step(
            [0.3, 0.0, 1.1], [0.3, 0.0, 1.2], 0.004)
        np.testing.assert_allclose(limited, [0.3, 0.0, 1.104])
        self.assertTrue(changed)
        inside, changed = EVAL.limit_pose_step(
            [0.3, 0.0, 1.1], [0.3, 0.0, 1.102], 0.004)
        np.testing.assert_allclose(inside, [0.3, 0.0, 1.102])
        self.assertFalse(changed)

    def test_pinky_knuckle_not_fingertip_is_required_as_side_wall(self):
        self.assertTrue(EVAL.has_pinky_side_support([
            "R_thumb_distal", "R_index_intermediate",
            "R_middle_intermediate", "R_ring_intermediate",
            "R_pinky_proximal"]))
        self.assertTrue(EVAL.has_pinky_side_support([
            "R_pinky_intermediate"]))
        self.assertFalse(EVAL.has_pinky_side_support([
            "R_pinky_distal"]))
        self.assertFalse(EVAL.has_pinky_side_support([
            "R_ring_intermediate"]))

    def test_thumb_opposition_requires_pad_or_middle_link(self):
        self.assertTrue(EVAL.has_thumb_opposition([
            "R_thumb_distal"]))
        self.assertTrue(EVAL.has_thumb_opposition([
            "R_thumb_intermediate"]))
        self.assertFalse(EVAL.has_thumb_opposition([
            "R_thumb_proximal"]))
        self.assertTrue(EVAL.thumb_opposition_pose_ready(1.28, 0.46))
        self.assertFalse(EVAL.thumb_opposition_pose_ready(1.28, 0.20))
        self.assertTrue(EVAL.ball_thumb_gate_open(True, True))
        self.assertFalse(EVAL.ball_thumb_gate_open(True, False))
        self.assertTrue(EVAL.ball_thumb_gate_open(False, True))
        self.assertTrue(EVAL.latched_ball_thumb_gate(
            True, True, False, False))
        self.assertFalse(EVAL.latched_ball_thumb_gate(
            True, False, True, True))
        self.assertTrue(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_distal", "R_index_intermediate",
            "R_middle_intermediate"]))
        self.assertTrue(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_intermediate", "R_index_distal",
            "R_middle_distal"]))
        self.assertFalse(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_proximal", "R_index_intermediate"]))
        # 三点严格判据：环指不能顶替中指
        self.assertFalse(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_distal", "R_index_intermediate",
            "R_ring_intermediate"], two_finger_ok=False))
        # 两指捏（拇指 + 食指指腹）是合法抓法：2026-12-06 现场操作者就是这么捏的，
        # 以前要求三指同时接触，于是「捏住了却不焊」。
        self.assertTrue(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_distal", "R_index_intermediate"]))
        self.assertTrue(EVAL.ball_grasp_assist_contact_ready([
            "R_thumb_distal", "R_index_intermediate",
            "R_ring_intermediate"]))
        self.assertGreater(
            EVAL.ball_grasp_anchor_priority("R_index_intermediate"),
            EVAL.ball_grasp_anchor_priority("R_thumb_distal"))
        self.assertGreater(
            EVAL.ball_grasp_anchor_priority("R_thumb_distal"),
            EVAL.ball_grasp_anchor_priority("R_thumb_proximal"))
        self.assertTrue(EVAL.ball_tip_collision_link(
            "R_index_intermediate"))
        self.assertTrue(EVAL.ball_tip_collision_link(
            "R_thumb_distal"))
        self.assertFalse(EVAL.ball_tip_collision_link(
            "R_thumb_proximal_base"))
        self.assertFalse(EVAL.ball_tip_collision_link(
            "R_hand_base_link"))
        self.assertEqual(
            0.50, EVAL.ball_thumb_capture_target(1.10, 0.50, True))
        self.assertEqual(
            1.10, EVAL.ball_thumb_capture_target(1.10, 0.50, False))

    def test_half_fist_stays_partial_while_strong_fist_reaches_full_range(self):
        half = EVAL.fist_target_strength(0.50, 0.30)
        strong = EVAL.fist_target_strength(0.90, 0.30)
        occluded_strong = EVAL.fist_target_strength(0.80, 0.0)
        self.assertLess(half, 0.60)
        self.assertGreaterEqual(strong, 0.88)
        self.assertGreaterEqual(occluded_strong, 0.80)

    def test_hand_targets_stay_open_and_are_rate_limited(self):
        reference = np.zeros(6, dtype=np.float64)
        previous = np.zeros(6, dtype=np.float64)
        noisy = np.full(6, 0.5, dtype=np.float64)
        held = EVAL.stabilize_hand_targets(
            previous, noisy, 0.05, None, reference)
        np.testing.assert_allclose(held, 0.0)
        moved = EVAL.stabilize_hand_targets(
            previous, np.ones(6), 0.8, "fist", reference)
        np.testing.assert_allclose(moved, 0.50)

    def test_stationary_landmark_gate_ignores_small_jitter_but_not_motion(self):
        gate = EVAL.LandmarkStationaryGate(threshold=0.02, frames=3)
        points = np.zeros((21, 3), dtype=np.float64)
        points[:, 1] = np.linspace(0.0, 0.2, 21)
        self.assertFalse(gate.update(points))
        self.assertFalse(gate.update(points + [0.0005, 0.0, 0.0]))
        self.assertFalse(gate.update(points + [0.0008, 0.0, 0.0]))
        self.assertTrue(gate.update(points + [0.0006, 0.0, 0.0]))
        self.assertFalse(gate.update(points + [0.03, 0.0, 0.0]))
        self.assertEqual(0, gate.streak)

    def test_telemetry_serializes_numpy_values(self):
        self.assertEqual(3, EVAL.telemetry_json_default(np.int64(3)))
        self.assertEqual(
            [0.5, 1.0],
            EVAL.telemetry_json_default(np.array([0.5, 1.0])))

    def test_generic_grasp_prefers_contacting_finger_over_hand_base(self):
        self.assertEqual("right", EVAL.contact_link_side("R_index_intermediate"))
        self.assertEqual("left", EVAL.contact_link_side("left_wrist_yaw_link"))
        self.assertGreater(
            EVAL.grasp_contact_link_priority("R_thumb_distal"),
            EVAL.grasp_contact_link_priority("R_hand_base_link"))
        self.assertGreater(
            EVAL.grasp_contact_link_priority("R_index_intermediate"),
            EVAL.grasp_contact_link_priority("R_hand_palm_link"))
        self.assertGreater(
            EVAL.grasp_contact_link_priority("R_hand_palm_link"),
            EVAL.grasp_contact_link_priority("R_hand_base_link"))
        self.assertFalse(EVAL.grasp_anchor_link_valid("R_hand_base_link"))
        self.assertFalse(EVAL.grasp_anchor_link_valid("R_wrist_yaw_link"))
        self.assertFalse(EVAL.grasp_anchor_link_valid("R_forearm_link"))
        self.assertTrue(EVAL.grasp_anchor_link_valid("R_index_intermediate"))
        self.assertTrue(EVAL.grasp_anchor_link_valid("R_hand_palm_link"))
        self.assertTrue(EVAL.grasp_anchor_link_valid(
            "R_forearm_link", "pottray"))
        self.assertEqual(
            0, EVAL.grasp_min_link_priority("pottray", "pot"))

    def test_pottomato_success_requires_a_finger_or_palm_contact_proxy(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.tracking_started = True
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_constraint_parent_name = None
        policy.grasp_constraint_anchor_world = None
        env = SimpleNamespace(task_name="pottomato")

        self.assertFalse(policy.success_allowed(env)[0])
        policy.grasp_constraint = 99
        policy.grasped_object = "tomato"
        policy.grasp_constraint_parent_name = "R_hand_base_link"
        policy.grasp_constraint_anchor_world = [0.3, 0.0, 1.1]
        self.assertFalse(policy.success_allowed(env)[0])
        policy.grasp_constraint_parent_name = "R_index_intermediate"
        self.assertEqual((True, ""), policy.success_allowed(env))
        policy.grasp_constraint_anchor_world = None
        self.assertFalse(policy.success_allowed(env)[0])

    def test_generic_grasp_welds_the_stable_contact_on_both_surfaces(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.grasp_assist_enabled = True
        policy.manual_grasp = False
        policy.side = "right"
        policy.grasp_min_contacts = 2
        policy.grasp_pinch_threshold = 0.35
        policy.grasp_link = 2
        policy.grasp_link_name = "R_hand_base_link"
        policy.grasp_assist_excluded = set()
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_attach_count = 0
        policy.grasp_release_count = 0
        policy.grasp_attach_confirm_steps = 12
        policy.grasp_release_confirm_steps = 1
        policy.grasp_max_attach_gap_m = 0.12
        policy.grasp_candidate_steps = 0
        policy.grasp_candidate_key = None
        policy.grasp_candidate_anchor_link = None
        policy.grasp_candidate_anchor_world = None
        policy.grasp_candidate_anchor_local = None
        policy.grasp_candidate_anchor_object_local = None
        policy.grasp_open_steps = 0
        policy.grasp_rejected_distance = 0
        policy.grasp_hold_targets = {}
        policy.last_pinch = {"finger": None, "strength": 0.0}
        policy.last_hand = {"valid": True}
        # The real contact set, not image-space pinch strength, authorizes this
        # generic contact grasp after the contact servo has stopped closure.
        policy.contact_grip_active = True
        policy.contact_grip_object = "tomato"
        policy._capture_event_snapshot = lambda *_args, **_kwargs: None
        env = SimpleNamespace(
            client=3, robot_id=7, task_name="pottomato",
            task=SimpleNamespace(objects={"tomato": 11}))
        contacts = [[0] * 14, [0] * 14]
        contacts[0][3], contacts[0][9] = 13, 1.0
        contacts[1][3], contacts[1][9] = 14, 1.0

        def joint_info(_body, link, **_kwargs):
            info = [0] * 17
            info[12] = {
                2: b"R_hand_base_link",
                10: b"R_index_distal",
                12: b"R_hand_palm_link",
                13: b"R_wrist_yaw_link",
                14: b"R_forearm_link",
                15: b"R_middle_distal"}[link]
            return info

        def link_state(_body, link, **_kwargs):
            position = {
                2: (0.30, 0.0, 0.0),
                10: (0.28, 0.0, 0.0),
                12: (0.31, 0.0, 0.0),
                13: (0.34, 0.0, 0.0),
                14: (0.36, 0.0, 0.0),
                15: (0.27, 0.0, 0.0),
            }[link]
            return [position, [0, 0, 0, 1], position, position,
                    position, [0, 0, 0, 1], position]

        def invert_transform(position, _orientation, **_kwargs):
            return tuple(-np.asarray(position, dtype=np.float64)), [
                0, 0, 0, 1]

        def multiply_transform(position, _orientation, local_position,
                               _local_orientation, **_kwargs):
            return (
                np.asarray(position, dtype=np.float64)
                + np.asarray(local_position, dtype=np.float64)).tolist(), [
                    0, 0, 0, 1]

        with patch.object(EVAL.p, "getDynamicsInfo",
                          return_value=(0.20,)), \
                patch.object(EVAL.p, "getContactPoints",
                             return_value=contacts), \
                patch.object(EVAL.p, "getJointInfo",
                             side_effect=joint_info), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.30, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState",
                             side_effect=link_state), \
                patch.object(EVAL.p, "invertTransform",
                             side_effect=invert_transform), \
                patch.object(EVAL.p, "multiplyTransforms",
                             side_effect=multiply_transform), \
                patch.object(EVAL.p, "createConstraint",
                             return_value=99) as create:
            # Wrist and forearm contact cannot become a generic grasp anchor.
            for _ in range(3):
                policy._update_grasp_assist(env)
            self.assertIsNone(policy.grasp_constraint)

            # The subsequent actual index-finger contact is the object point
            # welded after two stable physics updates.
            contacts[0][3] = 10
            contacts[0][5] = [0.29, 0.001, 0.002]
            contacts[1][3] = 12
            contacts[1][5] = [0.30, -0.001, 0.002]
            contacts.append([0] * 14)
            contacts[2][3], contacts[2][9] = 15, 5.0
            contacts[2][5] = [0.28, 0.002, 0.002]
            policy.grasp_candidate_key = "tomato"
            policy.grasp_candidate_anchor_link = 10
            for _ in range(EVAL.BALL_GRASP_WELD_CONFIRM_STEPS):
                policy._update_grasp_assist(env)

        self.assertEqual(99, policy.grasp_constraint)
        self.assertEqual(10, policy.grasp_constraint_parent_link)
        self.assertEqual("R_index_distal",
                         policy.grasp_constraint_parent_name)
        np.testing.assert_allclose(
            create.call_args.kwargs["parentFramePosition"],
            [0.01, 0.001, 0.002])
        np.testing.assert_allclose(
            create.call_args.kwargs["childFramePosition"],
            [-0.01, 0.001, 0.002])
        np.testing.assert_allclose(
            policy.grasp_constraint_anchor_world,
            [0.29, 0.001, 0.002])

    def test_a_single_fingertip_resting_on_the_cube_does_not_attach_it(self):
        """一根食指搭在方块上不许把方块「吸」起来，必须拇指+食指都真的夹住。

        2026-12-06 现场：三个手指没夹住，方块却跟着手走了。原因是 ``link_names``
        对**所有**同名接触记账（不看优先级/深度），于是单指接触也能让
        ``two_finger_grasp_contact_ready`` 成立，方块被焊在那一根指尖上。
        """
        policy = object.__new__(EVAL.CameraPolicy)
        policy.grasp_assist_enabled = True
        policy.manual_grasp = False
        policy.side = "right"
        policy.grasp_min_contacts = 2
        policy.grasp_pinch_threshold = 0.35
        policy.grasp_link = 2
        policy.grasp_link_name = "right_hand_palm_link"
        policy.grasp_assist_excluded = set()
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_attach_count = 0
        policy.grasp_release_count = 0
        policy.grasp_attach_confirm_steps = 12
        policy.grasp_release_confirm_steps = 1
        policy.grasp_max_attach_gap_m = 0.12
        policy.grasp_candidate_steps = 0
        policy.grasp_candidate_key = None
        policy.grasp_candidate_anchor_link = None
        policy.grasp_candidate_anchor_world = None
        policy.grasp_candidate_anchor_local = None
        policy.grasp_candidate_anchor_object_local = None
        policy.grasp_open_steps = 0
        policy.grasp_rejected_distance = 0
        policy.grasp_hold_targets = {}
        policy.last_pinch = {"finger": "index", "strength": 0.8}
        policy.last_hand = {"valid": True}
        policy.contact_grip_active = False
        policy.frames = 300
        policy.event_snapshot_dir = None
        policy._capture_event_snapshot = lambda *_a, **_k: None
        env = SimpleNamespace(
            client=3, robot_id=7, robot_type="g1", task_name="pickcube",
            task=SimpleNamespace(objects={"cube": 11}))
        policy.hand_names = []
        policy.names = {}

        def contact(link, point, penetration_mm=3.0):
            entry = [0] * 14
            entry[3], entry[5] = link, point
            entry[8], entry[9] = -penetration_mm / 1000.0, 2.0
            return entry

        # 真夹住时接触常压进几毫米（600 N 指力），用 1 mm 当判据会「夹住了却不焊」。
        index_only = [contact(10, [0.28, 0.0, 0.0])]
        pinch = [contact(10, [0.28, 0.0, 0.0]),
                 contact(12, [0.26, 0.0, 0.0])]

        def joint_info(_body, link, **_kwargs):
            info = [0] * 17
            info[12] = {
                2: b"right_hand_palm_link",
                10: b"right_hand_index_1_link",
                12: b"right_hand_thumb_2_link"}[link]
            return info

        def link_state(_body, link, **_kwargs):
            position = {2: (0.30, 0.0, 0.0), 10: (0.28, 0.0, 0.0),
                        12: (0.26, 0.0, 0.0)}[link]
            return [position, [0, 0, 0, 1], position, position,
                    position, [0, 0, 0, 1], position]

        with patch.object(EVAL.p, "getDynamicsInfo", return_value=(0.20,)), \
                patch.object(EVAL.p, "getContactPoints",
                             side_effect=lambda **_k: index_only), \
                patch.object(EVAL.p, "getJointInfo", side_effect=joint_info), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.28, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState", side_effect=link_state), \
                patch.object(EVAL.p, "invertTransform",
                             side_effect=lambda position, _o, **_k: (
                                 tuple(-np.asarray(position, dtype=np.float64)),
                                 [0, 0, 0, 1])), \
                patch.object(EVAL.p, "multiplyTransforms",
                             side_effect=lambda p_, _o, local, _lo, **_k: (
                                 (np.asarray(p_, dtype=np.float64)
                                  + np.asarray(local, dtype=np.float64)).tolist(),
                                 [0, 0, 0, 1])), \
                patch.object(EVAL.p, "createConstraint",
                             return_value=99) as create, \
                patch.object(EVAL.p, "setCollisionFilterPair"):
            for _ in range(4 * EVAL.BALL_GRASP_WELD_CONFIRM_STEPS):
                policy._update_grasp_assist(env)
            create.assert_not_called()
            self.assertIsNone(policy.grasp_constraint)
            # 拇指也真的接触之后才允许焊接（这时才像「手指夹住」）。
            index_only[:] = pinch
            for _ in range(2 * EVAL.BALL_GRASP_WELD_CONFIRM_STEPS):
                policy._update_grasp_assist(env)
        self.assertEqual(99, policy.grasp_constraint)
        self.assertIn(policy.grasp_constraint_parent_name,
                      ("right_hand_index_1_link", "right_hand_thumb_2_link"))

    def test_pickplace_success_needs_the_cube_resting_on_the_plate(self):
        """「放下去」才算成功：举在盘上方、还在动、或者没放到盘上都不算。

        2026-12-06 现场：原来 ``_is_above(cube, plate, 0.05)`` 只要 xy 在盘心 5 cm 内、
        z 比盘高就算成功 —— 那一场 final 里方块还在手上、比盘高 11 cm 也被判成功。
        """
        from teleoperation.simulation.tasks.basic import PickPlaceCube

        task = object.__new__(PickPlaceCube)
        task.objects = {"cube": 1, "plate": 2}
        task.client = 3
        plate = np.array([0.3213, 0.04, 0.8158])
        rest_z = float(plate[2]) + 0.005 + 0.02
        state = {"cube": plate + np.array([0.01, 0.0, 0.025]),
                 "plate": plate, "speed": 0.0}

        task.get_object_position = lambda name: state[name]

        def base_velocity(_body, **_kwargs):
            return [state["speed"], 0.0, 0.0], [0.0, 0.0, 0.0]

        with patch.object(EVAL.p, "getBaseVelocity", side_effect=base_velocity):
            self.assertTrue(task.resting_on_plate())
            self.assertTrue(task.check_success())
            state["cube"] = np.array([0.3313, 0.04, rest_z + 0.11])   # 举在盘上方
            self.assertFalse(task.resting_on_plate())
            state["cube"] = np.array([0.3313, 0.04, rest_z])
            state["speed"] = 0.6                                      # 还在动
            self.assertFalse(task.resting_on_plate())
            state["speed"] = 0.0
            state["cube"] = np.array([0.3313, 0.20, rest_z])          # 放到盘旁边
            self.assertFalse(task.resting_on_plate())

    def test_pickplace_camera_gate_requires_the_cube_released(self):
        """相机入口：手里还焊着方块（举在盘上方）不算成功，必须已经松手。"""
        policy = object.__new__(EVAL.CameraPolicy)
        env = SimpleNamespace(task_name="pickplacecube")
        policy.grasp_constraint = 99
        allowed, reason = policy.success_allowed(env)
        self.assertFalse(allowed)
        self.assertIn("released", reason)
        policy.grasp_constraint = None
        self.assertTrue(policy.success_allowed(env)[0])
        # 其它任务不受这条影响
        policy.grasp_constraint = 99
        self.assertTrue(policy.success_allowed(
            SimpleNamespace(task_name="pickcube"))[0])

    def test_pottomato_accepts_tomato_anywhere_over_pot(self):
        from teleoperation.simulation.tasks.bimanual import PotTomato

        task = object.__new__(PotTomato)
        positions = {
            "pot": np.array([0.5, 0.2, 1.1]),
            "tomato": np.array([0.515, 0.2, 1.13]),
        }
        task.get_object_position = lambda name: positions[name]
        self.assertTrue(task.check_success())
        positions["tomato"] = np.array([0.53, 0.2, 1.13])
        self.assertTrue(task.check_success())
        positions["tomato"] = np.array([0.59, 0.2, 1.13])
        self.assertFalse(task.check_success())

    def test_paper_snapshot_focuses_on_the_task_object(self):
        positions = {
            "table": [0.8, -0.1, 1.1],
            "ball": [0.45, 0.2, 1.2],
            "trashcan": [0.5, 0.2, 1.2],
        }
        self.assertEqual(
            positions["ball"], EVAL.snapshot_focus_target(positions))

    def test_lift_event_snapshot_is_taken_once_the_object_leaves_the_table(self):
        """``process/lift/`` 拍在物体离台之后，而不是接触那一帧。

        2026-12-06 现场：``process/grasp/`` 是在焊接建立那一帧拍的，物体还在台面上，
        论文要的「拿起来了」那张缺失。这里按高度差（``LIFT_SNAPSHOT_M``）补一张。
        """
        policy = object.__new__(EVAL.CameraPolicy)
        policy.event_snapshot_dir = Path("snapshots")
        policy.event_snapshots = []
        policy.frames = 500
        policy.side = "right"
        policy.grasped_object = "cube"
        policy._grasp_attach_object_z = 0.83
        policy._lift_snapshot_taken = False
        env = SimpleNamespace(task_name="pickcube", robot_type="g1", client=7,
                              task=SimpleNamespace(objects={"cube": 42}))
        heights = iter([0.84, 0.86, 0.90, 0.95])
        with patch.object(EVAL.p, "getBasePositionAndOrientation",
                          side_effect=lambda *args, **kwargs: (
                              [0.3, -0.1, next(heights)], [0, 0, 0, 1])), \
                patch.object(EVAL, "snapshot", return_value=True) as shot:
            for _ in range(4):
                policy._maybe_capture_lift_snapshot(env)
        # 0.84 还不到 5 cm（0.88），0.86 也不到；0.90 才离台 7 cm -> 拍一张。
        shot.assert_called_once()
        self.assertTrue(policy._lift_snapshot_taken)
        self.assertEqual(1, len(policy.event_snapshots))
        self.assertEqual("lift", policy.event_snapshots[0]["event"])
        self.assertIn("lift", Path(policy.event_snapshots[0]["path"]).parent.name)

    def test_grasp_event_snapshot_is_saved_and_recorded(self):
        import tempfile

        policy = object.__new__(EVAL.CameraPolicy)
        policy.side = "right"
        policy.frames = 123
        policy.event_snapshots = []
        with tempfile.TemporaryDirectory() as directory:
            policy.event_snapshot_dir = Path(directory)
            env = SimpleNamespace(task_name="pickcube", robot_type="h1_2",
                                  client=7)
            with patch.object(EVAL, "snapshot", return_value=True) as shot:
                policy._capture_event_snapshot(
                    env, "grasp", [0.4, -0.1, 1.1])
            shot.assert_called_once()
            self.assertEqual("grasp", policy.event_snapshots[0]["event"])
            self.assertEqual(123, policy.event_snapshots[0]["frame"])
            self.assertTrue(policy.event_snapshots[0]["saved"])
            saved_path = Path(policy.event_snapshots[0]["path"])
            self.assertEqual("grasp", saved_path.parent.name)
            self.assertEqual(
                "pickcube_h1_2_right_grasp_01_f0123.png", saved_path.name)

    def test_paper_figure_layout_separates_every_task_stage(self):
        import tempfile

        entry = {"id": 6, "task": "ballmug", "side": "right",
                 "strategy": "ball_three_finger"}
        with tempfile.TemporaryDirectory() as directory:
            paths = FIGURES.prepare_task(entry, Path(directory))
            self.assertTrue(paths["root"].name.startswith("task_06_ballmug"))
            self.assertEqual("process", paths["process"].name)
            self.assertTrue(str(paths["process/start"]).endswith(
                "process\\start"))
            self.assertTrue(str(paths["process/grasp"]).endswith(
                "process\\grasp"))
            self.assertTrue(str(paths["process/lift"]).endswith(
                "process\\lift"))
            self.assertTrue(str(paths["process/release"]).endswith(
                "process\\release"))
            self.assertEqual("final", paths["final"].name)
            self.assertEqual("legacy", paths["legacy"].name)

    def test_paper_figure_sync_keeps_formal_and_legacy_images_apart(self):
        import tempfile

        formal = {"id": 6, "task": "ballmug", "side": "right",
                  "strategy": "ball_three_finger"}
        legacy = {"id": 7, "task": "ballbimanual", "side": "both",
                  "strategy": "ball_three_finger"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "snapshots"
            state = root / "_state"
            figures = root / "paper_figures"
            source.mkdir()
            state.mkdir()
            (source / "ballmug_h1_2_t0.png").write_bytes(b"formal")
            (source / "ballbimanual_h1_2_t0.png").write_bytes(b"legacy")
            (state / "task_06_ballmug.done").write_text(
                "status=success\n", encoding="utf-8")
            with patch.object(FIGURES, "load_manifest",
                              return_value=[formal, legacy]):
                FIGURES.sync_existing(source, state, figures)
            self.assertTrue(
                (figures / "task_06_ballmug" / "final"
                 / "ballmug_h1_2_t0.png").exists())
            self.assertTrue(
                (figures / "task_07_ballbimanual" / "legacy"
                 / "ballbimanual_h1_2_t0.png").exists())

    def test_sphere_collision_shell_stays_outside_the_visible_ball(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            old_ball = env.task.objects["ball"]
            before = EVAL.p.getCollisionShapeData(
                old_ball, -1, physicsClientId=env.client)[0]
            details = EVAL.add_sphere_collision_shell(
                env.client, old_ball, padding_m=0.012)
            self.assertIsNotNone(details)
            new_ball = int(details["body"])
            after = EVAL.p.getCollisionShapeData(
                new_ball, -1, physicsClientId=env.client)[0]
            visible = float(np.asarray(before[3]).reshape(-1)[0])
            collision = float(np.asarray(after[3]).reshape(-1)[0])
            self.assertAlmostEqual(visible, details["visible_radius_m"])
            self.assertAlmostEqual(collision, details["collision_radius_m"])
            self.assertGreater(collision, visible + 0.0119)
        finally:
            env.close()

    def test_precise_contact_physics_uses_tight_ccd_and_stable_solver(self):
        env = SimpleNamespace(client=7)
        with patch.object(
                EVAL.p, "setPhysicsEngineParameter") as set_params, \
                patch.object(
                    EVAL.p, "getPhysicsEngineParameters",
                    return_value={
                        "numSubSteps": 4,
                        "numSolverIterations": 120,
                    }):
            details = EVAL.enable_precise_contact_physics(env)
        kwargs = set_params.call_args.kwargs
        self.assertEqual(4, kwargs["numSubSteps"])
        self.assertEqual(120, kwargs["numSolverIterations"])
        self.assertEqual(1e-6, kwargs["allowedCcdPenetration"])
        self.assertEqual(0.01, kwargs["contactBreakingThreshold"])
        self.assertEqual(4, details["num_substeps"])
        self.assertEqual(120, details["num_solver_iterations"])

    def test_hand_base_tasks_share_the_position_first_solve_order(self):
        hand_frame = np.eye(3, dtype=np.float64)
        orientation = (0.0, 0.0, 0.0, 1.0)
        self.assertIsNone(EVAL.camera_first_pass_orientation(
            hand_frame, orientation))
        self.assertEqual(orientation, EVAL.camera_first_pass_orientation(
            None, orientation))
        self.assertEqual(orientation, EVAL.camera_first_pass_orientation(
            hand_frame, orientation, robot="g1"))
        self.assertIsNone(EVAL.camera_first_pass_orientation(
            hand_frame, orientation, robot="h1_2"))
        self.assertIsNone(EVAL.camera_first_pass_orientation(
            hand_frame, orientation, robot="gr1_t2"))

    def test_g1_palm_target_is_the_operator_frame_not_a_startup_anchor(self):
        """g1 must consume the bridge's absolute palm frame like the other two.

        The removed ``camera_g1_hand_frame_from_relative`` multiplied the robot's
        startup palm frame by the operator's wrist-relative rotation, which kept a
        fixed palm offset for the whole run (measured 2026-12-05: the visible palm
        stayed ~90 degrees rolled against the operator's palm while H1-2 / GR1-T2
        followed it exactly).
        """
        self.assertFalse(hasattr(EVAL, "camera_g1_hand_frame_from_relative"))
        source = EVAL_PATH.read_text(encoding="utf-8")
        self.assertIn("hand_frame = self.bridge.hand_frame_target()[self.side]",
                      source)
        self.assertNotIn("initial_visible_hand_frame_base", source)

    def test_open_guard_never_overwrites_the_thumb(self):
        positions = np.array([0.8, 1.0, 1.0, 1.0, 1.0, 0.9])
        reference = np.zeros(6)
        names = (
            "R_thumb_proximal_yaw_joint",
            "R_index_proximal_joint",
            "R_middle_proximal_joint",
            "R_ring_proximal_joint",
            "R_pinky_proximal_joint",
            "R_thumb_proximal_pitch_joint",
        )
        result = EVAL.apply_open_guard(positions, reference, names, 1.0)
        self.assertAlmostEqual(result[0], positions[0])
        self.assertAlmostEqual(result[5], positions[5])
        np.testing.assert_allclose(result[1:5], 0.0)

    def test_table_guard_only_lifts_targets_over_the_table_footprint(self):
        bounds = (np.array([0.2, -0.4, 0.0]), np.array([1.2, 0.4, 0.5]))
        guarded, active = EVAL.guard_table_target(
            [0.6, 0.0, 0.1], bounds, clearance_m=0.06)
        self.assertTrue(active)
        np.testing.assert_allclose(guarded, [0.6, 0.0, 0.56])
        # In front of the table, lowering the hand is legal.
        unchanged, active = EVAL.guard_table_target(
            [0.1, 0.0, 0.1], bounds, clearance_m=0.06)
        self.assertFalse(active)
        np.testing.assert_allclose(unchanged, [0.1, 0.0, 0.1])

    def test_first_tracking_target_starts_from_the_measured_wrist(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_commanded_target = None
        policy.target_speed_m_s = 0.6
        policy.last_frame_dt = 0.05
        commanded, limited = policy._slew_target(
            (0.40, 0.20, 1.10), start_position=(0.20, 0.00, 1.00))
        np.testing.assert_allclose(commanded, (0.20, 0.00, 1.00))
        self.assertFalse(limited)

    def test_tracking_recovery_uses_a_soft_cartesian_ramp(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.last_commanded_target = np.zeros(3)
        policy.target_speed_m_s = 0.6
        policy.last_frame_dt = 0.20
        policy.target_deadband_m = 0.002
        policy.target_slew_limited = 0
        commanded, limited = policy._slew_target(
            (0.20, 0.0, 0.0), recovering=True)
        np.testing.assert_allclose(
            commanded, (EVAL.ARM_TRACKING_RECOVERY_STEP_M, 0.0, 0.0))
        self.assertTrue(limited)

    def test_unreachable_ik_is_rejected_before_commands(self):
        self.assertTrue(EVAL.arm_solution_acceptable(
            EVAL.ARM_SOLUTION_REJECT_MM - 0.01))
        self.assertFalse(EVAL.arm_solution_acceptable(
            EVAL.ARM_SOLUTION_REJECT_MM + 0.01))

    def test_camera_frame_read_uses_the_policy_environment(self):
        from teleoperation.simulation.environment import SimulationEnv

        frames = 35
        shoulder = np.array([-0.17, -0.35, 0.0])
        elbow = shoulder + [0.0, 0.30, 0.0]
        wrist = elbow + [0.0, 0.30, 0.0]
        right_arm = np.stack(
            [np.stack((shoulder, elbow, wrist))] * frames)
        empty_hands = np.full((frames, 21, 3), np.nan)
        payload = {
            "timestamps": np.arange(frames) / 30.0,
            "left_hand": empty_hands,
            "right_hand": empty_hands,
            "world_left_hand": empty_hands,
            "world_right_hand": empty_hands,
            "left_arm": np.full((frames, 3, 3), np.nan),
            "right_arm": right_arm,
        }
        env = SimulationEnv(
            robot_type="gr1_t2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        policy = None
        try:
            env.reset(randomize=False)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "frames.npz"
                np.savez_compressed(path, **payload)
                policy = EVAL.CameraPolicy(
                    env, side="right", input_npz=str(path),
                    hand_enabled=False, preview=False, grasp_assist=True)
                for _ in range(frames):
                    policy._read_frame()
            self.assertEqual(frames, policy.frames)
            self.assertTrue(policy.last_info["valid"])
        finally:
            if policy is not None:
                policy.close()
            env.close()

    def test_gr1_ball_task_keeps_every_hand_link_colliding(self):
        for name in (
                "r_hand_base_link",
                "R_thumb_proximal_yaw_joint",
                "R_index_proximal_joint",
                "R_index_intermediate_joint",
                "R_thumb_distal_joint"):
            self.assertTrue(EVAL.ball_hand_collision_link("gr1_t2", name))
        self.assertFalse(EVAL.ball_hand_collision_link(
            "h1_2", "R_index_proximal_joint"))
        self.assertTrue(EVAL.ball_hand_collision_link(
            "h1_2", "R_index_intermediate_joint"))

    def test_startup_gate_requires_confirmed_motion_from_calibrated_target(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.startup_target_position = None
        policy.tracking_started = False
        policy.startup_hold_frames = 2
        policy.startup_motion_m = 0.05
        policy.startup_orientation_deg = 15.0
        policy.startup_confirm_frames = 3
        policy.startup_hand_frame = None
        policy.startup_motion_frames = 0
        policy.startup_target_motion_max_m = 0.0
        policy.startup_orientation_error_deg = 0.0
        policy.startup_orientation_max_deg = 0.0
        policy.tracking_frames = 1

        opened, _distance = policy._update_startup_gate((0.2, 0.0, 1.0))
        self.assertFalse(opened)
        np.testing.assert_allclose(
            policy.startup_target_position, (0.2, 0.0, 1.0))

        policy.tracking_frames = 3
        for _ in range(2):
            opened, distance = policy._update_startup_gate((0.26, 0.0, 1.0))
            self.assertFalse(opened)
            self.assertAlmostEqual(distance, 0.06)
        opened, _distance = policy._update_startup_gate((0.26, 0.0, 1.0))
        self.assertTrue(opened)

    def test_a_wrist_rotation_opens_the_startup_gate_without_translation(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.startup_target_position = None
        policy.startup_hand_frame = None
        policy.tracking_started = False
        policy.startup_hold_frames = 2
        policy.startup_motion_m = 0.05
        policy.startup_orientation_deg = 15.0
        policy.startup_confirm_frames = 3
        policy.startup_motion_frames = 0
        policy.startup_target_motion_max_m = 0.0
        policy.startup_orientation_error_deg = 0.0
        policy.startup_orientation_max_deg = 0.0
        policy.tracking_frames = 1
        target_position = (0.2, 0.0, 1.0)
        desired = np.array(((0.0, 1.0, 0.0),
                            (0.0, 0.0, 1.0),
                            (1.0, 0.0, 0.0)))
        actual = np.eye(3)

        opened, _distance = policy._update_startup_gate(
            target_position, desired, actual)
        self.assertFalse(opened)
        self.assertAlmostEqual(policy.startup_orientation_error_deg, 90.0)

        policy.tracking_frames = 3
        for _ in range(2):
            opened, distance = policy._update_startup_gate(
                target_position, desired, actual)
            self.assertFalse(opened)
            self.assertAlmostEqual(distance, 0.0)
        opened, _distance = policy._update_startup_gate(
            target_position, desired, actual)
        self.assertTrue(opened)

    def test_startup_hold_uses_strong_arm_and_normal_hand_force(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.tracking_started = False
        policy.action = np.array([0.1, 0.2], dtype=np.float64)
        policy.arm_names = {"arm"}
        policy.arm_force = 200.0
        policy.hand_force = 120.0
        env = SimpleNamespace(robot_id=7, client=3,
                              action_joint_names=["arm", "finger"],
                              action_joint_indices=[4, 5])

        with patch.object(EVAL.p, "setJointMotorControl2") as motor:
            policy.apply_action(env)
        self.assertEqual([call.kwargs["force"] for call in motor.call_args_list],
                         [2000.0, 120.0])

        policy.tracking_started = True
        policy._update_grasp_assist = lambda _env: None
        with patch.object(EVAL.p, "setJointMotorControl2") as motor:
            policy.apply_action(env)
        self.assertEqual([call.kwargs["force"] for call in motor.call_args_list],
                         [200.0, 120.0])

    def test_grasp_assist_requires_contact_confirmation_and_distance(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.grasp_assist_enabled = True
        policy.manual_grasp = False
        policy.side = "right"
        policy.grasp_min_contacts = 2
        policy.grasp_link = 2
        policy.grasp_assist_excluded = set()
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_attach_count = 0
        policy.grasp_release_count = 0
        policy.grasp_attach_confirm_steps = 12
        policy.grasp_release_confirm_steps = 12
        policy.grasp_max_attach_gap_m = 0.12
        policy.grasp_candidate_steps = 0
        policy.grasp_candidate_key = None
        policy.grasp_candidate_anchor_link = None
        policy.grasp_candidate_anchor_world = None
        policy.grasp_candidate_anchor_local = None
        policy.grasp_open_steps = 0
        policy.grasp_rejected_distance = 0
        policy.last_pinch = {"strength": 0.5}
        policy.last_hand = {"valid": True}
        env = SimpleNamespace(
            client=3, robot_id=7, task_name="pottomato",
            task=SimpleNamespace(objects={"mug": 11}))
        hand_state = (None, None, None, None,
                      (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), None)
        contacts = [[0] * 14, [0] * 14]
        contacts[0][3] = 1
        contacts[0][5] = [0.0, 0.0, 0.0]
        contacts[0][9] = 1.0
        contacts[1][3] = 2
        contacts[1][5] = [0.0, 0.0, 0.0]
        contacts[1][9] = 1.0

        def joint_info(_body, link, **_kwargs):
            info = [0] * 17
            info[12] = b"R_thumb_distal" if link == 1 else b"R_index_intermediate"
            return info

        with patch.object(EVAL.p, "getDynamicsInfo",
                          return_value=(0.2,)), \
                patch.object(EVAL.p, "getContactPoints",
                             return_value=contacts), \
                patch.object(EVAL.p, "getJointInfo",
                             side_effect=joint_info), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.20, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState", return_value=hand_state):
            policy._update_grasp_assist(env)
        self.assertIsNone(policy.grasp_constraint)
        self.assertEqual(1, policy.grasp_rejected_distance)

        with patch.object(EVAL.p, "getDynamicsInfo",
                          return_value=(0.2,)), \
                patch.object(EVAL.p, "getContactPoints",
                             return_value=contacts), \
                patch.object(EVAL.p, "getJointInfo",
                             side_effect=joint_info), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.05, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState", return_value=hand_state), \
                patch.object(EVAL.p, "createConstraint", return_value=99), \
                patch.object(EVAL.p, "removeConstraint") as remove:
            for _ in range(11):
                policy._update_grasp_assist(env)
            self.assertIsNone(policy.grasp_constraint)
            policy._update_grasp_assist(env)
            self.assertEqual(99, policy.grasp_constraint)
            self.assertEqual("mug", policy.grasped_object)

            policy.last_pinch = {"finger": None, "strength": 0.0}
            policy.last_hand = {
                "valid": True, "grasp_release_requested": False}
            for _ in range(30):
                policy._update_grasp_assist(env)
            self.assertEqual(99, policy.grasp_constraint)
            policy.last_hand = {"valid": False}
            for _ in range(30):
                policy._update_grasp_assist(env)
            self.assertEqual(99, policy.grasp_constraint,
                             "a temporary hand-tracking loss must not release")
            policy.last_hand = {
                "valid": True, "grasp_release_requested": True}
            for _ in range(12):
                policy._update_grasp_assist(env)
            self.assertIsNone(policy.grasp_constraint)
            self.assertEqual(1, policy.grasp_release_count)
            remove.assert_called_once()

    def test_ball_assist_welds_to_contacting_finger_not_hand_base(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.grasp_assist_enabled = True
        policy.manual_grasp = False
        policy.grasp_min_contacts = 2
        policy.grasp_pinch_threshold = 0.35
        policy.grasp_link = 2
        policy.grasp_assist_excluded = set()
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_attach_count = 0
        policy.grasp_release_count = 0
        policy.grasp_attach_confirm_steps = 24
        policy.grasp_release_confirm_steps = 12
        policy.grasp_max_attach_gap_m = 0.12
        policy.grasp_candidate_steps = 0
        policy.grasp_candidate_key = None
        policy.grasp_candidate_anchor_link = None
        policy.grasp_candidate_anchor_world = None
        policy.grasp_candidate_anchor_local = None
        policy.grasp_open_steps = 0
        policy.grasp_rejected_distance = 0
        policy.grasp_constraint_parent_link = None
        policy.grasp_constraint_parent_name = None
        policy.grasp_constraint_collision_links = []
        policy.grasp_constraint_anchor_world = None
        # A fingertip pinch can be 5+ cm from the nominal palm centre.  The
        # actual three-finger contact, not palm centring, authorizes the weld.
        policy._ball_alignment_error_m = 0.055
        policy._ball_capture_until_frame = 500
        policy._ball_capture_exit_reason = "capture active"
        policy._ball_capture_hand_frame = np.eye(3)
        policy._ball_capture_target_position = np.ones(3)
        policy.ball_enclosure_targets = {
            "R_thumb_proximal_yaw_joint": 1.25,
            "R_thumb_proximal_pitch_joint": 0.40,
            "R_thumb_intermediate_joint": 0.64,
            "R_index_proximal_joint": 1.10,
            "R_index_intermediate_joint": 1.10,
            "R_middle_proximal_joint": 0.96,
            "R_middle_intermediate_joint": 0.96,
        }
        policy._ball_finger_servo = {
            "thumb": {"targets": {
                "R_thumb_proximal_yaw_joint": 0.50,
                "R_thumb_proximal_pitch_joint": 0.15,
                "R_thumb_intermediate_joint": 0.25,
            }},
            "index": {"targets": {
                "R_index_proximal_joint": 0.20,
                "R_index_intermediate_joint": 0.20,
            }},
            "middle": {"targets": {
                "R_middle_proximal_joint": 0.55,
                "R_middle_intermediate_joint": 0.55,
            }},
        }
        policy.hand_names = ["R_index_intermediate_joint"]
        # Image-space pinch strength can collapse when the fingers occlude the
        # ball. Actual three-point contacts are the ball-task authority.
        policy.last_pinch = {"finger": "middle", "strength": 0.059}
        policy.last_hand = {"valid": True}
        env = SimpleNamespace(
            client=3, robot_id=7, task_name="balltrashcan",
            task=SimpleNamespace(objects={"ball": 11}),
            robot_loader=SimpleNamespace(all_joints={
                "R_index_intermediate_joint": 11}))
        contacts = [[0] * 14, [0] * 14, [0] * 14]
        contacts[0][3], contacts[0][9] = 10, 10.0
        contacts[1][3], contacts[1][9] = 11, 2.0
        contacts[1][5] = [0.06, 0.002, 0.001]
        contacts[2][3], contacts[2][9] = 12, 1.0

        def joint_info(_body, link, **_kwargs):
            info = [0] * 17
            info[12] = {
                10: b"R_thumb_distal",
                11: b"R_index_intermediate",
                12: b"R_middle_intermediate"}[link]
            return info

        def link_state(_body, link, **_kwargs):
            position = (0.30 if link == 2 else 0.06, 0.0, 0.0)
            return [position, [0, 0, 0, 1], position, position,
                    position, [0, 0, 0, 1], position]

        def invert_transform(position, _orientation, **_kwargs):
            return tuple(-np.asarray(position, dtype=np.float64)), [
                0, 0, 0, 1]

        def multiply_transform(position, _orientation, local_position,
                               _local_orientation, **_kwargs):
            return (
                np.asarray(position, dtype=np.float64)
                + np.asarray(local_position, dtype=np.float64)).tolist(), [
                    0, 0, 0, 1]

        with patch.object(EVAL.p, "getDynamicsInfo",
                          return_value=(0.03,)), \
                patch.object(EVAL.p, "getContactPoints",
                             return_value=contacts), \
                patch.object(EVAL.p, "getJointInfo",
                             side_effect=joint_info), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.05, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState",
                             side_effect=link_state), \
                patch.object(EVAL.p, "invertTransform",
                             side_effect=invert_transform), \
                patch.object(EVAL.p, "multiplyTransforms",
                             side_effect=multiply_transform), \
                patch.object(EVAL.p, "setCollisionFilterPair") as filter_pair, \
                patch.object(EVAL.p, "createConstraint",
                             return_value=99) as create:
            # A temporarily invalid hand frame caused by ball occlusion must
            # not discard otherwise valid three-finger physical contact.
            policy.last_hand = {"valid": False}
            for _ in range(5):
                policy._update_grasp_assist(env)
            contacts[1][5] = [0.070, 0.002, 0.001]
            policy._update_grasp_assist(env)
            self.assertEqual(1, policy.grasp_candidate_steps,
                             "a moving contact point must restart the weld gate")
            contacts[1][5] = [0.060, 0.002, 0.001]
            for _ in range(EVAL.BALL_GRASP_WELD_CONFIRM_STEPS - 1):
                policy._update_grasp_assist(env)
            policy._update_grasp_assist(env)

        self.assertEqual(99, policy.grasp_constraint)
        self.assertEqual(11, create.call_args.args[1])
        self.assertEqual(11, policy.grasp_constraint_parent_link)
        self.assertEqual("R_index_intermediate",
                         policy.grasp_constraint_parent_name)
        self.assertNotEqual(
            policy.grasp_link, policy.grasp_constraint_parent_link,
            "ball constraint must anchor to the contacting finger")
        np.testing.assert_allclose(
            create.call_args.kwargs["parentFramePosition"],
            [0.0, 0.002, 0.001])
        np.testing.assert_allclose(
            policy.grasp_constraint_anchor_world,
            [0.06, 0.002, 0.001])
        self.assertEqual(
            1.25,
            policy._ball_finger_servo["thumb"]["targets"][
                "R_thumb_proximal_yaw_joint"])
        self.assertEqual(
            0.40,
            policy._ball_finger_servo["thumb"]["targets"][
                "R_thumb_proximal_pitch_joint"])
        self.assertEqual(
            1.10,
            policy._ball_finger_servo["index"]["targets"][
                "R_index_intermediate_joint"])
        self.assertEqual(
            0.96,
            policy._ball_finger_servo["middle"]["targets"][
                "R_middle_intermediate_joint"])
        self.assertEqual(-1, policy._ball_capture_until_frame)
        self.assertEqual(
            "finger contact proxy attached",
            policy._ball_capture_exit_reason)
        self.assertIsNone(policy._ball_capture_hand_frame)
        self.assertIsNone(policy._ball_capture_target_position)
        filter_pair.assert_any_call(
            7, 11, 11, -1, 0, physicsClientId=3)

    def test_manual_grasp_attaches_without_contact_but_stays_near_the_palm(self):
        policy = object.__new__(EVAL.CameraPolicy)
        policy.grasp_assist_enabled = True
        policy.manual_grasp = True
        policy.grasp_min_contacts = 0
        policy.grasp_pinch_threshold = 0.15
        policy.grasp_link = 2
        policy.grasp_assist_excluded = set()
        policy.grasp_constraint = None
        policy.grasped_object = None
        policy.grasp_attach_count = 0
        policy.grasp_release_count = 0
        policy.grasp_attach_confirm_steps = 2
        policy.grasp_release_confirm_steps = 12
        policy.grasp_max_attach_gap_m = 0.12
        policy.grasp_candidate_steps = 0
        policy.grasp_candidate_key = None
        policy.grasp_open_steps = 0
        policy.grasp_rejected_distance = 0
        policy.last_pinch = {"strength": 0.2}
        policy.last_hand = {"valid": True}
        env = SimpleNamespace(
            client=3, robot_id=7,
            task=SimpleNamespace(objects={"ball": 11}))
        hand_state = (None, None, None, None,
                      (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), None)

        with patch.object(EVAL.p, "getDynamicsInfo",
                          return_value=(0.03,)), \
                patch.object(EVAL.p, "getContactPoints", return_value=[]), \
                patch.object(EVAL.p, "getBasePositionAndOrientation",
                             return_value=((0.05, 0.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0))), \
                patch.object(EVAL.p, "getLinkState", return_value=hand_state), \
                patch.object(EVAL.p, "createConstraint", return_value=99):
            for _ in range(2):
                policy._update_grasp_assist(env)

        self.assertEqual(99, policy.grasp_constraint)
        self.assertEqual("ball", policy.grasped_object)
        self.assertTrue(policy.manual_grasp)

    def test_a_mediapipe_pinch_drives_native_thumb_and_finger_closure(self):
        from teleoperation.robots.native_hand import map_dofs, pinch_signal

        points = np.zeros((21, 3), dtype=np.float64)
        points[0] = [0.0, 0.0, 0.0]
        points[5] = [0.0, 0.08, 0.0]
        points[17] = [0.0, -0.08, 0.0]
        points[4] = [0.01, 0.04, 0.0]
        points[8] = [0.01, 0.04, 0.0]
        points[9] = [0.0, 0.06, 0.0]
        points[12] = [0.0, -0.10, 0.0]
        points[13] = [0.0, -0.02, 0.0]
        points[16] = [0.0, -0.18, 0.0]
        points[20] = [0.0, -0.24, 0.0]
        finger, strength, ratio = pinch_signal(points)
        self.assertEqual(finger, "index")
        self.assertEqual(ratio, 0.0)
        self.assertEqual(strength, 1.0)
        mapping = [
            (2, "R_index_proximal_joint", 1.0, 0.0, 1.5),
            (16, "R_thumb_intermediate_joint", 1.0, 0.0, 1.2),
            (5, "R_middle_proximal_joint", 1.0, 0.0, 1.5),
        ]
        joints, _clipped = map_dofs(
            np.zeros(17), mapping, pinch=(finger, strength, ratio),
            robot_type="h1_2", side="right")
        self.assertEqual(joints["R_index_proximal_joint"], 1.5)
        self.assertEqual(joints["R_thumb_intermediate_joint"], 0.0)
        self.assertEqual(joints["R_middle_proximal_joint"], 0.0)

    def test_a_fist_triggers_all_native_fingers_even_without_thumb_tip_contact(self):
        from teleoperation.robots.native_hand import map_dofs, pinch_signal

        points = np.zeros((21, 3), dtype=np.float64)
        points[5] = [0.0, 0.08, 0.0]
        points[17] = [0.0, -0.08, 0.0]
        points[4] = [0.02, 0.02, 0.0]
        for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
            points[mcp] = [0.0, 0.04 if mcp < 13 else -0.04, 0.0]
            points[tip] = [0.01, 0.02 if tip < 13 else -0.02, 0.0]
        finger, strength, ratio = pinch_signal(points)
        self.assertEqual(finger, "fist")
        self.assertGreater(strength, 0.5)
        self.assertGreater(ratio, 0.0)

        mapping = [
            (2, "R_index_proximal_joint", 1.0, 0.0, 1.5),
            (5, "R_middle_proximal_joint", 1.0, 0.0, 1.5),
            (8, "R_ring_proximal_joint", 1.0, 0.0, 1.5),
            (11, "R_pinky_proximal_joint", 1.0, 0.0, 1.5),
            (16, "R_thumb_intermediate_joint", 1.0, 0.0, 1.2),
        ]
        joints, _ = map_dofs(
            np.zeros(17), mapping, pinch=(finger, strength, ratio),
            robot_type="h1_2", side="right")
        for name in ("R_index_proximal_joint", "R_middle_proximal_joint",
                     "R_ring_proximal_joint", "R_pinky_proximal_joint"):
            self.assertGreater(joints[name], 0.5)

    def test_grasp_uses_a_shallow_finger_hook_instead_of_crushing_the_object(self):
        from teleoperation.robots.native_hand import map_dofs

        mapping = [
            (2, "R_index_proximal_joint", 1.0, 0.0, 1.7),
            (3, "R_index_intermediate_joint", 1.0, 0.0, 1.7),
            (5, "R_middle_proximal_joint", 1.0, 0.0, 1.7),
            (6, "R_middle_intermediate_joint", 1.0, 0.0, 1.7),
            (16, "R_thumb_intermediate_joint", 1.0, 0.0, 0.8),
        ]
        joints, _ = map_dofs(
            np.zeros(17), mapping, pinch=("grasp", 1.0, 0.5),
            robot_type="h1_2", side="right")
        self.assertAlmostEqual(joints["R_index_proximal_joint"], 1.7)
        self.assertEqual(joints["R_index_intermediate_joint"], 0.0)
        self.assertAlmostEqual(joints["R_middle_proximal_joint"], 1.7)
        self.assertEqual(joints["R_middle_intermediate_joint"], 0.0)

    def test_g1_thumb_maps_the_operator_range_onto_its_own_closure(self):
        """G1 的拇指三轴行程比 L21 小得多：1:1 映射会「一碰就顶死」。

        2026-12-06 现场（抓取时「拇指收得太快、摊开了还在收」）那一场遥测：
        ``selected_pinch`` 0.35-0.65（操作者拇指刚弯一半）时 ``thumb_1`` 已经是
        fist 的 **3.26 倍**（顶在 -1.047 的机械限位上），而 ``thumb_0`` 的方向
        （对称限位 → ``sign_of`` 取 +1）与 fist（-0.529）相反。现在按
        ``NATIVE_CLOSURE_SCALE`` 把「操作者满行程」折算到「原装手 fist」。
        """
        from teleoperation.robots.native_hand import build_mapping, map_dofs

        ranges = {
            "right_hand_thumb_0_joint": (-1.047, 1.047),
            "right_hand_thumb_1_joint": (-1.047, 0.724),
            "right_hand_thumb_2_joint": (-1.745, 0.0),
            "right_hand_index_0_joint": (0.0, 1.571),
            "right_hand_index_1_joint": (0.0, 1.745),
            "right_hand_middle_0_joint": (0.0, 1.571),
            "right_hand_middle_1_joint": (0.0, 1.745),
        }
        mapping = build_mapping("g1", "right", ranges)
        by_dim = {entry[0]: entry for entry in mapping}
        fist = {14: -0.529, 15: -0.249, 16: -1.018}
        l21_span = {14: 1.60, 15: 1.00, 16: 1.57}
        for dim, closed in fist.items():
            entry = by_dim[dim]
            with self.subTest(dim=dim):
                self.assertEqual(-1.0, entry[2], "方向必须跟 fist 一致")
                for fraction in (0.25, 0.5, 1.0):
                    row = np.zeros(17)
                    row[dim - 1] = fraction * l21_span[dim]
                    joints, _ = map_dofs(row, mapping)
                    self.assertAlmostEqual(
                        joints[entry[1]], fraction * closed, delta=2e-3)
        # 手指仍是 1:1（现场只报拇指，不改手指手感）
        for dim in (2, 3, 5, 6):
            self.assertEqual(1.0, by_dim[dim][2])
            self.assertEqual(1.0, by_dim[dim][5])
        # h1_2 / gr1_t2 不做折算
        h1 = build_mapping("h1_2", "right", {
            "R_thumb_proximal_yaw_joint": (-0.1, 1.3),
            "R_index_proximal_joint": (0.0, 1.7),
        })
        for entry in h1:
            self.assertEqual(1.0, entry[5], entry)

    def test_g1_thumb_stays_open_while_the_operator_hand_is_open(self):
        """操作者手还张开时，g1 的拇指不许先收（2026-12-06 现场第 3 轮反馈）。

        遥测（``telemetry_06_ballmug_right.jsonl``）：操作者请求张开时 ``thumb_1`` 中位数
        已经 -0.344（fist -0.249），最小 -1.047 —— 「我的大拇指没收，机器人的拇指已经收了」。
        用 pinch 强度把关：强度 0 → 停在张开姿势；达到阈值 → 完整采用 dex 的解。
        """
        from teleoperation.robots.hand_spec import load_hand_spec
        from teleoperation.robots.native_hand import gate_thumb_by_pinch

        spec = load_hand_spec("g1", "right")
        names = list(spec.independent_joint_names)
        thumb_1 = names.index("right_hand_thumb_1_joint")
        index_0 = names.index("right_hand_index_0_joint")
        reference = np.asarray(spec.q_reference, dtype=np.float64)
        posed = reference.copy()
        posed[thumb_1] = reference[thumb_1] - 0.9      # dex 说拇指收了
        posed[index_0] = reference[index_0] + 0.8
        # 手张开：拇指回到张开姿势，手指不动
        opened = gate_thumb_by_pinch("g1", "right", spec, posed, 0.0)
        self.assertAlmostEqual(reference[thumb_1], opened[thumb_1], places=6)
        self.assertAlmostEqual(posed[index_0], opened[index_0], places=6)
        # 捏住（达到阈值）：完全采用 dex 的解
        closed = gate_thumb_by_pinch("g1", "right", spec, posed, 0.35)
        np.testing.assert_allclose(closed, posed, atol=1e-9)
        # 半途：一半行程
        half = gate_thumb_by_pinch("g1", "right", spec, posed, 0.175)
        self.assertAlmostEqual(
            half[thumb_1],
            reference[thumb_1] + 0.5 * (posed[thumb_1] - reference[thumb_1]),
            places=6)
        # 别的机器人不动
        other = load_hand_spec("h1_2", "right")
        other_values = np.asarray(other.q_reference, dtype=np.float64).copy()
        other_values[0] += 0.5
        np.testing.assert_allclose(
            gate_thumb_by_pinch("h1_2", "right", other, other_values, 0.0),
            other_values, atol=1e-12)

    def test_g1_dex_thumb_travel_is_rate_limited_but_reaches_the_fist(self):
        """dex 求解器在 g1 拇指上会越过接触姿势继续收：限每帧速率，但**不压行程**。

        2026-12-06 现场两轮反馈：第一轮「拇指收得太快」（实测 fist 的 4 倍、单帧 48°），
        按比例压到 25% 之后第二轮变成「完全握拳也合不拢，拇指和另外两指之间留着缝，
        抓不起来」。所以改成限速率：慢一点跟，操作者保持握拳时会收敛到满行程。
        """
        from teleoperation.robots.hand_spec import load_hand_spec
        from teleoperation.robots.native_hand import (
            DEX_TRAVEL_SLEW, limit_native_slew, scale_native_travel)

        spec = load_hand_spec("g1", "right")
        names = list(spec.independent_joint_names)
        thumb_1 = names.index("right_hand_thumb_1_joint")
        index_0 = names.index("right_hand_index_0_joint")
        start = np.asarray(spec.q_reference, dtype=np.float64).copy()
        target = start.copy()
        target[thumb_1] = -1.047          # 操作者满行程（fist）
        target[index_0] = 1.2
        # 行程不再被压：这一层对 g1 是恒等。
        np.testing.assert_allclose(
            scale_native_travel("g1", "right", spec, target), target, atol=1e-12)
        # 首帧（无上一帧）不限速。
        np.testing.assert_allclose(
            limit_native_slew("g1", "right", spec, target), target, atol=1e-12)
        # 有上一帧时单帧变化不超过表里的速率，但会一路收敛到满行程。
        rate = DEX_TRAVEL_SLEW["g1"]["right_hand_thumb_1_joint"]
        prev = start.copy()
        first = limit_native_slew("g1", "right", spec, target, prev)
        self.assertAlmostEqual(first[thumb_1] - prev[thumb_1], -rate, places=6)
        self.assertAlmostEqual(first[index_0], 1.2, places=6)   # 手指不限速
        frames = 1
        while abs(prev[thumb_1] - target[thumb_1]) > 1e-6 and frames < 60:
            prev = limit_native_slew("g1", "right", spec, target, prev)
            frames += 1
        self.assertLessEqual(frames, 20, "速率限制不该让拇指永远追不上")
        self.assertAlmostEqual(prev[thumb_1], -1.047, places=6)
        # 别的机器人整条不动。
        other = load_hand_spec("h1_2", "right")
        other_values = np.asarray(other.q_reference, dtype=np.float64).copy()
        other_values[0] = 1.0
        np.testing.assert_allclose(
            limit_native_slew("h1_2", "right", other, other_values,
                              np.asarray(other.q_reference, dtype=np.float64)),
            other_values, atol=1e-12)

    def test_native_pinch_uses_each_robot_hand_axis_not_farthest_limit(self):
        from teleoperation.robots.native_hand import map_dofs

        gr1 = [
            (2, "R_index_proximal_joint", -1.0, -1.57, 0.0),
            (3, "R_index_intermediate_joint", -1.0, -1.74, 0.0),
            (14, "R_thumb_proximal_yaw_joint", -1.0, -1.74, 0.0),
            (15, "R_thumb_proximal_pitch_joint", 1.0, 0.0, 1.22),
            (17, "R_thumb_distal_joint", 1.0, 0.0, 1.04),
        ]
        joints, _ = map_dofs(
            np.zeros(17), gr1, pinch=("index", 1.0, 0.0),
            robot_type="gr1_t2", side="right")
        self.assertEqual(joints["R_index_proximal_joint"], -0.785)
        self.assertEqual(joints["R_index_intermediate_joint"], -1.74)
        self.assertEqual(joints["R_thumb_proximal_yaw_joint"], -0.87)
        self.assertEqual(joints["R_thumb_distal_joint"], 1.04)

        g1 = [
            (2, "right_hand_index_0_joint", 1.0, 0.0, 1.5708),
            (3, "right_hand_index_1_joint", 1.0, 0.0, 1.7453),
            (14, "right_hand_thumb_0_joint", 1.0, -1.0472, 1.0472),
            (15, "right_hand_thumb_1_joint", 1.0, -1.0472, 0.7243),
            (16, "right_hand_thumb_2_joint", 1.0, -1.7453, 0.0),
        ]
        joints, _ = map_dofs(
            np.zeros(17), g1, pinch=("index", 1.0, 0.0),
            robot_type="g1", side="right")
        self.assertEqual(joints["right_hand_index_0_joint"], 1.5708)
        self.assertEqual(joints["right_hand_index_1_joint"], 0.0)
        self.assertEqual(joints["right_hand_thumb_0_joint"], 0.0)
        self.assertEqual(joints["right_hand_thumb_1_joint"], -1.0472)


def registered_tasks():
    from teleoperation.simulation.tasks import list_tasks, register_builtin_tasks
    register_builtin_tasks()
    return list_tasks()


class AuditTableTests(unittest.TestCase):
    """ORACLE 表 = 30 个任务，且每条 op 的形状都对。"""

    def test_oracle_covers_every_registered_task(self):
        names = set(registered_tasks())
        self.assertEqual(30, len(names), "the benchmark is supposed to have 30 tasks")
        self.assertEqual(names, set(AUDIT.ORACLE),
                         "ORACLE is out of sync with the registered tasks")

    def test_oracle_ops_are_well_formed(self):
        for task, ops in AUDIT.ORACLE.items():
            self.assertTrue(ops, f"{task}: empty oracle")
            for op in ops:
                self.assertIn(op[0], OP_ARITY, f"{task}: unknown op {op!r}")
                self.assertEqual(OP_ARITY[op[0]], len(op),
                                 f"{task}: {op!r} has the wrong arity")
                self.assertIsInstance(op[1], str, f"{task}: object name not a str")

    def test_robots_are_the_loadable_ones(self):
        from teleoperation.simulation.arm_profiles import loadable_robots
        self.assertEqual(set(AUDIT.ROBOTS) - set(loadable_robots()), set(),
                         "audit asks for a robot the realtime stack cannot load")


class BestShiftTests(unittest.TestCase):
    """``best_scene_shift`` 是纯 numpy：平移搜索不能让最远距离变差。"""

    def test_shift_never_makes_the_farthest_worse(self):
        shoulder = np.array([0.0, 0.2, 1.4])
        cloud = [[0.5, 0.0, 0.45], [0.3, 0.3, 0.43], [0.6, 0.4, 0.5]]
        before = max(float(np.linalg.norm(np.asarray(point) - shoulder))
                     for point in cloud)
        best = AUDIT.best_scene_shift(shoulder, cloud, 0.58)
        self.assertLessEqual(best["farthest_m"], round(before, 4) + 1e-6)
        self.assertIn("inside", best)
        self.assertGreaterEqual(best["inside"], 0)

    def test_empty_cloud_and_missing_shoulder_are_handled(self):
        self.assertIsNone(AUDIT.best_scene_shift([0.0, 0.0, 0.0], [], 0.5)["farthest_m"])
        self.assertIsNone(AUDIT.best_scene_shift(None, [[0.5, 0.0, 0.4]], 0.5)["farthest_m"])


class TaskChecksTests(unittest.TestCase):
    """真连一个 DIRECT client 跑两个任务（--steps 120，秒级）。"""

    @classmethod
    def setUpClass(cls):
        import pybullet as p
        from teleoperation.simulation.tasks import register_builtin_tasks
        register_builtin_tasks()
        cls.client = p.connect(p.DIRECT)

    @classmethod
    def tearDownClass(cls):
        import pybullet as p
        if cls.client >= 0:
            p.disconnect(cls.client)

    def test_uprearcup_accepts_a_bounded_cylinder_tilt(self):
        import pybullet as p
        from teleoperation.simulation.tasks import get_task

        task = get_task("uprearcup")(self.client)
        try:
            task.reset()
            cup = task.objects["cup"]
            table_high = p.getAABB(
                task.objects["table"], physicsClientId=self.client)[1]
            position = [0.3, 0.0, float(table_high[2]) + 0.06]
            p.resetBasePositionAndOrientation(
                cup, position,
                p.getQuaternionFromEuler([0.0, np.radians(28.0), 0.0]),
                physicsClientId=self.client)
            self.assertTrue(task.check_success())
            p.resetBasePositionAndOrientation(
                cup, position,
                p.getQuaternionFromEuler([0.0, np.radians(31.0), 0.0]),
                physicsClientId=self.client)
            self.assertFalse(task.check_success())
        finally:
            task._clear_objects()

    def test_pushcube_passes_all_four_checks(self):
        row = AUDIT.check_task(self.client, "pushcube", 120)
        self.assertEqual([], row["flags"], f"pushcube is supposed to be evaluable: {row}")
        self.assertEqual("OK", row["verdict"])
        self.assertFalse(row["succ_at_reset"])
        self.assertTrue(row["succ_oracle"])

    def test_liftmug_no_longer_succeeds_with_the_lid_seated(self):
        row = AUDIT.check_task(self.client, "liftmug", 120)
        self.assertFalse(row["succ_at_reset"])
        self.assertTrue(row["succ_oracle"], row)
        self.assertEqual([], row["flags"], row)

    def test_corrected_tool_task_criteria_are_evaluable(self):
        for name in ("opendrawer", "openmicrowave", "breadtoaster",
                     "rotatehearth", "pottomatoout"):
            with self.subTest(task=name):
                row = AUDIT.check_task(self.client, name, 120)
                self.assertFalse(row["succ_at_reset"], row)
                self.assertTrue(row["succ_oracle"], row)
                self.assertEqual([], row["flags"], row)

    def test_pottomatoout_starts_with_tomato_inside_a_hollow_pot(self):
        from teleoperation.simulation.tasks import get_task

        task = get_task("pottomatoout")(self.client)
        try:
            task.reset()
            tomato = task.get_object_position("tomato")
            pot = task.get_object_position("pot")
            self.assertLess(float(np.linalg.norm(tomato[:2] - pot[:2])), 0.06)
            self.assertFalse(task.check_success())
            self.assertGreater(tomato[2], pot[2] - 0.04)
        finally:
            task._clear_objects()

    def test_ballmug_uses_an_open_cup_and_requires_the_ball_inside(self):
        import pybullet as p
        from teleoperation.simulation.tasks import get_task

        task = get_task("ballmug")(self.client)
        try:
            task.reset()
            ball = task.get_object_position("ball")
            mug = task.get_object_position("mug")
            self.assertFalse(task.check_success())
            self.assertGreater(len(p.getCollisionShapeData(
                task.objects["mug"], -1,
                physicsClientId=self.client)), 1)

            p.resetBasePositionAndOrientation(
                task.objects["ball"], [mug[0], mug[1], mug[2] - 0.015],
                [0, 0, 0, 1], physicsClientId=self.client)
            self.assertTrue(task.check_success())

            p.resetBasePositionAndOrientation(
                task.objects["ball"], [mug[0], mug[1], mug[2] + 0.06],
                [0, 0, 0, 1], physicsClientId=self.client)
            self.assertFalse(task.check_success())
        finally:
            task._clear_objects()

    def test_ballmug_is_evaluable_with_the_open_cup(self):
        row = AUDIT.check_task(self.client, "ballmug", 120)
        self.assertFalse(row["succ_at_reset"], row)
        self.assertTrue(row["succ_oracle"], row)
        self.assertEqual([], row["flags"], row)

    def test_potbimanual_is_a_raised_open_pot_with_rim_handles(self):
        from teleoperation.simulation.tasks import get_task

        task = get_task("potbimanual")(self.client)
        try:
            task.reset()
            _table_low, table_high = EVAL.p.getAABB(
                task.objects["table"], physicsClientId=self.client)
            pot = task.get_object_position("pot")
            left = task.get_object_position("handle_l")
            right = task.get_object_position("handle_r")
            self.assertFalse(task.check_success())
            self.assertGreater(len(EVAL.p.getCollisionShapeData(
                task.objects["pot"], -1,
                physicsClientId=self.client)), 1)
            self.assertAlmostEqual(
                float(table_high[2]), float(pot[2]) - 0.065, places=3)
            self.assertGreater(float(left[2]), float(table_high[2]) + 0.08)
            self.assertGreater(float(right[2]), float(table_high[2]) + 0.08)
            self.assertLess(float(left[1]), -0.08)
            self.assertGreater(float(right[1]), 0.08)
        finally:
            task._clear_objects()

    def test_potbimanual_success_requires_an_active_arm_clamp(self):
        policy = object.__new__(EVAL.DualCameraPolicy)
        policy.left = SimpleNamespace(tracking_started=True)
        policy.right = SimpleNamespace(tracking_started=True)
        policy.steps = 100
        policy._pot_handle_success_gate = {}
        policy._pot_arm_clamp = {"active": False}
        self.assertFalse(policy.success_allowed(None)[0])
        policy._pot_arm_clamp["active"] = True
        self.assertEqual((True, ""), policy.success_allowed(None))

class SceneShiftTests(unittest.TestCase):
    """``solve_shift`` 是纯 numpy：拉了之后必须进圈，已经进圈的不许乱动。"""

    def test_far_cloud_is_pulled_inside_the_reach_sphere(self):
        shoulder = np.array([0.0, 0.0, 1.43])
        cloud = [[0.5, -0.3, 0.45], [0.3, 0.3, 0.45]]
        info = EVAL.solve_shift(shoulder, cloud, 0.55, table_min_x=0.0)
        moved = np.asarray(cloud, float) + np.array([info["dx_obj"], 0.0,
                                                     info["dz_obj"]])
        farthest = float(np.linalg.norm(moved - shoulder, axis=1).max())
        self.assertLessEqual(farthest, 0.55 + 1e-6, info)
        self.assertEqual(2, info["inside"], info)
        self.assertGreater(info["dz_obj"], 0.0, "只抬不降（判据里有绝对 z）")

    def test_cloud_already_inside_is_not_moved(self):
        info = EVAL.solve_shift(np.array([0.0, 0.0, 1.0]), [[0.3, 0.0, 1.0]],
                                0.55, table_min_x=0.0)
        self.assertEqual(0.0, info["dx_obj"])
        self.assertEqual(0.0, info["dz_obj"])
        self.assertTrue(info["feasible"])
        self.assertAlmostEqual(0.24, info["dx_table"], places=6,
                               msg="桌子仍要让开机器人本体")

    def test_no_shoulder_means_no_shift(self):
        info = EVAL.solve_shift(None, [[0.5, 0.0, 0.4]], 0.5)
        self.assertEqual(0.0, info["dx_obj"])
        self.assertFalse(info["feasible"])


class SceneRegistryTests(unittest.TestCase):
    """排除名单 / 场景 op 必须对得上真实任务；10 个代表任务不许被排除。"""

    def test_every_registry_key_is_a_registered_task(self):
        names = set(registered_tasks())
        for registry in (EVAL.CRITERIA_INVALID, EVAL.CRITERIA_ABSOLUTE_Z,
                         EVAL.SCENE_UNSUPPORTED):
            self.assertEqual(set(), set(registry) - names)
        self.assertEqual(set(), set(EVAL.SCENE_OPS) - names)

    def test_representative_tasks_are_all_still_scoreable(self):
        excluded = (set(EVAL.CRITERIA_INVALID) | set(EVAL.CRITERIA_ABSOLUTE_Z)
                    | set(EVAL.SCENE_UNSUPPORTED))
        self.assertEqual(set(), set(EVAL.DEFAULT_TASKS) & excluded,
                         "10 个代表任务里出现了被排除的任务，批次 3 的试点会没任务")

    def test_scene_ops_are_well_formed(self):
        arity = {"resize": 3, "place": 3, "above": 4, "align": 3}
        for task, ops in EVAL.SCENE_OPS.items():
            self.assertTrue(ops, task)
            for op in ops:
                self.assertIn(op[0], arity, task)
                self.assertEqual(arity[op[0]], len(op), "%s: %r" % (task, op))

    def test_pushcube_uses_the_validated_four_centimetre_size(self):
        self.assertEqual(
            [("resize", "cube", (0.02, 0.02, 0.02))],
            EVAL.SCENE_OPS["pushcube"])

    def test_camera30_manifest_is_complete_ordered_and_selects_strategies(self):
        path = (Path(__file__).resolve().parents[1]
                / "devtools" / "camera30_manifest.json")
        entries = json.loads(path.read_text(encoding="utf-8"))["tasks"]
        self.assertEqual(list(range(1, 31)), [entry["id"] for entry in entries])
        names = [entry["task"] for entry in entries]
        self.assertEqual(30, len(names))
        self.assertEqual(30, len(set(names)))
        self.assertEqual(set(registered_tasks()), set(names))
        cube_tasks = {"pushcube", "pickcube", "pickplacecube"}
        ball_tasks = {"balltrashcan", "ballmug", "ballbimanual"}
        for entry in entries:
            expected = ("cube_two_finger" if entry["task"] in cube_tasks
                        else "ball_three_finger"
                        if entry["task"] in ball_tasks
                        else "generic_contact")
            self.assertEqual(expected, entry["strategy"], entry["task"])
            self.assertIn(entry["side"], {"left", "right", "both"})
        self.assertEqual(
            {"ballbimanual", "potbimanual", "pottray", "plateoven"},
            {entry["task"] for entry in entries
             if entry["side"] == "both"})
        entries_dir = path.parent / "task_entries"
        py_wrappers = sorted(entries_dir.glob("task_*.py"))
        self.assertEqual(30, len(py_wrappers))
        self.assertEqual(
            {f"task_{entry['id']:02d}_{entry['task']}.py" for entry in entries},
            {wrapper.name for wrapper in py_wrappers})
        h1_2_wrappers = sorted(entries_dir.glob("h1_2_task_*.py"))
        self.assertEqual(
            {f"h1_2_task_{entry['id']:02d}_{entry['task']}.py"
             for entry in entries},
            {wrapper.name for wrapper in h1_2_wrappers})
        for entry in entries:
            wrapper = entries_dir / (
                f"h1_2_task_{entry['id']:02d}_{entry['task']}.py")
            self.assertEqual(
                "from _entry_common import run_h1_2\n\n"
                f"run_h1_2({entry['id']})\n",
                wrapper.read_text(encoding="utf-8"))
        g1_wrappers = sorted(entries_dir.glob("g1_task_*.py"))
        self.assertEqual(
            {f"g1_task_{entry['id']:02d}_{entry['task']}.py"
             for entry in entries},
            {wrapper.name for wrapper in g1_wrappers})
        for entry in entries:
            wrapper = entries_dir / (
                f"g1_task_{entry['id']:02d}_{entry['task']}.py")
            self.assertEqual(
                "from _entry_common import run_g1\n\n"
                f"run_g1({entry['id']})\n",
                wrapper.read_text(encoding="utf-8"))

    def test_h1_2_entry_always_selects_h1_2(self):
        import importlib.util

        path = (Path(__file__).resolve().parents[1]
                / "devtools" / "task_entries" / "_entry_common.py")
        spec = importlib.util.spec_from_file_location(
            "_h1_2_entry_common", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        calls = []
        module.main = lambda argv: calls.append(argv) or 0
        with self.assertRaises(SystemExit) as stopped:
            module.run_h1_2(9)
        self.assertEqual(0, stopped.exception.code)
        self.assertEqual(
            [["--task-number", "9", "--force", "--robot", "h1_2"]],
            calls)

    def test_g1_entry_always_selects_g1(self):
        import importlib.util

        path = (Path(__file__).resolve().parents[1]
                / "devtools" / "task_entries" / "_entry_common.py")
        spec = importlib.util.spec_from_file_location(
            "_g1_entry_common", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        calls = []
        module.main = lambda argv: calls.append(argv) or 0
        with self.assertRaises(SystemExit) as stopped:
            module.run_g1(9)
        self.assertEqual(0, stopped.exception.code)
        self.assertEqual(
            [["--task-number", "9", "--force", "--robot", "g1"]],
            calls)

    def test_shift_oracle_only_moves_absolute_z(self):
        ops = EVAL.shift_oracle([("set_z", "cube", 0.66),
                                 ("above", "cube", "plate", 0.06),
                                 ("set_pos", "ball", (0.5, 0.0, 0.65))], 0.75)
        self.assertAlmostEqual(1.41, ops[0][2])
        self.assertEqual(("above", "cube", "plate", 0.06), ops[1])
        self.assertAlmostEqual(1.40, ops[2][2][2])


class SceneLayerTests(unittest.TestCase):
    """真连一个 DIRECT client：过完场景层，任务必须 稳定 / 无假成功 / 全在圈内。"""

    @classmethod
    def setUpClass(cls):
        import pybullet as p
        cls.client = p.connect(p.DIRECT)
        cls.arm = EVAL.measure_arm("h1_2")

    @classmethod
    def tearDownClass(cls):
        import pybullet as p
        if cls.client >= 0:
            p.disconnect(cls.client)

    def _prepare(self, name, steps=240, **prepare_options):
        from teleoperation.simulation.tasks import (
            get_task, register_builtin_tasks)
        register_builtin_tasks()
        AUDIT.fresh(self.client)
        task = get_task(name)(self.client)
        task.reset()
        scene = EVAL.TaskScene(self.client, task, robot="h1_2",
                               shoulder=self.arm["shoulder_m"],
                               reach=self.arm["reach_m"], name=name)
        return task, scene.prepare(steps, **prepare_options)

    def test_pushcube_becomes_stable_and_reachable(self):
        task, report = self._prepare("pushcube")
        try:
            self.assertTrue(report["settle"]["stable"], report["settle"])
            self.assertFalse(report["criteria_at_reset"])
            self.assertEqual(report["in_reach"]["total"], report["in_reach"]["inside"])
        finally:
            task._clear_objects()

    def test_camera_pushcube_target_moves_inward_from_the_near_edge(self):
        task, report = self._prepare(
            "pushcube", camera_pushcube_target=True)
        try:
            details = report["camera_pushcube_target"]
            self.assertGreaterEqual(details["near_edge_clearance_m"], 0.139)
            self.assertLessEqual(details["centerline_error_m"], 0.031)
            self.assertGreater(details["cube_target_distance_m"], 0.05)
        finally:
            task._clear_objects()

    def test_camera_pushcube_g1_layout_is_on_table_and_in_right_arm_reach(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="g1", task_name="pushcube", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("g1")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="g1",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pushcube", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_pushcube_target=True)
            details = report["camera_pushcube_target"]
            final_ik = report["ik_reach"]
            self.assertEqual(final_ik["source"], "camera_pushcube_g1")
            self.assertTrue(final_ik["ok"], final_ik)
            self.assertLessEqual(
                final_ik["objects"]["cube"]["residual_mm"], 30.0)
            self.assertLessEqual(
                final_ik["objects"]["target"]["residual_mm"], 30.0)
            self.assertAlmostEqual(
                details["cube_center_m"][0],
                details["target_center_m"][0], places=6)
            self.assertGreaterEqual(
                details["cube_target_distance_m"], 0.09)
            table_top = report["bench_top_m"]
            cube = EVAL.body_pose(env.client, env.task.objects["cube"])[0]
            target = EVAL.body_pose(env.client, env.task.objects["target"])[0]
            self.assertAlmostEqual(
                cube[0], details["cube_center_m"][0],
                msg=(cube, target, details))
            self.assertAlmostEqual(
                target[0], details["target_center_m"][0],
                msg=(cube, target, details))
            self.assertGreater(float(cube[2]), float(table_top))
            self.assertGreater(float(target[2]), float(table_top))
            table_low, _table_high = EVAL.aabb(
                env.client, env.task.objects[EVAL.TABLE_KEY])
            cube_low, _cube_high = EVAL.aabb(
                env.client, env.task.objects["cube"])
            target_low, _target_high = EVAL.aabb(
                env.client, env.task.objects["target"])
            self.assertGreaterEqual(cube_low[0], table_low[0])
            self.assertGreaterEqual(target_low[0], table_low[0])
            self.assertFalse(env.task.check_success(), report)
        finally:
            env.close()

    def test_objects_are_lifted_onto_the_bench(self):
        task, report = self._prepare("pickcube")
        try:
            self.assertIn("cube", report["rest_on_table"],
                          "baseline 把方块中心摆在台面高度，必须抬上来")
            self.assertGreater(report["bench_top_m"], 0.9)
        finally:
            task._clear_objects()

    def test_pot_handles_are_bound_before_the_scripted_settle(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="potbimanual", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        env.reset(randomize=False)
        task = env.task
        scene = EVAL.TaskScene(
            env.client, task, robot="h1_2",
            shoulder=self.arm["shoulder_m"], reach=self.arm["reach_m"],
            name="potbimanual", robot_id=env.robot_id)
        try:
            report = scene.prepare(EVAL.SETTLE_STEPS, ik_workspace=True)
            self.assertEqual(
                {("pot", "handle_l"), ("pot", "handle_r")},
                {(item["parent"], item["child"])
                 for item in report["rigid_bindings"]})
            self.assertIsInstance(report["table_cover"], dict)
            self.assertTrue(report["settle"]["stable"], report["settle"])
            pot = task.get_object_position("pot")
            _pot_pos, pot_orn = EVAL.body_pose(
                env.client, task.objects["pot"])
            self.assertLess(abs(float(pot_orn[0])), 0.05)
            self.assertLess(abs(float(pot_orn[1])), 0.05)
            for key in ("handle_l", "handle_r"):
                handle = task.get_object_position(key)
                self.assertLess(
                    float(np.linalg.norm(handle[:2] - pot[:2])), 0.15,
                    (key, handle, pot))
                self.assertGreater(handle[2], report["bench_top_m"] - 0.03)
            keys = ("pot", "handle_l", "handle_r")
            EVAL.DualCameraPolicy._set_startup_object_collisions(
                env, keys, enabled=False)
            EVAL.p.resetBaseVelocity(
                task.objects["pot"], [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], physicsClientId=env.client)
            EVAL.p.setGravity(
                0.0, 0.0, -9.81, physicsClientId=env.client)
            for _ in range(240):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            self.assertFalse(task.check_success())
            self.assertLess(
                float(task.get_object_position("pot")[2]),
                float(report["bench_top_m"]) + 0.15)
        finally:
            env.close()

    def test_scripted_pre_grasp_freeze_restores_object_mass(self):
        from teleoperation.simulation.environment import SimulationEnv
        import task_scripted

        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        env.reset(randomize=False)
        try:
            policy = task_scripted.ScriptedPolicy(
                env, task_name="balltrashcan", side="right", grasp_assist=True)
            ball = env.task.objects["ball"]
            self.assertIn("ball", policy.frozen_masses)
            self.assertEqual(
                0.0, EVAL.p.getDynamicsInfo(
                    ball, -1, physicsClientId=env.client)[0])
            policy._restore_grasp_mass("ball")
            self.assertAlmostEqual(
                0.03, EVAL.p.getDynamicsInfo(
                    ball, -1, physicsClientId=env.client)[0], places=6)
            self.assertNotIn("ball", policy.frozen_masses)
        finally:
            env.close()

    def test_ballbimanual_does_not_succeed_only_because_the_table_was_raised(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="ballbimanual", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        env.reset(randomize=False)
        scene = EVAL.TaskScene(
            env.client, env.task, robot="h1_2",
            shoulder=self.arm["shoulder_m"], reach=self.arm["reach_m"],
            name="ballbimanual", robot_id=env.robot_id)
        try:
            report = scene.prepare(EVAL.SETTLE_STEPS, ik_workspace=True)
            self.assertFalse(report["criteria_at_reset"], report)
        finally:
            env.close()

    def test_pickcube_uses_the_native_hand_pre_grasp_region(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(robot_type="h1_2", task_name="pickcube",
                            render=False, record=False,
                            data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pickcube", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_cube_pre_grasp=True,
                ik_comfort_fraction=0.98)
            self.assertIn("camera_cube_pre_grasp", report)
            cube = EVAL.body_pose(env.client, env.task.objects["cube"])[0]
            target = np.asarray(
                report["camera_cube_pre_grasp"]["target_center_m"])
            self.assertLessEqual(float(np.linalg.norm(cube - target)), 0.01)
            low, high = EVAL.aabb(env.client, env.task.objects["cube"])
            self.assertLess(float(high[0] - low[0]), 0.05,
                            "cube must fit inside the native pinch envelope")
        finally:
            env.close()

    def test_camera_side_bias_keeps_pickplace_objects_on_the_table(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(robot_type="h1_2", task_name="pickplacecube",
                            render=False, record=False,
                            data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pickplacecube", robot_id=env.robot_id)
            scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29,
                camera_pickplace_spacing=True,
                ik_comfort_fraction=0.98)
            supported, reason = EVAL.task_objects_supported(env)
            self.assertTrue(supported, reason)
            low, _high = EVAL.aabb(env.client, env.task.objects["table"])
            self.assertGreaterEqual(float(low[0]), 0.20)
            self.assertIn("camera_cube_pre_grasp", scene.report)
            cube = EVAL.body_pose(env.client, env.task.objects["cube"])[0]
            plate = EVAL.body_pose(env.client, env.task.objects["plate"])[0]
            self.assertGreaterEqual(
                scene.report["camera_pickplace_spacing_m"], 0.13,
                "抓取起点和放置目标必须留出足够的搬运距离")
            self.assertGreaterEqual(
                float(np.linalg.norm(
                    np.asarray(cube[:2]) - np.asarray(plate[:2]))),
                0.10,
                "方块初始位置必须在盘子外")
            self.assertGreaterEqual(
                float(cube[0]), float(low[0]) + 0.054,
                "方块必须深入桌面，不能贴着机器人侧桌沿")
            self.assertGreaterEqual(
                float(cube[0]), float(scene.shoulder[0]) + 0.20,
                "预抓取方块不能退到机器人躯干内部")
            self.assertGreaterEqual(
                float(plate[0]), float(scene.shoulder[0]) + 0.33,
                "放置区必须明显位于机器人近侧抓取区之外")
            self.assertGreaterEqual(
                float(EVAL.p.getDynamicsInfo(
                    env.task.objects["plate"], -1,
                    physicsClientId=env.client)[0]), 0.0,
                "放置盘必须是固定目标，不能被机器人轻碰就滑走")
            for key, body in (("cube", env.task.objects["cube"]),
                              ("plate", env.task.objects["plate"])):
                residual = scene.report["ik_reach"]["objects"][key][
                    "residual_mm"]
                # The camera cube is moved to the native-hand pinch centre
                # after the generic IK pass; 2 cm covers that final shift.
                self.assertLessEqual(residual, 20.0, (key, residual))
        finally:
            env.close()

    def test_camera_pickplace_gr1_starts_clear_of_the_destination(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="gr1_t2", task_name="pickplacecube", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("gr1_t2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="gr1_t2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pickplacecube", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_pickplace_spacing=True,
                ik_comfort_fraction=0.98)
            cube = EVAL.body_pose(env.client, env.task.objects["cube"])[0]
            plate = EVAL.body_pose(env.client, env.task.objects["plate"])[0]
            spacing = float(np.linalg.norm(
                np.asarray(cube[:2]) - np.asarray(plate[:2])))
            self.assertGreaterEqual(spacing, 0.10)
            self.assertFalse(env.task.check_success(), report)
            self.assertTrue(
                report["camera_pickplace_final_spacing"]["feasible"])
            self.assertLessEqual(
                report["camera_pickplace_final_spacing"][
                    "plate_ik_residual_mm"],
                20.0)
        finally:
            env.close()

    def test_camera_balltrashcan_uses_a_real_pre_grasp_start(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(robot_type="h1_2", task_name="balltrashcan",
                            render=False, record=False,
                            data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="balltrashcan", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29,
                camera_balltrashcan_setup=True)
            supported, reason = EVAL.task_objects_supported(env)
            self.assertTrue(supported, reason)
            self.assertFalse(report["criteria_at_reset"])
            ball = EVAL.body_pose(env.client, env.task.objects["ball"])[0]
            target = np.asarray(
                report["camera_balltrashcan_setup"]["target_center_m"])
            np.testing.assert_allclose(ball, target, atol=0.01)
            ball_low, _ = EVAL.aabb(env.client, env.task.objects["ball"])
            _, table_high = EVAL.aabb(env.client, env.task.objects["table"])
            self.assertGreaterEqual(
                float(ball_low[2]), float(table_high[2]) - 1e-6,
                "pre-grasp ball must not penetrate the tabletop")
            self.assertEqual(
                0.0, float(EVAL.p.getDynamicsInfo(
                    env.task.objects["trashcan"], -1,
                    physicsClientId=env.client)[0]))
            self.assertGreaterEqual(
                float(EVAL.p.getDynamicsInfo(
                    env.task.objects["ball"], -1,
                    physicsClientId=env.client)[6]), 0.10)
            shell = report["camera_balltrashcan_setup"][
                "ball_collision_shell"]
            self.assertIsNotNone(shell)
            self.assertGreater(
                shell["collision_radius_m"], shell["visible_radius_m"])
            setup = report["camera_balltrashcan_setup"]
            self.assertEqual("true_fist", setup["grasp_pose"])
            self.assertEqual(
                EVAL.BALL_TABLE_EDGE_MARGIN_M,
                setup["table_edge_margin_m"])
            # 2026-12-06：目标（垃圾桶）位置不动 —— 不再有「往左/往前挪」的美化位移。
            self.assertEqual(0.0, setup["trashcan_left_shift_m"])
            self.assertEqual(0.0, setup["trashcan_forward_shift_m"])
            low, _high = EVAL.aabb(env.client, env.task.objects["table"])
            self.assertGreaterEqual(
                float(ball[0]) - float(low[0]),
                EVAL.BALL_TABLE_EDGE_MARGIN_M - 0.005,
                "camera ball must start safely inside the table edge")

            can_position = EVAL.body_pose(
                env.client, env.task.objects["trashcan"])[0]
            EVAL.p.resetBasePositionAndOrientation(
                env.task.objects["ball"],
                [float(can_position[0]), float(can_position[1]), 1.23],
                [0.0, 0.0, 0.0, 1.0], physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                env.task.objects["ball"], [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], physicsClientId=env.client)
            for _ in range(480):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            self.assertTrue(env.task.check_success())
            self.assertLess(
                float(EVAL.body_pose(
                    env.client, env.task.objects["ball"])[0][2]),
                float(can_position[2]) + 0.08)
        finally:
            env.close()

    def test_camera_balltrashcan_places_the_ball_for_gr1(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="gr1_t2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        policy = None
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("gr1_t2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="gr1_t2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="balltrashcan", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                camera_balltrashcan_setup=True)
            setup = report["camera_balltrashcan_setup"]
            ball = EVAL.body_pose(env.client, env.task.objects["ball"])[0]
            np.testing.assert_allclose(
                ball, setup["target_center_m"], atol=0.01)
            self.assertGreater(
                float(ball[2]), float(report["bench_top_m"]) + 0.02)

            EVAL.disable_robot_table_collision(
                env, extra_bodies=scene.extra_bodies)
            EVAL.reinforce_hand_object_contacts(env, side="right")
            policy = EVAL.CameraPolicy(
                env, side="right", source=object(), hand_enabled=False,
                preview=False, grasp_assist=True)
            for _ in range(240):
                policy.apply_action(env)
                EVAL.p.stepSimulation(physicsClientId=env.client)
            after_hold = EVAL.body_pose(
                env.client, env.task.objects["ball"])[0]
            self.assertLess(
                float(np.linalg.norm(after_hold - ball)), 0.01,
                "startup hold must not knock the ball off the table")
        finally:
            if policy is not None:
                policy.close()
            env.close()

    def test_camera_pottomato_fixes_pot_at_balltrashcan_position(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="pottomato", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pottomato", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, normalize_table=True,
                camera_pottomato_setup=True)
            setup = report["camera_pottomato_setup"]
            self.assertTrue(setup["pot_fixed"])
            self.assertEqual(
                "camera_balltrashcan_initial", setup["position_source"])
            pot = EVAL.body_pose(env.client, env.task.objects["pot"])[0]
            # 锅先摆在固定 XY（和 balltrashcan 同一个位置）；腕够不到时会在摆场阶段
            # 被「拉近」一次（2026-12-06 现场：g1 的锅在 0.501 m，残差 117 mm）。
            pulled = report.get("camera_target_pulled_in") or {}
            if pulled:
                self.assertIn("pot", pulled["keys"])
                self.assertGreater(abs(float(pulled["moved_m"])), 0.0)
            else:
                np.testing.assert_allclose(
                    pot[:2], EVAL.POTTOMATO_POT_CAMERA_XY_M, atol=1e-6)
            shoulder = np.asarray(arm["shoulder_m"], dtype=float)
            self.assertLessEqual(
                float(np.linalg.norm(np.asarray(pot[:2]) - shoulder[:2])),
                float(arm["reach_m"]) + 0.03,
                "锅必须落在腕可达半径里")
            self.assertAlmostEqual(
                float(pot[2]),
                float(report["bench_top_m"])
                + EVAL.POTTOMATO_POT_HALF_HEIGHT_M,
                places=5)
            self.assertEqual(
                0.0, float(EVAL.p.getDynamicsInfo(
                    env.task.objects["pot"], -1,
                    physicsClientId=env.client)[0]))
            self.assertEqual(
                EVAL.TASK05_CONTAINER_LATERAL_FRICTION,
                float(EVAL.p.getDynamicsInfo(
                    env.task.objects["pot"], -1,
                    physicsClientId=env.client)[1]))
            shell = setup["tomato_collision_shell"]
            self.assertIsNotNone(shell)
            self.assertAlmostEqual(0.025, shell["visible_radius_m"])
            self.assertGreater(
                shell["collision_radius_m"], shell["visible_radius_m"])

            reinforcement = EVAL.reinforce_hand_object_contacts(
                env, side="right")
            self.assertEqual(
                EVAL.TASK05_OBJECT_ROLLING_FRICTION,
                reinforcement["objects"][0]["rolling_friction"])
            tomato = env.task.objects["tomato"]
            dynamics = EVAL.p.getDynamicsInfo(
                tomato, -1, physicsClientId=env.client)
            self.assertEqual(
                EVAL.TASK05_OBJECT_LATERAL_FRICTION, float(dynamics[1]))
            self.assertEqual(0.0, float(dynamics[5]))
            self.assertEqual(
                EVAL.TASK05_OBJECT_ROLLING_FRICTION, float(dynamics[6]))
            self.assertEqual(
                EVAL.TASK05_OBJECT_SPINNING_FRICTION, float(dynamics[7]))
            self.assertEqual(
                EVAL.TASK05_OBJECT_LINEAR_DAMPING,
                setup["object_dynamics"]["linear_damping"])
            self.assertEqual(
                EVAL.TASK05_OBJECT_ANGULAR_DAMPING,
                setup["object_dynamics"]["angular_damping"])
            for name in ("pot", "table"):
                self.assertEqual(
                    EVAL.TASK05_OBJECT_LATERAL_FRICTION,
                    float(EVAL.p.getDynamicsInfo(
                        env.task.objects[name], -1,
                        physicsClientId=env.client)[1]))

            before = np.asarray(pot, dtype=np.float64)
            for _ in range(240):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            after = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["pot"])[0], dtype=np.float64)
            np.testing.assert_allclose(after, before, atol=1e-6)
        finally:
            env.close()

    def test_camera_pottomato_uses_a_reachable_gr1_tomato_start(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="gr1_t2", task_name="pottomato", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("gr1_t2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="gr1_t2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pottomato", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_pottomato_setup=True,
                ik_comfort_fraction=0.98)
            setup = report["camera_pottomato_setup"]
            tomato = EVAL.body_pose(env.client, env.task.objects["tomato"])[0]
            np.testing.assert_allclose(
                tomato[:2], EVAL.POTTOMATO_GR1_TOMATO_CAMERA_XY_M,
                atol=0.005)
            self.assertLessEqual(
                setup["tomato_start_ik_residual_mm"], 15.0)
            self.assertFalse(env.task.check_success())
        finally:
            env.close()

    def test_camera_pottray_fixes_tray_at_balltrashcan_position(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="pottray", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="pottray", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="both", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=0.0,
                layout_table_min_x=0.29, normalize_table=True,
                camera_pottray_setup=True)
            setup = report["camera_pottray_setup"]
            self.assertTrue(setup["tray_fixed"])
            tray = EVAL.body_pose(env.client, env.task.objects["tray"])[0]
            # 托盘先摆在固定 XY（任务 5 垃圾桶的位置）；短臂机器人会被夹进
            # 「肩 + 0.9 × reach」，随后目标拉近可能再挪一次（2026-12-06 现场）。
            clamped = report.get("camera_pottray_reach_clamped_m")
            pulled = report.get("camera_target_pulled_in") or {}
            if not clamped and not pulled:
                np.testing.assert_allclose(
                    tray[:2], EVAL.POTTRAY_TRAY_CAMERA_XY_M, atol=1e-6)
            shoulder = np.asarray(arm["shoulder_m"], dtype=float)
            self.assertLessEqual(
                float(np.linalg.norm(np.asarray(tray[:2]) - shoulder[:2])),
                float(arm["reach_m"]) + 0.03,
                "托盘必须落在腕可达半径里")
            self.assertAlmostEqual(
                float(tray[2]),
                float(report["bench_top_m"])
                + EVAL.POTTRAY_TRAY_HALF_HEIGHT_M,
                places=5)
            self.assertEqual(
                0.0, float(EVAL.p.getDynamicsInfo(
                    env.task.objects["tray"], -1,
                    physicsClientId=env.client)[0]))
            before = tray.copy()
            for _ in range(240):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            np.testing.assert_allclose(
                EVAL.body_pose(env.client, env.task.objects["tray"])[0],
                before, atol=1e-6)
        finally:
            env.close()

    def test_camera_ballmug_uses_validated_grasp_start_and_fixed_cup(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="ballmug", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="ballmug", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_ballmug_setup=True)
            supported, reason = EVAL.task_objects_supported(env)
            self.assertTrue(supported, reason)
            self.assertFalse(report["criteria_at_reset"])
            setup = report["camera_ballmug_setup"]
            ball = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["ball"])[0])
            np.testing.assert_allclose(
                ball, setup["target_center_m"], atol=0.01)
            self.assertEqual(
                0.0, float(EVAL.p.getDynamicsInfo(
                    env.task.objects["mug"], -1,
                    physicsClientId=env.client)[0]))
            mug = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["mug"])[0])
            self.assertGreater(
                float(np.linalg.norm(ball[:2] - mug[:2])), 0.20)
            self.assertIsNotNone(setup["ball_collision_shell"])
            EVAL.p.resetBasePositionAndOrientation(
                env.task.objects["ball"],
                [float(mug[0]), float(mug[1]), float(mug[2]) + 0.12],
                [0.0, 0.0, 0.0, 1.0], physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                env.task.objects["ball"], [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], physicsClientId=env.client)
            EVAL.p.setGravity(
                0.0, 0.0, -9.81, physicsClientId=env.client)
            for _ in range(720):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            ball_after = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["ball"])[0])
            self.assertTrue(
                env.task.check_success(), (mug.tolist(), ball_after.tolist()))
            self.assertLess(
                float(ball_after[2]),
                float(mug[2]) + 0.05)
        finally:
            env.close()

    def test_camera_ballmug_places_the_ball_for_gr1(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="gr1_t2", task_name="ballmug", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        policy = None
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("gr1_t2")
            scene = EVAL.TaskScene(
                env.client, env.task, robot="gr1_t2",
                shoulder=arm["shoulder_m"], reach=arm["reach_m"],
                name="ballmug", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_ballmug_setup=True,
                ik_comfort_fraction=0.98)
            setup = report["camera_ballmug_setup"]
            ball = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["ball"])[0])
            np.testing.assert_allclose(
                ball, setup["target_center_m"], atol=0.01)
            self.assertGreater(
                float(ball[2]), float(report["bench_top_m"]) + 0.02)
            self.assertFalse(env.task.check_success())

            EVAL.disable_robot_table_collision(
                env, extra_bodies=scene.extra_bodies)
            EVAL.reinforce_hand_object_contacts(env, side="right")
            policy = EVAL.CameraPolicy(
                env, side="right", source=object(), hand_enabled=False,
                preview=False, grasp_assist=True)
            for _ in range(240):
                policy.apply_action(env)
                EVAL.p.stepSimulation(physicsClientId=env.client)
            after_hold = np.asarray(EVAL.body_pose(
                env.client, env.task.objects["ball"])[0])
            self.assertLess(
                float(np.linalg.norm(after_hold - ball)), 0.01,
                "startup hold must not knock the ball away")
        finally:
            if policy is not None:
                policy.close()
            env.close()

    def test_gr1_single_side_camera_parks_unused_left_arm(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="gr1_t2", task_name="ballmug", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            right_before = {
                name: EVAL.p.getJointState(
                    env.robot_id, int(env.robot_loader.all_joints[name]),
                    physicsClientId=env.client)[0]
                for name in env.robot_loader.arm_joints["right"]}
            details = EVAL.park_unused_camera_arm(env, "right")
            self.assertEqual("left", details["side"])
            self.assertTrue(details["joints"])
            for name in env.robot_loader.arm_joints["left"]:
                angle = EVAL.p.getJointState(
                    env.robot_id, int(env.robot_loader.all_joints[name]),
                    physicsClientId=env.client)[0]
                self.assertAlmostEqual(0.0, float(angle), places=8)
            for name, before in right_before.items():
                after = EVAL.p.getJointState(
                    env.robot_id, int(env.robot_loader.all_joints[name]),
                    physicsClientId=env.client)[0]
                self.assertAlmostEqual(before, after, places=8)
        finally:
            env.close()

    def test_sphere_cage_pose_forms_multiple_physical_contacts(self):
        from teleoperation.simulation.environment import SimulationEnv
        from teleoperation.robots.hand_spec import load_hand_spec
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_sphere_cage_pose,
        )
        from teleoperation.simulation.hand_mount import find_hand_base_link

        spec = load_hand_spec("h1_2", "right")
        pose, center = independent_sphere_cage_pose(spec, 0.03)
        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            for name, value in spec.expand(pose).items():
                joint = env.robot_loader.all_joints.get(name)
                if joint is None:
                    continue
                EVAL.p.resetJointState(
                    env.robot_id, joint, float(value),
                    physicsClientId=env.client)
                EVAL.p.setJointMotorControl2(
                    env.robot_id, joint, EVAL.p.POSITION_CONTROL,
                    targetPosition=float(value), force=500,
                    physicsClientId=env.client)
            hand_link, _name = find_hand_base_link(
                env.robot_id, "h1_2", "right", env.client)
            hand = EVAL.p.getLinkState(
                env.robot_id, hand_link, computeForwardKinematics=True,
                physicsClientId=env.client)
            world_center, _ = EVAL.p.multiplyTransforms(
                hand[4], hand[5], center, [0, 0, 0, 1],
                physicsClientId=env.client)
            ball = env.task.objects["ball"]
            EVAL.p.resetBasePositionAndOrientation(
                ball, world_center, [0, 0, 0, 1],
                physicsClientId=env.client)
            EVAL.p.changeDynamics(
                ball, -1, mass=0.03, lateralFriction=1.2,
                physicsClientId=env.client)
            for _ in range(120):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            contacts = EVAL.p.getContactPoints(
                bodyA=env.robot_id, bodyB=ball,
                physicsClientId=env.client)
            links = {int(contact[3]) for contact in contacts}
            self.assertGreaterEqual(len(links), 2, contacts)
        finally:
            env.close()

    def test_measured_ball_cage_pose_contacts_all_five_fingers(self):
        from teleoperation.simulation.environment import SimulationEnv
        from teleoperation.robots.hand_spec import load_hand_spec
        from teleoperation.simulation.hand_mount import find_hand_base_link

        spec = load_hand_spec("h1_2", "right")
        pose = np.asarray(EVAL.MEASURED_BALL_CAGE_POSE, dtype=np.float64)
        local_center = np.asarray(
            EVAL.MEASURED_BALL_CAGE_CENTER, dtype=np.float64)
        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            EVAL.p.setGravity(0, 0, 0, physicsClientId=env.client)
            ball = env.task.objects["ball"]
            table = env.task.objects["table"]
            EVAL.p.setCollisionFilterPair(
                ball, table, -1, -1, 0, physicsClientId=env.client)
            EVAL.disable_robot_table_collision(env)
            for index in range(EVAL.p.getNumJoints(
                    env.robot_id, physicsClientId=env.client)):
                name = EVAL.p.getJointInfo(
                    env.robot_id, index, physicsClientId=env.client)[12]
                name = name.decode("utf-8", errors="ignore")
                if name.startswith("L_"):
                    EVAL.p.setCollisionFilterPair(
                        env.robot_id, ball, index, -1, 0,
                        physicsClientId=env.client)
            for name, value in spec.expand(pose).items():
                joint = env.robot_loader.all_joints.get(name)
                if joint is None:
                    continue
                EVAL.p.resetJointState(
                    env.robot_id, joint, float(value),
                    physicsClientId=env.client)
                EVAL.p.setJointMotorControl2(
                    env.robot_id, joint, EVAL.p.POSITION_CONTROL,
                    targetPosition=float(value), force=250,
                    physicsClientId=env.client)
            hand_link, _name = find_hand_base_link(
                env.robot_id, "h1_2", "right", env.client)
            hand = EVAL.p.getLinkState(
                env.robot_id, hand_link, computeForwardKinematics=True,
                physicsClientId=env.client)
            center, _orientation = EVAL.p.multiplyTransforms(
                hand[4], hand[5], local_center, [0, 0, 0, 1],
                physicsClientId=env.client)
            EVAL.p.resetBasePositionAndOrientation(
                ball, center, [0, 0, 0, 1], physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                ball, [0, 0, 0], [0, 0, 0], physicsClientId=env.client)
            contacted = set()
            for _ in range(100):
                EVAL.p.stepSimulation(physicsClientId=env.client)
                for contact in EVAL.p.getContactPoints(
                        bodyA=env.robot_id, bodyB=ball,
                        physicsClientId=env.client):
                    if int(contact[3]) < 0:
                        continue
                    link_name = EVAL.p.getJointInfo(
                        env.robot_id, int(contact[3]),
                        physicsClientId=env.client)[12]
                    link_name = link_name.decode(
                        "utf-8", errors="ignore").lower()
                    if not link_name.startswith("r_"):
                        continue
                    for finger in ("thumb", "index", "middle", "ring", "pinky"):
                        if finger in link_name:
                            contacted.add(finger)
            self.assertEqual(
                {"thumb", "index", "middle", "ring", "pinky"},
                contacted)
        finally:
            env.close()

    def test_measured_ball_cage_pose_can_hold_and_lift_with_physics(self):
        """Hold and lift a free ball in the measured cage under gravity.

        This is a deterministic grasp bench, not a task shortcut: the robot base
        stays fixed, the ball remains a free rigid body, and success requires
        real multi-finger contacts plus a wrench-cone force closure before the
        arm is allowed to lift it.  The cage is assembled at zero gravity, then
        real gravity is restored before the hold is accepted.  Lift joint
        targets are precomputed in a separate fixture so ``PyBulletArmIK.solve``
        cannot teleport the arm or ball after contact is established.
        """
        from teleoperation.simulation.environment import SimulationEnv
        from teleoperation.robots.hand_spec import load_hand_spec
        from teleoperation.simulation.arm_ik import PyBulletArmIK
        from teleoperation.simulation.hand_mount import find_hand_base_link

        spec = load_hand_spec("h1_2", "right")
        cage_pose = spec.expand(np.asarray(
            EVAL.MEASURED_BALL_CAGE_POSE, dtype=np.float64))
        open_pose = spec.expand(np.asarray(
            spec.q_reference, dtype=np.float64))
        local_center = np.asarray(
            EVAL.MEASURED_BALL_CAGE_CENTER, dtype=np.float64)

        def precompute_lift_solutions():
            lift_env = SimulationEnv(
                robot_type="h1_2", task_name="balltrashcan", render=False,
                record=False,
                data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
            try:
                lift_env.reset(randomize=False)
                arm_ik = PyBulletArmIK(
                    lift_env.robot_id, lift_env.client, robot_type="h1_2",
                    sides=("right",), ik_mode="pose", lock_others=True,
                    arm_force=3000)
                measured = arm_ik.measure("right")
                start = np.asarray(measured[0], dtype=np.float64)
                orientation = tuple(float(value) for value in measured[1])
                initial = {
                    name: float(EVAL.p.getJointState(
                        lift_env.robot_id, index,
                        physicsClientId=lift_env.client)[0])
                    for index, name in arm_ik.arm["right"]}
                final = arm_ik.solve(
                    "right", tuple(start + np.array([0.0, 0.0, 0.050])),
                    orientation=orientation, source="world")
                return [
                    {name: initial[name] + (step / 50.0)
                     * (float(final[name]) - initial[name])
                     for name in initial}
                    for step in range(1, 51)]
            finally:
                lift_env.close()

        lift_solutions = precompute_lift_solutions()
        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            # Assemble the deterministic bench at zero gravity, then restore
            # real gravity before declaring or lifting the grasp.  The open
            # hand does not support a ball suspended at the final cage centre,
            # so leaving gravity on would test the fixture rather than the cage.
            EVAL.p.setGravity(0, 0, 0, physicsClientId=env.client)
            ball = env.task.objects["ball"]
            table = env.task.objects["table"]
            hand_link, _name = find_hand_base_link(
                env.robot_id, "h1_2", "right", env.client)
            joints = env.robot_loader.all_joints
            EVAL.p.setCollisionFilterPair(
                ball, table, -1, -1, 0, physicsClientId=env.client)
            EVAL.reinforce_hand_object_contacts(
                env, side="right", friction=2.0)
            for index in range(EVAL.p.getNumJoints(
                    env.robot_id, physicsClientId=env.client)):
                name = EVAL.p.getJointInfo(
                    env.robot_id, index, physicsClientId=env.client)[12]
                name = name.decode("utf-8", errors="ignore")
                if name.startswith("L_"):
                    EVAL.p.setCollisionFilterPair(
                        env.robot_id, ball, index, -1, 0,
                        physicsClientId=env.client)

            def set_fingers(pose):
                for name, value in pose.items():
                    joint = joints.get(name)
                    if joint is None:
                        continue
                    EVAL.p.setJointMotorControl2(
                        env.robot_id, joint, EVAL.p.POSITION_CONTROL,
                        targetPosition=float(value),
                        force=250,
                        physicsClientId=env.client)

            def contact_state():
                contacts_now = EVAL.p.getContactPoints(
                    bodyA=env.robot_id, bodyB=ball,
                    physicsClientId=env.client)
                names_now = []
                for contact in contacts_now:
                    link = int(contact[3])
                    if link < 0:
                        continue
                    name = EVAL.p.getJointInfo(
                        env.robot_id, link,
                        physicsClientId=env.client)[12]
                    names_now.append(
                        name.decode("utf-8", errors="ignore").lower())
                groups_now = {
                    finger for finger in
                    ("thumb", "index", "middle", "ring", "pinky")
                    if any(finger in name for name in names_now)}
                ball_pose_now = EVAL.p.getBasePositionAndOrientation(
                    ball, physicsClientId=env.client)[0]
                closure_now = EVAL.contact_wrench_force_closure(
                    contacts_now, ball_pose_now,
                    friction_coefficient=EVAL.BALL_CONTACT_FRICTION_COEFFICIENT,
                    moment_scale_m=EVAL.BALL_FORCE_CLOSURE_MOMENT_M)
                return contacts_now, names_now, groups_now, ball_pose_now, closure_now

            for name, value in open_pose.items():
                joint = joints.get(name)
                if joint is None:
                    continue
                EVAL.p.resetJointState(
                    env.robot_id, joint, float(value),
                    targetVelocity=0.0,
                    physicsClientId=env.client)
            set_fingers(open_pose)
            for _ in range(120):
                EVAL.p.stepSimulation(physicsClientId=env.client)

            for name, value in cage_pose.items():
                joint = joints.get(name)
                if joint is None:
                    continue
                EVAL.p.resetJointState(
                    env.robot_id, joint, float(value),
                    targetVelocity=0.0,
                    physicsClientId=env.client)
            set_fingers(cage_pose)
            for _ in range(20):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            hand = EVAL.p.getLinkState(
                env.robot_id, hand_link, computeForwardKinematics=True,
                physicsClientId=env.client)
            center, _orientation = EVAL.p.multiplyTransforms(
                hand[4], hand[5], local_center.tolist(), [0, 0, 0, 1],
                physicsClientId=env.client)
            EVAL.p.resetBasePositionAndOrientation(
                ball, center, [0, 0, 0, 1], physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                ball, [0, 0, 0], [0, 0, 0], physicsClientId=env.client)
            start_ball_z = float(center[2])

            for _ in range(100):
                EVAL.p.stepSimulation(physicsClientId=env.client)

            _contacts, _names, pre_groups, pre_ball, _closed = contact_state()
            joint_errors = {
                name: abs(float(EVAL.p.getJointState(
                    env.robot_id, joints[name],
                    physicsClientId=env.client)[0]) - float(value))
                for name, value in cage_pose.items()
                if name in joints}
            self.assertEqual(
                {"thumb", "index", "middle", "ring", "pinky"}, pre_groups,
                "cage did not contact all fingers before gravity: names=%s "
                "max_joint_error=%.4f"
                % (sorted(_names), max(joint_errors.values())))
            self.assertTrue(
                EVAL.has_thumb_opposition(_names),
                "validated cage must use the thumb pad, not only the web-side "
                "proximal link: %s" % sorted(_names))
            self.assertTrue(
                EVAL.has_pinky_side_support(_names),
                "validated cage must use the pinky knuckle as the side wall: %s"
                % sorted(_names))
            EVAL.p.setGravity(0, 0, -9.81, physicsClientId=env.client)
            for _ in range(120):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            contacts, link_names, groups, ball_pose, closed = contact_state()
            details = (
                "pre_groups=%s pre_ball_z=%.4f groups=%s contacts=%d "
                "force_closure=%s ball_z=%.4f"
                % (sorted(pre_groups), float(pre_ball[2]), sorted(groups),
                   len(contacts), closed, float(ball_pose[2])))
            self.assertEqual(
                {"thumb", "index", "middle", "ring", "pinky"}, groups, details)
            self.assertTrue(closed, details)

            wrist_before = EVAL.p.getLinkState(
                env.robot_id, hand_link, computeForwardKinematics=True,
                physicsClientId=env.client)[4]
            arm_ik = PyBulletArmIK(
                env.robot_id, env.client, robot_type="h1_2",
                sides=("right",), ik_mode="position", lock_others=True,
                arm_force=3000)
            lift_trace = []
            for lift_step, solution in enumerate(lift_solutions, 1):
                arm_ik.apply("right", solution)
                for _ in range(48):
                    EVAL.p.stepSimulation(physicsClientId=env.client)
                step_contacts, step_names, step_groups, step_ball, step_closed = (
                    contact_state())
                lift_trace.append((
                    lift_step,
                    sorted(step_groups),
                    len(step_contacts),
                    bool(step_closed),
                    round(float(step_ball[2]), 4)))
            wrist_after = EVAL.p.getLinkState(
                env.robot_id, hand_link, computeForwardKinematics=True,
                physicsClientId=env.client)[4]
            lifted_z = float(EVAL.p.getBasePositionAndOrientation(
                ball, physicsClientId=env.client)[0][2])
            self.assertGreater(
                lifted_z, start_ball_z + 0.020,
                "measured cage did not lift the free ball: %s start=%.4f "
                "end=%.4f wrist_before=%s wrist_after=%s "
                "last_solution=%s"
                % (details, start_ball_z, lifted_z,
                   [round(float(value), 4) for value in wrist_before],
                   [round(float(value), 4) for value in wrist_after],
                   {name: round(float(value), 4)
                    for name, value in lift_solutions[-1].items()})
                + " trace=%s" % lift_trace)
            for _ in range(120):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            held_z = float(EVAL.p.getBasePositionAndOrientation(
                ball, physicsClientId=env.client)[0][2])
            self.assertGreater(
                held_z, start_ball_z + 0.020,
                "measured cage lost the ball after lift: start=%.4f held=%.4f"
                % (start_ball_z, held_z))
        finally:
            env.close()

    def test_hand_contact_reinforcement_targets_finger_child_links(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(
            robot_type="h1_2", task_name="balltrashcan", render=False,
            record=False, data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            details = EVAL.reinforce_hand_object_contacts(
                env, side="right", friction=2.0)
            joint = env.robot_loader.all_joints["R_index_intermediate_joint"]
            friction = float(EVAL.p.getDynamicsInfo(
                env.robot_id, -1, physicsClientId=env.client)[1])
            ball_friction = float(EVAL.p.getDynamicsInfo(
                env.task.objects["ball"], -1,
                physicsClientId=env.client)[1])
            self.assertGreaterEqual(friction, 1.9)
            self.assertGreaterEqual(ball_friction, 1.9)
            self.assertGreaterEqual(details["hand_links"], 10)
            self.assertIn(int(joint), details["hand_link_indices"])
            self.assertEqual(
                EVAL.HAND_COLLISION_MARGIN_M,
                details["hand_collision_margin_m"])
            self.assertEqual(
                EVAL.HAND_CCD_RADIUS_M,
                details["hand_ccd_radius_m"])
            self.assertEqual(
                EVAL.HAND_LINK_PHYSICAL_MASS_KG,
                details["hand_link_mass_kg"])
        finally:
            env.close()

    def test_trial_runner_scores_idle_as_failure(self):
        report = EVAL.evaluate_task("h1_2", "pushcube", trials=1, policy="idle",
                                    max_steps=240, settle_steps=120,
                                    verbose=False)
        self.assertEqual(0, report["summary"]["successes"])
        trial = report["trials"][0]
        self.assertLess(trial["joint_travel_rad"], 0.1,
                        "idle 不该让手臂动起来")
        self.assertTrue(trial["scene"]["settle"]["stable"])

    def test_camera_uprearcup_has_rolling_resistance(self):
        from teleoperation.simulation.environment import SimulationEnv

        env = SimulationEnv(robot_type="h1_2", task_name="uprearcup",
                            render=False, record=False,
                            data_dir=str(EVAL.ROOT / "outputs" / "tmp_task_eval"))
        try:
            env.reset(randomize=False)
            arm = EVAL.measure_arm("h1_2")
            # 2026-12-06：uprearcup 不再有单独的 workspace profile —— 台面和
            # 01/02/03 同一条规则（顶面 = 肩 - 0.18 m，近沿 0.29 m，前伸 0.38 m）。
            workspace = EVAL.camera_workspace_profile("uprearcup")
            self.assertEqual({}, workspace)
            shoulder = np.asarray(arm["shoulder_m"], dtype=float).copy()
            scene = EVAL.TaskScene(
                env.client, env.task, robot="h1_2",
                shoulder=shoulder, reach=arm["reach_m"],
                name="uprearcup", robot_id=env.robot_id)
            report = scene.prepare(
                120, ik_workspace=True, side="right", hold_robot=True,
                layout_forward=0.38, layout_drop=0.18,
                layout_lateral=0.15, layout_side_bias=-0.06,
                layout_table_min_x=0.29, camera_cup_stability=True)
            self.assertTrue(report["ik_reach"]["ok"], report["ik_reach"])
            _low, high = EVAL.aabb(env.client, env.task.objects["table"])
            self.assertAlmostEqual(float(shoulder[2]) - 0.18, float(high[2]),
                                   delta=0.01)
            settings = report["camera_cup_stability"]
            self.assertEqual(0.0, settings["rollingFriction"])
            self.assertIn("compound_body", settings)
            self.assertGreaterEqual(settings["mass_kg"], 0.15)
            self.assertGreater(
                settings["collision_radius_m"],
                settings["visible_radius_m"])
            cup_position, cup_orientation = EVAL.body_pose(
                env.client, env.task.objects["cup"])
            cup_rotation = np.asarray(EVAL.p.getMatrixFromQuaternion(
                cup_orientation), dtype=float).reshape(3, 3)
            np.testing.assert_allclose(
                cup_rotation[:, 2], [0.0, 1.0, 0.0], atol=1e-8,
                err_msg="圆柱长轴必须横跨手指方向，才能靠转腕扶正")
            disabled = EVAL.disable_robot_object_collision_except_hand(
                env, "cup", side="right")
            self.assertGreater(disabled, 0)
            reinforced = EVAL.reinforce_hand_object_contacts(
                env, side="right", friction=2.0)
            self.assertEqual(
                EVAL.HAND_LINK_PHYSICAL_MASS_KG,
                reinforced["hand_link_mass_kg"])

            EVAL.p.resetBaseVelocity(
                env.task.objects["cup"], [1.0, 0.0, 2.0], [0.0, 0.0, 3.0],
                physicsClientId=env.client)
            self.assertTrue(EVAL.clamp_horizontal_velocity(
                env.client, env.task.objects["cup"]))
            velocity, angular = EVAL.p.getBaseVelocity(
                env.task.objects["cup"], physicsClientId=env.client)
            self.assertAlmostEqual(0.30, float(np.linalg.norm(velocity[:2])),
                                   places=5)
            self.assertAlmostEqual(1.5, float(np.linalg.norm(angular)),
                                   places=5)
            self.assertAlmostEqual(2.0, float(velocity[2]), places=5,
                                   msg="速度保护不能改变竖直重力方向")

            cup = env.task.objects["cup"]
            start, start_orientation = EVAL.body_pose(env.client, cup)
            start = start.copy()
            low, _high = EVAL.aabb(env.client, env.task.objects["table"])
            self.assertGreaterEqual(
                float(start[0]) - 0.05 - float(low[0]), 0.04,
                "杯体沿 x 的整个近端必须有桌面支撑")
            self.assertGreater(
                float(start[0]), float(scene.shoulder[0]) + 0.10,
                "杯子必须留在机器人前方的可达区，不能搬进躯干后方")
            # Test rolling separately from the open-hand pre-grasp volume.
            roll_start = np.array([0.25, -0.06, float(start[2])])
            EVAL.p.resetBasePositionAndOrientation(
                cup, roll_start.tolist(), start_orientation,
                physicsClientId=env.client)
            start = roll_start
            start_orientation = EVAL.body_pose(env.client, cup)[1]
            tilted = EVAL.p.getQuaternionFromEuler([0.0, np.pi / 4.0, 0.0])
            EVAL.p.resetBasePositionAndOrientation(
                cup, [float(start[0]), float(start[1]), 1.22], tilted,
                physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                cup, [0.0, 0.0, 0.0], [0.30, 0.0, 0.0],
                physicsClientId=env.client)
            EVAL.p.changeDynamics(
                cup, -1,
                activationState=(
                    EVAL.p.ACTIVATION_STATE_DISABLE_SLEEPING),
                physicsClientId=env.client)
            for _ in range(480):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            _position, end_orientation = EVAL.body_pose(env.client, cup)
            difference = EVAL.p.getDifferenceQuaternion(
                tilted, end_orientation, physicsClientId=env.client)
            angle = 2.0 * np.arccos(min(
                1.0, abs(float(difference[3]))))
            self.assertGreater(
                float(np.degrees(angle)), 10.0,
                "斜立的杯子必须受重力自然倒下，不能被摩擦锁死")

            EVAL.p.resetBasePositionAndOrientation(
                cup, [float(start[0]), float(start[1]), float(start[2])],
                start_orientation, physicsClientId=env.client)
            EVAL.p.resetBaseVelocity(
                cup, [0.05, 0.0, 0.0], [0.0, 0.0, 1.0],
                physicsClientId=env.client)
            EVAL.p.changeDynamics(
                cup, -1,
                activationState=EVAL.p.ACTIVATION_STATE_WAKE_UP,
                physicsClientId=env.client)
            scene._hold_motors()
            for _ in range(480):
                EVAL.p.stepSimulation(physicsClientId=env.client)
            end = EVAL.body_pose(env.client, cup)[0]
            self.assertLess(float(np.linalg.norm((end - start)[:2])), 0.20,
                            "轻微扰动不应让杯子持续滚出桌面")
        finally:
            env.close()




class TrialRunnerTests(unittest.TestCase):
    """``run_trial`` 对 callable 策略的支持（摄像头档的动作只能边走边算）与离屏取证图。"""

    def _env(self):
        from teleoperation.simulation.environment import SimulationEnv
        data_dir = EVAL.ROOT / "outputs" / "tmp_task_eval"
        env = SimulationEnv(robot_type="h1_2", task_name="pushcube", render=False,
                            record=False, data_dir=str(data_dir))
        env.reset(randomize=False)
        return env

    def test_task_can_succeed_after_recovering_a_dropped_cube(self):
        env = self._env()
        try:
            EVAL.p.setGravity(0, 0, -9.81, physicsClientId=env.client)
            cube = env.task.objects["cube"]
            target = env.task.objects["target"]
            target_position, _ = EVAL.p.getBasePositionAndOrientation(
                target, physicsClientId=env.client)
            EVAL.p.resetBasePositionAndOrientation(
                cube, (2, 0, 0.15), (0, 0, 0, 1), physicsClientId=env.client)
            self.assertIsNone(EVAL.task_object_touching_ground(env))
            recovery_step = 90
            hold_steps = 5

            def recover_cube(step):
                if step == recovery_step:
                    self.assertEqual(EVAL.task_object_touching_ground(env), "cube")
                    EVAL.p.resetBasePositionAndOrientation(
                        cube, target_position, (0, 0, 0, 1), physicsClientId=env.client)
                    EVAL.p.resetBaseVelocity(
                        cube, (0, 0, 0), (0, 0, 0), physicsClientId=env.client)

            result = EVAL.run_trial(env, recover_cube, 120, success_hold_steps=hold_steps)
            self.assertTrue(result["success"])
            self.assertIsNone(result["failure_reason"])
            self.assertEqual(result["dropped_object"], "cube")
            self.assertEqual(result["steps"], recovery_step + hold_steps)
            self.assertFalse(result["wall_limit_hit"])
        finally:
            env.close()

    def test_ball_trial_never_teleports_the_sphere_out_of_penetration(self):
        env = SimpleNamespace(
            task_name="balltrashcan",
            client=0,
            robot_id=1,
            _render=False,
            action_joint_names=[],
            action_joint_indices=[],
            task=SimpleNamespace(
                objects={"ball": 2},
                check_success=lambda: False,
                apply_action=lambda *_args, **_kwargs: None))
        with patch.object(EVAL.p, "stepSimulation"), \
                patch.object(
                    EVAL.p, "resetBasePositionAndOrientation") as reset, \
                patch.object(
                    EVAL, "task_objects_supported",
                    return_value=(True, "")):
            result = EVAL.run_trial(env, None, 3)
        reset.assert_not_called()
        self.assertEqual(
            0, result["sphere_contact_correction_steps"])

    def test_run_trial_accepts_a_callable_policy(self):
        """callable 策略必须与"整段先算好"的数组策略走出同一条轨迹。"""
        env = self._env()
        try:
            actions = np.zeros((120, env.action_dim), dtype=np.float64)
            expected = EVAL.run_trial(env, actions, 120)
        finally:
            env.close()
        env = self._env()
        try:
            seen = []

            def policy(step):
                seen.append(step)
                return actions[min(step, len(actions) - 1)]

            result = EVAL.run_trial(env, policy, 120)
        finally:
            env.close()
        self.assertEqual(len(seen), result["steps"])
        self.assertEqual(result["steps"], expected["steps"])
        self.assertIn("wall_limit_hit", result)
        self.assertFalse(result["wall_limit_hit"])
        self.assertAlmostEqual(result["joint_travel_rad"], expected["joint_travel_rad"],
                               places=3)

    def test_run_trial_stops_when_the_policy_asks(self):
        env = self._env()
        try:
            class Stopping:
                stopped = False

                def __init__(self):
                    self.calls = 0

                def __call__(self, step):
                    self.calls += 1
                    if self.calls >= 10:
                        self.stopped = True
                    return np.zeros(env.action_dim, dtype=np.float64)

            policy = Stopping()
            result = EVAL.run_trial(env, policy, 480)
        finally:
            env.close()
        self.assertTrue(result["wall_limit_hit"], "用户按 q 应当结束 trial")
        self.assertLessEqual(result["steps"], 13, result)

    def test_transient_success_does_not_end_the_trial(self):
        env = self._env()
        try:
            calls = {"count": 0}

            def transient():
                calls["count"] += 1
                return calls["count"] <= 3

            env.task.check_success = transient
            result = EVAL.run_trial(
                env, np.zeros((60, env.action_dim), dtype=np.float64), 60,
                success_hold_steps=10)
        finally:
            env.close()
        self.assertFalse(result["success"], result)
        self.assertLess(result["success_streak_max_steps"], 10, result)

    def test_callable_success_gate_blocks_mouse_only_success(self):
        env = self._env()
        try:
            env.task.check_success = lambda: True

            class Denied:
                stopped = False

                def __call__(self, _step):
                    return np.zeros(env.action_dim, dtype=np.float64)

                def success_allowed(self, _env):
                    return False, "mouse-only completion rejected"

            result = EVAL.run_trial(
                env, Denied(), 30, success_hold_steps=5)
        finally:
            env.close()
        self.assertFalse(result["success"], result)
        self.assertEqual(
            "mouse-only completion rejected",
            result["success_rejected_reason"])

    def test_success_must_hold_for_the_configured_window(self):
        env = self._env()
        try:
            calls = {"count": 0}

            def sustained():
                calls["count"] += 1
                return calls["count"] >= 5

            env.task.check_success = sustained
            result = EVAL.run_trial(
                env, np.zeros((30, env.action_dim), dtype=np.float64), 30,
                success_hold_steps=10)
        finally:
            env.close()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["steps"], 14, result)

    def test_demo_mode_keeps_running_after_success(self):
        env = self._env()
        try:
            env.task.check_success = lambda: True
            result = EVAL.run_trial(
                env, np.zeros((30, env.action_dim), dtype=np.float64), 30,
                success_hold_steps=5, stop_on_success=False)
        finally:
            env.close()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["steps"], 30, result)

    def test_snapshot_writes_a_real_png(self):
        env = self._env()
        try:
            target = EVAL.ROOT / "outputs" / "tmp_task_eval" / "snapshot_test.png"
            self.assertTrue(EVAL.snapshot(env, target), "离屏渲染要能出图")
            self.assertGreater(target.stat().st_size, 1000)
        finally:
            env.close()
        target.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
