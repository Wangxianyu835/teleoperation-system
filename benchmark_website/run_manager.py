"""Subprocess-backed experiment runner for the local benchmark website."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import catalog
from runtime_config import PROJECT_ROOT, RUNS_ROOT, RuntimeConfig


class RunManagerError(ValueError):
    pass


class RunBusyError(RuntimeError):
    pass


class RunManager:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._processes: dict[str, subprocess.Popen] = {}
        self._active_id: str | None = None
        RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_existing(self) -> None:
        for request_path in sorted(RUNS_ROOT.glob("*/request.json"), reverse=True):
            run_id = request_path.parent.name
            try:
                request = json.loads(request_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            result_path = request_path.parent / "result.json"
            public_path = request_path.parent / "public_result.json"
            state = "interrupted"
            result = None
            if public_path.is_file():
                state = "completed"
                try:
                    payload = json.loads(public_path.read_text(encoding="utf-8"))
                    result = payload.get("summary")
                    if not isinstance(result, dict):
                        raise ValueError("Public result has no summary")
                except (OSError, ValueError):
                    state = "failed"
            elif result_path.is_file():
                state = "completed"
                try:
                    result = self._summarize_result(
                        json.loads(result_path.read_text(encoding="utf-8"))
                    )
                except (OSError, ValueError):
                    state = "failed"
            self._jobs[run_id] = {
                "id": run_id,
                "status": state,
                "stage": "已结束",
                "created_at": request.get("created_at"),
                "started_at": request.get("started_at"),
                "finished_at": request.get("finished_at"),
                "request": request,
                "result": result,
                "error": None if state == "completed" else "服务重启前的运行未正常结束",
                "log_tail": [],
                "run_dir": str(request_path.parent),
                "cancel_requested": False,
            }

    @staticmethod
    def _clean_text(value: Any, name: str, *, max_length: int = 256) -> str:
        if not isinstance(value, str):
            raise RunManagerError(f"{name} must be a string")
        value = value.strip()
        if not value or len(value) > max_length:
            raise RunManagerError(f"{name} is empty or too long")
        return value

    @staticmethod
    def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
        if isinstance(value, bool):
            raise RunManagerError(f"{name} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise RunManagerError(f"{name} must be numeric") from error
        if not minimum <= number <= maximum:
            raise RunManagerError(f"{name} must be between {minimum} and {maximum}")
        return number

    def _validated_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise RunManagerError("Run request must be a JSON object")
        mode = self._clean_text(payload.get("input_mode"), "input_mode", max_length=32)
        if mode not in {"mediapipe", "visionpro", "ffg"}:
            raise RunManagerError("Unknown input_mode")
        source = self._clean_text(payload.get("source"), "source", max_length=16)
        if source not in {"live", "recording"}:
            raise RunManagerError("source must be live or recording")
        robot = self._clean_text(payload.get("robot"), "robot", max_length=32)
        if robot not in {item["id"] for item in catalog.load_robots()}:
            raise RunManagerError("Unknown robot")
        task = self._clean_text(payload.get("task"), "task", max_length=64)
        task_ids = {item["slug"] for item in catalog.load_tasks()}
        if task not in task_ids:
            raise RunManagerError("Unknown task")
        visualize = payload.get("visualize", True)
        if not isinstance(visualize, bool):
            raise RunManagerError("visualize must be a boolean")
        request = {
            "input_mode": mode,
            "source": source,
            "robot": robot,
            "task": task,
            "side": payload.get("side", "both"),
            "max_sim_s": self._number(payload.get("max_sim_s", 60), "max_sim_s", 1, 300),
            "success_hold_ms": self._number(
                payload.get("success_hold_ms", 500),
                "success_hold_ms",
                0,
                2000,
            ),
            "visualize": visualize,
            "recording_id": payload.get("recording_id"),
            "camera_index": payload.get("camera_index", 0),
            "vr_ip": payload.get("vr_ip"),
            "ffg_left_port": payload.get("ffg_left_port"),
            "ffg_right_port": payload.get("ffg_right_port"),
            "ffg_left_recording_id": payload.get("ffg_left_recording_id"),
            "ffg_right_recording_id": payload.get("ffg_right_recording_id"),
            "ffg_left_calibration_id": payload.get("ffg_left_calibration_id"),
            "ffg_right_calibration_id": payload.get("ffg_right_calibration_id"),
            "ffg_left_mapping_id": payload.get("ffg_left_mapping_id"),
            "ffg_right_mapping_id": payload.get("ffg_right_mapping_id"),
            "ta_mode": payload.get("ta_mode", "off"),
            "ta_can_interface": payload.get("ta_can_interface"),
            "ta_can_channel": payload.get("ta_can_channel"),
            "ta_replay_id": payload.get("ta_replay_id"),
            "ta_map_id": payload.get("ta_map_id"),
        }
        if request["side"] not in {"left", "right", "both"}:
            raise RunManagerError("side must be left, right or both")
        if mode == "visionpro":
            if source == "recording":
                request["recording_id"] = self._clean_text(
                    request.get("recording_id"), "recording_id"
                )
            else:
                request["vr_ip"] = self._clean_text(request.get("vr_ip"), "vr_ip", max_length=80)
        elif mode == "mediapipe":
            if source == "recording":
                request["recording_id"] = self._clean_text(
                    request.get("recording_id"), "recording_id"
                )
            else:
                request["camera_index"] = int(
                    self._number(request.get("camera_index", 0), "camera_index", 0, 16)
                )
        elif mode == "ffg":
            if source == "recording":
                left = request.get("ffg_left_recording_id")
                right = request.get("ffg_right_recording_id")
                if not left and not right:
                    raise RunManagerError("Select at least one FFG recording")
                for key in ("ffg_left_recording_id", "ffg_right_recording_id"):
                    if request.get(key):
                        self._clean_text(request[key], key)
                if left and not request.get("ffg_left_calibration_id"):
                    raise RunManagerError("A left FFG calibration is required")
                if right and not request.get("ffg_right_calibration_id"):
                    raise RunManagerError("A right FFG calibration is required")
            else:
                if not request.get("ffg_left_port") and not request.get("ffg_right_port"):
                    raise RunManagerError("Provide at least one FFG serial port")
                for key in ("ffg_left_port", "ffg_right_port"):
                    if request.get(key):
                        request[key] = self._clean_text(request[key], key, max_length=32)
                if request.get("ffg_left_port") and not request.get(
                    "ffg_left_calibration_id"
                ):
                    raise RunManagerError("A left FFG calibration is required")
                if request.get("ffg_right_port") and not request.get(
                    "ffg_right_calibration_id"
                ):
                    raise RunManagerError("A right FFG calibration is required")
            for side in ("left", "right"):
                calibration_key = f"ffg_{side}_calibration_id"
                mapping_key = f"ffg_{side}_mapping_id"
                if request.get(calibration_key):
                    request[calibration_key] = self._clean_text(
                        request[calibration_key], calibration_key
                    )
                if request.get(mapping_key):
                    request[mapping_key] = self._clean_text(request[mapping_key], mapping_key)
            if request["ta_mode"] not in {"off", "live", "recording"}:
                raise RunManagerError("ta_mode must be off, live or recording")
            if request["ta_mode"] == "live":
                request["ta_can_interface"] = self._clean_text(
                    request.get("ta_can_interface"), "ta_can_interface", max_length=32
                )
                request["ta_can_channel"] = self._clean_text(
                    request.get("ta_can_channel"), "ta_can_channel", max_length=32
                )
                request["ta_map_id"] = self._clean_text(
                    request.get("ta_map_id"), "ta_map_id"
                )
            elif request["ta_mode"] == "recording":
                request["ta_replay_id"] = self._clean_text(
                    request.get("ta_replay_id"), "ta_replay_id"
                )
                request["ta_map_id"] = self._clean_text(
                    request.get("ta_map_id"), "ta_map_id"
                )
        return request

    def _resolve(self, mode: str, item_id: str | None) -> Path | None:
        return catalog.resolve_catalog_paths(self.config, mode, item_id)

    def _build_command(self, request: dict[str, Any], run_dir: Path) -> list[str]:
        result_path = run_dir / "result.json"
        command = [
            str(self.config.teleop_python),
            str(PROJECT_ROOT / "devtools" / "task_eval.py"),
            "--robot",
            request["robot"],
            "--task",
            request["task"],
            "--trials",
            "1",
            "--side",
            request["side"],
            "--max-sim-s",
            str(request["max_sim_s"]),
            "--success-hold-ms",
            str(request["success_hold_ms"]),
            "--json",
            str(result_path),
        ]
        mode = request["input_mode"]
        if request.get("visualize", True):
            command.append("--render")
        if mode in {"mediapipe", "visionpro"}:
            hand_backend = (
                "dex"
                if catalog.capabilities(self.config)["checks"].get("pinocchio")
                else "geometric"
            )
            command.extend(["--policy", "camera", "--hand-backend", hand_backend])
            if mode == "visionpro":
                if request["source"] == "recording":
                    recording = self._resolve("visionpro", request["recording_id"])
                    command.extend(["--vr-h5", str(recording)])
                else:
                    command.extend(["--vr-ip", request["vr_ip"]])
            elif request["source"] == "recording":
                recording = self._resolve("mediapipe", request["recording_id"])
                command.extend(["--camera-input-npz", str(recording)])
            else:
                command.extend(["--camera-index", str(request["camera_index"])])
                if request.get("visualize", True):
                    command.append("--preview")
        else:
            command.extend(["--policy", "ffg", "--ffg-source", request["source"]])
            if request["source"] == "recording":
                for key, flag in (
                    ("ffg_left_recording_id", "--ffg-left-h5"),
                    ("ffg_right_recording_id", "--ffg-right-h5"),
                ):
                    item_id = request.get(key)
                    if item_id:
                        command.extend([flag, str(self._resolve("ffg", item_id))])
            else:
                if request.get("ffg_left_port"):
                    command.extend(["--ffg-left-port", request["ffg_left_port"]])
                if request.get("ffg_right_port"):
                    command.extend(["--ffg-right-port", request["ffg_right_port"]])
            for side in ("left", "right"):
                for key, flag in (
                    (f"ffg_{side}_calibration_id", f"--ffg-{side}-calibration"),
                    (f"ffg_{side}_mapping_id", f"--ffg-{side}-map"),
                ):
                    item_id = request.get(key)
                    if item_id:
                        command.extend([flag, str(self._resolve("ffg", item_id))])
            ta_mode = request["ta_mode"]
            if ta_mode == "live":
                command.extend(
                    [
                        "--ta-can",
                        request["ta_can_interface"],
                        request["ta_can_channel"],
                    ]
                )
            elif ta_mode == "recording":
                command.extend(
                    ["--ta-replay", str(self._resolve("ffg", request["ta_replay_id"]))]
                )
            if ta_mode != "off":
                command.extend(["--ta-map", str(self._resolve("ffg", request["ta_map_id"]))])
        return command

    @staticmethod
    def _summarize_result(payload: dict[str, Any]) -> dict[str, Any]:
        reports = payload.get("reports", [])
        if not reports:
            raise ValueError("Result does not contain trial reports")
        report = reports[0]
        summary = report.get("summary", {})
        trials = report.get("trials", [])
        first = trials[0] if trials else {}
        return {
            "success": bool(first.get("success")),
            "successes": int(summary.get("successes", 0)),
            "trials": int(summary.get("trials", 0)),
            "success_rate": float(summary.get("success_rate", 0.0)),
            "completion_time_s": first.get("completion_time_s"),
            "sim_time_s": first.get("sim_time_s"),
            "wall_s": first.get("wall_s"),
            "failure_reason": first.get("success_rejected_reason"),
            "policy": report.get("meta", {}).get("policy"),
            "result_path": "result.json",
        }

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = self._validated_request(payload)
        with self._lock:
            if self._active_id:
                active = self._jobs.get(self._active_id)
                if active and active["status"] in {"queued", "running", "cancelling"}:
                    raise RunBusyError("Another experiment is running")
            run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
            run_dir = RUNS_ROOT / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            created = time.time()
            request.update({"created_at": created, "started_at": None, "finished_at": None})
            (run_dir / "request.json").write_text(
                json.dumps(request, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._jobs[run_id] = {
                "id": run_id,
                "status": "queued",
                "stage": "等待启动",
                "created_at": created,
                "started_at": None,
                "finished_at": None,
                "request": request,
                "result": None,
                "error": None,
                "log_tail": [],
                "run_dir": str(run_dir),
                "cancel_requested": False,
            }
            self._active_id = run_id
            thread = threading.Thread(
                target=self._execute,
                args=(run_id, request, run_dir),
                name=f"benchmark-run-{run_id}",
                daemon=True,
            )
            thread.start()
            return self.get(run_id)

    def _execute(self, run_id: str, request: dict[str, Any], run_dir: Path) -> None:
        log_path = run_dir / "run.log"
        try:
            command = self._build_command(request, run_dir)
            (run_dir / "command.json").write_text(
                json.dumps(command, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NO_WINDOW
            with self._lock:
                job = self._jobs[run_id]
                job.update(
                    status="running",
                    stage="启动仿真与输入链路",
                    started_at=time.time(),
                )
            started = time.time()
            with log_path.open("w", encoding="utf-8", errors="replace") as log:
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    env=self.config.child_environment(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=flags,
                )
                with self._lock:
                    self._processes[run_id] = process
                    self._jobs[run_id]["stage"] = "运行中"
                assert process.stdout is not None
                tail: deque[str] = deque(maxlen=120)
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    tail.append(line.rstrip())
                    with self._lock:
                        self._jobs[run_id]["log_tail"] = list(tail)
                        self._jobs[run_id]["elapsed_s"] = round(
                            time.time() - started, 1
                        )
                code = process.wait()
            result_path = run_dir / "result.json"
            if code == 0 and result_path.is_file():
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                summary = self._summarize_result(payload)
                public = {
                    "run_id": run_id,
                    "request": request,
                    "summary": summary,
                    "generated_at": time.time(),
                }
                (run_dir / "public_result.json").write_text(
                    json.dumps(public, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                with self._lock:
                    self._jobs[run_id].update(
                        status="completed",
                        stage="评测完成",
                        result=summary,
                        finished_at=time.time(),
                    )
            else:
                error = f"Runner exited with code {code}"
                if result_path.is_file():
                    try:
                        payload = json.loads(result_path.read_text(encoding="utf-8"))
                        if payload.get("reports"):
                            summary = self._summarize_result(payload)
                            public = {
                                "run_id": run_id,
                                "request": request,
                                "summary": summary,
                                "generated_at": time.time(),
                            }
                            (run_dir / "public_result.json").write_text(
                                json.dumps(public, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                            with self._lock:
                                self._jobs[run_id].update(
                                    status="completed",
                                    stage="评测完成（试次失败）",
                                    result=summary,
                                    finished_at=time.time(),
                                )
                            return
                    except (OSError, ValueError):
                        pass
                with self._lock:
                    self._jobs[run_id].update(
                        status="failed",
                        stage="运行失败",
                        error=error,
                        finished_at=time.time(),
                    )
        except Exception as error:  # noqa: BLE001 - surfaced through the run API
            with self._lock:
                self._jobs[run_id].update(
                    status="failed",
                    stage="运行失败",
                    error=f"{type(error).__name__}: {error}",
                    finished_at=time.time(),
                )
        finally:
            with self._lock:
                self._processes.pop(run_id, None)
                if self._active_id == run_id:
                    self._active_id = None
                if self._jobs[run_id].get("cancel_requested") and self._jobs[run_id][
                    "status"
                ] not in {"completed", "failed"}:
                    self._jobs[run_id].update(status="cancelled", stage="已取消")

    def cancel(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise KeyError(run_id)
            process = self._processes.get(run_id)
            if process is None or job["status"] not in {"queued", "running"}:
                raise RunManagerError("Run is not active")
            job["cancel_requested"] = True
            job["status"] = "cancelling"
            job["stage"] = "正在停止"
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        with self._lock:
            self._jobs[run_id].update(
                status="cancelled",
                stage="已取消",
                finished_at=time.time(),
            )
        return self.get(run_id)

    def get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise KeyError(run_id)
            public = dict(job)
            public["log_tail"] = list(job.get("log_tail", []))
            public["result_url"] = f"/runs/{run_id}/public_result.json"
            public["log_url"] = f"/runs/{run_id}/run.log"
            return public

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda job: job.get("created_at") or 0,
                reverse=True,
            )
            result = []
            for job in jobs[:30]:
                summary = {
                    key: job.get(key)
                    for key in (
                        "id",
                        "status",
                        "stage",
                        "created_at",
                        "started_at",
                        "finished_at",
                        "error",
                    )
                }
                summary["request"] = job.get("request")
                summary["result"] = job.get("result")
                result.append(summary)
            return result
