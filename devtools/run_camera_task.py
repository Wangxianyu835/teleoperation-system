"""Run one numbered camera task with shared environment and ordering checks."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from paper_figures import (
    load_manifest,
    prepare_task,
    update_index,
    write_task_note,
)
from task_ffg import add_ffg_arguments, ffg_arguments, validate_ffg_arguments


ROOT = Path(__file__).resolve().parents[1]
DEVTOOLS = ROOT / "devtools"
MANIFEST_PATH = DEVTOOLS / "camera30_manifest.json"
DEFAULT_ROBOT = "gr1_t2"


def _output_root(robot: str, source: str = "camera") -> Path:
    if source == "ffg":
        return ROOT / "outputs" / "paper_eval" / f"ffg30_{robot}"
    stem = "camera30_20261128" if source == "camera" else "vr30_20261207"
    name = stem if robot == "h1_2" else f"{stem}_{robot}"
    return ROOT / "outputs" / "paper_eval" / name


def _figure_root(robot: str, source: str = "camera") -> Path:
    if source == "ffg":
        return _output_root(robot, source) / "figures"
    root = ROOT / "paper_figures"
    if source != "camera":
        return root / (f"vr_{robot}" if robot != "h1_2" else "vr_h1_2")
    return root if robot == "h1_2" else root / robot


def _entry(number: int) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["tasks"]:
        if int(entry["id"]) == int(number):
            return entry
    raise ValueError(f"Task {number} is missing from {MANIFEST_PATH}")


def _marker(entry: dict, state_dir: Path) -> Path:
    return Path(state_dir) / (
        f"task_{int(entry['id']):02d}_{entry['task']}.done")


def _lock_pid(lock_path: Path):
    try:
        for part in Path(lock_path).read_text(encoding="utf-8").split():
            if part.startswith("pid="):
                return int(part[4:])
    except (OSError, ValueError):
        pass
    return None


def _pid_running(pid) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        process = ctypes.windll.kernel32.OpenProcess(
            0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(
                    process, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(process)
    try:
        os.kill(int(pid), 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _open_run_lock(lock_path: Path):
    """Open the runner lock, archiving a lock whose owner process has exited."""
    lock_path = Path(lock_path)
    if lock_path.exists() and not _pid_running(_lock_pid(lock_path)):
        stale = lock_path.with_name(
            f"{lock_path.name}.stale-{datetime.now():%Y%m%d-%H%M%S}")
        try:
            lock_path.replace(stale)
        except FileNotFoundError:
            pass
    return lock_path.open("x", encoding="utf-8")


def _archive_previous_trial(report: Path, telemetry: Path,
                            figure_paths: dict[str, Path],
                            stamp: str) -> list[Path]:
    """Move the previous run out of the canonical output paths."""
    moved = []
    output_legacy = Path(report).parent / "legacy"
    output_legacy.mkdir(parents=True, exist_ok=True)
    for source in (Path(report), Path(telemetry)):
        if not source.exists():
            continue
        target = output_legacy / (
            f"{source.stem}.previous_{stamp}{source.suffix}")
        source.replace(target)
        moved.append(target)

    figure_legacy = Path(figure_paths["legacy"])
    figure_legacy.mkdir(parents=True, exist_ok=True)
    for stage in ("process/start", "process/grasp", "process/lift",
                  "process/release", "final"):
        # 老库（或测试里的固定 fixture）可能还没有 process/lift 这一格。
        directory = figure_paths.get(stage)
        if directory is None:
            continue
        for source in sorted(Path(directory).glob("*.png")):
            target = figure_legacy / (
                f"{source.stem}.previous_{stamp}{source.suffix}")
            source.replace(target)
            moved.append(target)
    return moved


def _worker_python() -> str:
    candidate = Path(r"E:\cache\envs\teleop-pin\python.exe")
    return str(candidate if candidate.exists() else Path(sys.executable))


def _environment(source: str = "camera") -> dict[str, str]:
    env = os.environ.copy()
    if source == "ffg":
        paths = [str(ROOT / path) for path in ("src", "lib", "gloves/src")]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env["PYTHONUTF8"] = "1"
        return env
    env["PYTHONPATH"] = os.pathsep.join((
        str(ROOT / "src"),
        str(ROOT / "lib"),
        r"E:\cache\teleop-pin-path",
        r"E:\python3.11.7\Lib\site-packages",
    ))
    env["PYTHONUTF8"] = "1"
    env["PATH"] = (
        r"E:\cache\envs\teleop-pin;"
        r"E:\cache\envs\teleop-pin\Library\bin;"
        + env.get("PATH", "")
    )
    for key, path in {
        "PIP_CACHE_DIR": r"E:\cache\pip",
        "MPLCONFIGDIR": r"E:\cache\matplotlib",
        "HF_HOME": r"E:\cache\huggingface",
        "TORCH_HOME": r"E:\cache\torch",
        "XDG_CACHE_HOME": r"E:\cache\xdg",
        "TEMP": r"E:\cache\tmp",
        "TMP": r"E:\cache\tmp",
    }.items():
        env[key] = path
    return env


def task_command(entry: dict, *, robot: str, source: str, report: Path,
                 telemetry: Path, figure_paths: dict, vr_ip=None,
                 vr_h5=None, render: bool = True, ffg=None,
                 allow_gui_mouse_picking: bool = False) -> list:
    """拼出 ``task_eval.py`` 的命令行：相机列与 VR 列只差数据源那几个开关。"""
    command = [
        sys.executable if source == "ffg" else _worker_python(),
        str(DEVTOOLS / "task_eval.py"),
        "--task", entry["task"],
        "--robot", robot,
        "--policy", "camera",
        "--side", entry["side"],
        "--trials", "1",
    ]
    if source == "camera":
        command += ["--camera-backend", "dshow"]
    command += [
        "--camera-hand-force", "600",
        "--hand-smoothing", "0.50",
        "--camera-arm-calibrate-mode", "track",
        "--camera-startup-orientation-deg", "15",
        "--camera-grasp-assist", "off" if source == "ffg" else "on",
        "--max-sim-s", "120",
        "--max-wall-s", "300",
    ]
    if source == "ffg":
        for flag, value in ffg.items():
            command.extend([flag, *value] if flag == "--ta-can" else [flag, str(value)])
    if source != "ffg" or allow_gui_mouse_picking:
        command.append("--allow-gui-mouse-picking")
    if render:
        command.append("--render")
        if source == "camera":
            command.append("--preview")
    if source == "vr":
        command += (["--vr-h5", str(vr_h5)] if vr_h5
                    else ["--vr-ip", str(vr_ip)])
    command += [
        "--snapshot-dir", str(figure_paths["final"]),
        "--event-snapshot-dir", str(figure_paths["process"]),
        "--camera-telemetry", str(telemetry),
        "--json", str(report),
    ]
    return command


def run_task(number: int, force: bool = False, robot: str = DEFAULT_ROBOT,
             source: str = "camera", vr_ip: str = None,
             vr_h5: str = None, render: bool = True, ffg=None,
             allow_gui_mouse_picking: bool = False) -> int:
    """跑一个编号任务；``source="vr"`` 时数据采集换成 Apple Vision Pro。

    相机列与 VR 列共用同一套判据、抓取逻辑、报告、图库，只有输入源不同。
    """
    if source == "vr" and not (vr_ip or vr_h5):
        raise ValueError("VR source needs --vr-ip (live) or --vr-h5 (replay)")
    if source == "ffg":
        if ffg is None:
            raise ValueError("FFG source needs serial, calibration and CAN options")
        validate_ffg_arguments(ffg)
    entry = _entry(number)
    out_root = _output_root(robot, source)
    figure_root = _figure_root(robot, source)
    if source == "ffg" and ffg.get("--ffg-physics-substeps") == 2:
        out_root = out_root.with_name(f"{out_root.name}_substeps2")
        figure_root = out_root / "figures"
    state_dir = out_root / "_state"
    out_root.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = prepare_task(entry, figure_root)

    if not force:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for previous in manifest["tasks"]:
            if int(previous["id"]) >= int(entry["id"]):
                continue
            marker = _marker(previous, state_dir)
            if not marker.exists():
                raise RuntimeError(
                    f"Task {previous['id']} ({previous['task']}) must be "
                    f"completed first. Missing: {marker}"
                )

    report = out_root / (
        f"vision_{int(entry['id']):02d}_{entry['task']}.json")
    telemetry = out_root / (
        f"telemetry_{int(entry['id']):02d}_{entry['task']}.jsonl")
    command = task_command(
        entry, robot=robot, source=source, report=report,
        telemetry=telemetry, figure_paths=figure_paths,
        vr_ip=vr_ip, vr_h5=vr_h5, render=render, ffg=ffg,
        allow_gui_mouse_picking=allow_gui_mouse_picking)

    lock_path = state_dir / f"{source}30.lock"
    lock = _open_run_lock(lock_path)
    try:
        lock.write(f"pid={os.getpid()} task={entry['id']}\n")
        lock.flush()
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        archived = _archive_previous_trial(
            report, telemetry, figure_paths, stamp)
        if archived:
            print(f"previous trial archived: {len(archived)} files", flush=True)
        write_task_note(
            entry, "running", report=report, telemetry=telemetry,
            figure_root=figure_root, robot=robot)
        update_index(load_manifest(), figure_root=figure_root, robot=robot)
        print(
            f"=== TASK {int(entry['id']):02d}/30: {entry['task']} | "
            f"robot={robot} | layout_side={entry['side']} | "
            f"control_side={'both' if source == 'ffg' else entry['side']} | "
            f"strategy={entry['strategy']} ===",
            flush=True,
        )
        print(f"report: {report}", flush=True)
        print(f"telemetry: {telemetry}", flush=True)
        print(f"figures: {figure_paths['root']}", flush=True)
        try:
            completed = subprocess.run(
                command, cwd=ROOT, env=_environment(source), check=False)
            if completed.returncode != 0 or not report.exists():
                raise RuntimeError(
                    "Task did not produce a complete report "
                    f"(exit={completed.returncode})")
            payload = json.loads(report.read_text(encoding="utf-8"))
            summary = payload["reports"][0]["summary"]
            status = "success" if summary["successes"] > 0 else "failed"
            marker = _marker(entry, state_dir)
            marker.write_text(
                f"{datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"status={status}\nrobot={robot}\nreport={report}\n",
                encoding="utf-8",
            )
            write_task_note(
                entry, status, report=report, telemetry=telemetry,
                figure_root=figure_root, robot=robot)
            update_index(load_manifest(), figure_root=figure_root, robot=robot)
            print(f"=== TASK {int(entry['id']):02d} COMPLETE: {status} ===",
                  flush=True)
            return 0
        except Exception as error:
            write_task_note(
                entry, "failed", report=report, telemetry=telemetry,
                error=f"{type(error).__name__}: {error}",
                figure_root=figure_root, robot=robot)
            update_index(load_manifest(), figure_root=figure_root, robot=robot)
            raise
    finally:
        lock.close()
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one ordered camera evaluation task")
    parser.add_argument("--task-number", type=int, required=True,
                        choices=range(1, 31))
    parser.add_argument(
        "--robot", choices=("h1_2", "gr1_t2", "g1"),
        default=DEFAULT_ROBOT)
    parser.add_argument(
        "--force", action="store_true",
        help="debug only: ignore completed previous-task markers")
    parser.add_argument(
        "--source", choices=("camera", "vr", "ffg"), default="camera",
        help="camera = MediaPipe；vr = Apple Vision Pro；ffg = FFG + LTA")
    parser.add_argument("--vr-ip", default=None,
                        help="--source vr：Tracking Streamer 显示的 AVP 地址")
    parser.add_argument("--vr-h5", default=None,
                        help="--source vr：用 Vision Pro 录制文件回放")
    parser.add_argument("--allow-gui-mouse-picking", action="store_true",
                        help="允许用鼠标拖动 PyBullet 物体（演示用）")
    add_ffg_arguments(parser)
    args = parser.parse_args(argv)
    ffg = ffg_arguments(args)
    if args.source != "ffg" and any(value is not None for value in ffg.values()):
        parser.error("FFG + LTA options require --source ffg")
    if args.source == "ffg" and (args.vr_ip or args.vr_h5):
        parser.error("--source ffg cannot be combined with VR options")
    try:
        return run_task(args.task_number, force=args.force, robot=args.robot,
                        source=args.source, vr_ip=args.vr_ip, vr_h5=args.vr_h5,
                        ffg=ffg if args.source == "ffg" else None,
                        allow_gui_mouse_picking=args.allow_gui_mouse_picking)
    except (FileExistsError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
