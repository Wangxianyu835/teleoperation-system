"""把 3 台机器人 × 30 个任务的 VR 列一次性跑完（可断点续跑）。

用法::

    # 3 台 × 30 个任务（AVP 实时）
    python vr\\run_vr_all.py --vr-ip 192.168.1.100

    # 先跑一台机器的 1-3 号任务试水
    python vr\\run_vr_all.py --vr-ip 192.168.1.100 --robots g1 --tasks 1-3

    # 没有头显：用录制文件把整条流水线走一遍（验证代码逻辑）
    python vr\\run_vr_all.py --vr-h5 outputs\\tmp_probe\\fake_vr.h5 --robots g1 --tasks 1-2

    # 某几个格子要重跑
    python vr\\run_vr_all.py --vr-ip ... --robots g1 --tasks 5,7 --force

设计取舍
--------
* 每个格子调用 ``vr\\run_vr_task.py``（子进程隔离：一场崩了不影响后面的）；
* 已经有 ``.done`` 标记的格子默认跳过 —— 一晚上跑不完也能第二天接着跑；
* 跑完打印一张成功率表 + 失败清单，直接贴进报告。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVTOOLS = ROOT / "devtools"


def _parse_tasks(value: str) -> list[int]:
    """``1-3,7`` → [1, 2, 3, 7]；空 = 1..30。"""
    if not value:
        return list(range(1, 31))
    out: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            out.extend(range(int(low), int(high) + 1))
        else:
            out.append(int(part))
    return sorted({number for number in out if 1 <= number <= 30})


def _output_root(robot: str) -> Path:
    stem = "vr30_20261207"
    name = stem if robot == "h1_2" else f"{stem}_{robot}"
    return ROOT / "outputs" / "paper_eval" / name


def _done_marker(robot: str, task: int) -> Path:
    return _output_root(robot) / "_state" / f"task_{task:02d}_*.done"


def _already_done(robot: str, task: int) -> bool:
    state = _output_root(robot) / "_state"
    if not state.is_dir():
        return False
    return any(state.glob(f"task_{task:02d}_*.done"))


def _environment() -> dict:
    env = dict(os.environ)
    parts = [str(ROOT / "src"), str(ROOT / "lib")]
    for extra in (r"E:\cache\teleop-pin-path", r"E:\python3.11.7\Lib\site-packages"):
        if Path(extra).exists():
            parts.append(extra)
    env["PYTHONPATH"] = os.pathsep.join(parts + [env.get("PYTHONPATH", "")])
    env.setdefault("PYTHONUTF8", "1")
    return env


def _summary(robots) -> None:
    import json

    print("")
    print("================ VR 列汇总 ================")
    for robot in robots:
        root = _output_root(robot)
        reports = sorted(root.glob("vision_*.json")) if root.is_dir() else []
        done = []
        for path in reports:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                summary = payload["reports"][0]["summary"]
            except Exception:
                continue
            done.append((path.name, int(summary["successes"]),
                         summary.get("mean_completion_s")))
        wins = [row for row in done if row[1] > 0]
        print(f"{robot:<7} 已跑 {len(done):2d} 格，成功 {len(wins):2d} 格"
              f"（{100.0 * len(wins) / len(done):5.1f}%）" if done
              else f"{robot:<7} 没有报告")
        for name, successes, mean_s in done:
            mark = "OK  " if successes else "FAIL"
            print(f"   {mark} {name:<34} {mean_s if mean_s is None else round(mean_s, 1)} s")
    print("===========================================")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="3 机器人 × 30 任务的 VR 批量跑")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vr-ip", help="Tracking Streamer 显示的 AVP 地址")
    source.add_argument("--vr-h5", type=Path, help="Vision Pro 录制文件（离线）")
    parser.add_argument("--robots", nargs="+",
                        choices=("h1_2", "gr1_t2", "g1"),
                        default=("h1_2", "gr1_t2", "g1"))
    parser.add_argument("--tasks", default="", help="例如 1-3,7（默认 1-30）")
    parser.add_argument("--force", action="store_true",
                        help="不做顺序检查、也不跳过已完成的格子")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--headless", action="store_true",
                        help="不开 PyBullet 窗口（90 格批量跑更快）")
    args = parser.parse_args(argv)

    tasks = _parse_tasks(args.tasks)
    print(f"[INFO] robots={','.join(args.robots)} tasks={tasks} "
          f"start={datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)
    failures = []
    for robot in args.robots:
        for task in tasks:
            if not args.force and _already_done(robot, task):
                print(f"[SKIP] {robot} task {task:02d} 已完成", flush=True)
                continue
            command = [sys.executable, str(ROOT / "vr" / "run_vr_task.py"),
                       "--task-number", str(task), "--robot", robot]
            if args.vr_h5 is not None:
                command += ["--vr-h5", str(args.vr_h5)]
            else:
                command += ["--vr-ip", str(args.vr_ip)]
            if args.force:
                command.append("--force")
            if args.headless:
                command.append("--headless")
            print("[RUN ] " + " ".join(command), flush=True)
            completed = subprocess.run(command, cwd=ROOT,
                                       env=_environment(), check=False)
            if completed.returncode != 0:
                failures.append((robot, task, completed.returncode))
                print(f"[FAIL] {robot} task {task:02d} exit={completed.returncode}",
                      flush=True)
                if args.stop_on_fail:
                    break
    _summary(args.robots)
    if failures:
        print("[WARN] 失败的格子：" + ", ".join(
            f"{robot}/{task:02d}(exit={code})" for robot, task, code in failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
