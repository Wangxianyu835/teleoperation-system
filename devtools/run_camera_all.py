"""Camera column batch runner: 3 robots x 30 tasks, one command.

The camera column never had a batch entry (the VR column does: ``vr/run_vr_all.py``), so the
90 cells were driven by hand.  This wraps the already tested
``devtools/run_camera_task.run_task()``, keeps its ordering rule (task N needs N-1 done unless
``--force``), skips cells that already have a report, and prints a summary table.

Usage::

    python devtools\\run_camera_all.py                       # 3 robots x 30 tasks
    python devtools\\run_camera_all.py --robots g1 --tasks 1-3
    python devtools\\run_camera_all.py --robot g1 --headless
    python devtools\\run_camera_all.py --tasks 5 13 --force    # rerun specific cells

Results land in the usual places (not in git):
    outputs/paper_eval/camera30_*_<robot>/vision_NN_<task>.json
    paper_figures/<robot>/task_NN_<task>/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "devtools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import run_camera_task  # noqa: E402  (devtools/ 下的同名模块)
MANIFEST_PATH = run_camera_task.MANIFEST_PATH
_entry = run_camera_task._entry
_output_root = run_camera_task._output_root
run_task = run_camera_task.run_task


def _parse_tasks(text: str) -> list:
    """``"1-3,7"`` -> ``[1, 2, 3, 7]``；空串 -> 全部 30 个。"""
    if not text:
        return list(range(1, 31))
    wanted = []
    for chunk in str(text).replace(" ", ",").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            low, high = chunk.split("-", 1)
            wanted.extend(range(int(low), int(high) + 1))
        else:
            wanted.append(int(chunk))
    return sorted({value for value in wanted if 1 <= value <= 30})


def _cell_success(path: Path):
    """报告里的成功率；没有报告就返回 None。"""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    reports = payload.get("reports") or []
    if not reports:
        return None
    trials = reports[0].get("trials") or []
    if trials:
        return sum(1 for trial in trials if trial.get("success")), len(trials)
    summary = reports[0].get("summary") or {}
    if "success_rate" in summary:
        return None
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run_camera_all")
    parser.add_argument("--robots", nargs="+", default=["h1_2", "gr1_t2", "g1"],
                        choices=("h1_2", "gr1_t2", "g1"))
    parser.add_argument("--tasks", default="",
                        help='任务选择，例如 "1-3,7"；默认全部 30 个')
    parser.add_argument("--force", action="store_true",
                        help="忽略已完成标记（重跑）")
    parser.add_argument("--headless", action="store_true",
                        help="不开 PyBullet 窗口")
    parser.add_argument("--stop-on-fail", action="store_true",
                        help="某格失败就停")
    args = parser.parse_args(argv)

    tasks = _parse_tasks(args.tasks)
    if not MANIFEST_PATH.is_file():
        print(f"[错误] 找不到清单 {MANIFEST_PATH}")
        return 2
    print(f"相机列批量：{len(args.robots)} 台 x {len(tasks)} 个任务 "
          f"= {len(args.robots) * len(tasks)} 格")
    print(f"机器人 {args.robots}；任务 {tasks}；"
          f"{'静默' if args.headless else '开窗口'}")

    results = {}
    for robot in args.robots:
        results[robot] = {}
        for number in tasks:
            entry = _entry(number)
            report = (_output_root(robot, "camera")
                      / f"vision_{int(entry['id']):02d}_{entry['task']}.json")
            print("")
            print(f"===== {robot} / 第 {number} 格 {entry['task']} =====")
            try:
                run_task(number, force=args.force, robot=robot,
                         source="camera", render=not args.headless)
            except Exception as error:  # noqa: BLE001 - 批量要给出原因并继续
                print(f"[跳过] {type(error).__name__}: {error}")
                results[robot][number] = ("error", str(error)[:80])
                if args.stop_on_fail:
                    return 1
                continue
            outcome = _cell_success(report)
            results[robot][number] = ("report", outcome)

    print("")
    print("================ 汇总 ================")
    total_done = 0
    for robot in args.robots:
        cells = results.get(robot, {})
        done = sum(1 for value in cells.values() if value[0] == "report")
        total_done += done
        print(f"{robot:7s} 有报告 {done}/{len(cells)} 格")
        for number in sorted(cells):
            kind, outcome = cells[number]
            entry = _entry(number)
            if kind == "error":
                print(f"   {number:2d} {entry['task']:16s} 失败 {outcome}")
            elif outcome is None:
                print(f"   {number:2d} {entry['task']:16s} 报告存在（未解析到 success）")
            else:
                passed, count = outcome
                flag = "OK " if passed == count else "FAIL"
                print(f"   {number:2d} {entry['task']:16s} {flag} "
                      f"{passed}/{count}")
    print(f"合计有报告 {total_done} 格")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
