"""跑一个编号任务的 VR 版本（和摄像头列共用判据/抓取/报告/图库）。

用法::

    python vr\\run_vr_task.py --task-number 2 --robot g1 --vr-ip 192.168.1.100
    python vr\\run_vr_task.py --task-number 2 --robot g1 --vr-h5 outputs\\tmp_probe\\fake_vr.h5
    python vr\\run_vr_task.py --task-number 2 --robot g1 --vr-ip ... --force

产物目录（和相机列分开，互不覆盖）::

    outputs/paper_eval/vr30_20261207[_<robot>]/vision_NN_<task>.json
    outputs/paper_eval/vr30_20261207[_<robot>]/telemetry_...
    paper_figures/vr_<robot>/task_NN_<task>/{process,final,legacy}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "devtools"))

import run_camera_task  # noqa: E402  (复用同一套归档/图库/索引逻辑)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="跑一个任务的 VR 版本")
    parser.add_argument("--task-number", type=int, required=True,
                        choices=range(1, 31))
    parser.add_argument("--robot", choices=("h1_2", "gr1_t2", "g1"),
                        default="g1")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vr-ip", help="Tracking Streamer 显示的 AVP 地址")
    source.add_argument("--vr-h5", type=Path, help="Vision Pro 录制文件")
    parser.add_argument("--force", action="store_true",
                        help="忽略「前一个任务必须先完成」的顺序检查")
    parser.add_argument("--headless", action="store_true",
                        help="不开 PyBullet 窗口（批量跑更快）")
    args = parser.parse_args(argv)
    try:
        return run_camera_task.run_task(
            args.task_number, force=args.force, robot=args.robot,
            source="vr", vr_ip=args.vr_ip,
            vr_h5=(None if args.vr_h5 is None else str(args.vr_h5)),
            render=not args.headless)
    except (FileExistsError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
