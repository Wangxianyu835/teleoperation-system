"""VR 一键体检：AVP（或录制文件）驱动一个任务，开窗口看效果 + 一屏读数。

和 ``devtools/run_arm_quickcheck.py`` 同一用途：**先看效果和关键读数，再谈任务成功率**。
区别只在数据来源 —— 这里用 Apple Vision Pro（``--vr-ip``）或 VR 录制（``--vr-h5``），
摄像头/MediaPipe 那条路一行都不碰。

用法::

    # 实时（AVP 开 Tracking Streamer，记下它显示的地址）
    python vr\\run_vr_quickcheck.py --vr-ip 192.168.1.100

    # 没有头显时用录制回放
    python vr\\run_vr_quickcheck.py --vr-h5 outputs\\tmp_probe\\fake_vr.h5

    # 换任务 / 机器人 / 时长
    python vr\\run_vr_quickcheck.py --vr-ip 192.168.1.100 --task pushcube --robot h1_2 --seconds 20

一屏读数怎么读::

    frames / hand%   —— 采集到多少帧、其中手有效的比例（太低 = 手出视野 / 头显抖动）
    wrist res        —— 腕目标与仿真实腕的残差（几十 mm 正常，>150 mm 说明够不着或标定没完成）
    joint travel     —— 这一场手臂关节走了多少弧度（≈0 = 手臂根本没动，先查数据流）
    grasp            —— 抓取焊接次数（0 = 没夹住/没焊上）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVTOOLS = ROOT / "devtools"


def _python() -> str:
    return sys.executable or os.environ.get("PYTHON", "python")


def _environment() -> dict:
    env = dict(os.environ)
    parts = [str(ROOT / "src"), str(ROOT / "lib")]
    for extra in (r"E:\cache\teleop-pin-path", r"E:\python3.11.7\Lib\site-packages"):
        if Path(extra).exists():
            parts.append(extra)
    env["PYTHONPATH"] = os.pathsep.join(parts + [env.get("PYTHONPATH", "")])
    env.setdefault("PYTHONUTF8", "1")
    return env


def _digest(report_path: Path) -> None:
    if not report_path.is_file():
        print("[FAIL] 没有产出报告：先看上面的日志（连不上 / 手没检到）")
        return
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    trial = payload["reports"][0]["trials"][0]
    camera = trial.get("camera") or {}
    frames = int(camera.get("frames") or 0)
    valid = int(camera.get("hand_valid_frames") or 0)
    ratio = 100.0 * valid / frames if frames else 0.0
    indent = "  "
    print("")
    print("================ VR 体检 ================")
    print(f"{indent}frames          : {frames}")
    print(f"{indent}hand%           : {ratio:5.1f} %  ({valid}/{frames})")
    print(f"{indent}tracking        : {camera.get('tracking_started')}")
    print(f"{indent}wrist res       : {camera.get('last_arm_error_mm')} mm")
    print(f"{indent}IK residual     : {camera.get('solution_residual_mm')} mm")
    print(f"{indent}joint travel    : {trial.get('joint_travel_rad')} rad")
    print(f"{indent}grasp attaches  : {camera.get('grasp_attach_count')}")
    print(f"{indent}success         : {trial.get('success')} "
          f"({trial.get('completion_time_s') or trial.get('sim_time_s')} s)")
    print("=========================================")
    if frames and ratio < 30.0:
        print("[提示] 手有效率偏低：确认手在头显视野内、Tracking Streamer 的 Start 还亮着")
    if float(trial.get("joint_travel_rad") or 0.0) < 0.05:
        print("[提示] joint travel ≈ 0：手臂没动，先查数据流（wrist/forearm 是否为空）")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VR 一键体检（AVP / 录制回放）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vr-ip", help="Tracking Streamer 显示的 AVP 地址")
    source.add_argument("--vr-h5", type=Path, help="Vision Pro 录制文件（离线回放）")
    parser.add_argument("--task", default="pickcube")
    parser.add_argument("--robot", default="g1", choices=("h1_2", "gr1_t2", "g1"))
    parser.add_argument("--side", default="right",
                        choices=("left", "right", "both"))
    parser.add_argument("--seconds", type=float, default=15.0,
                        help="跑多少仿真秒（默认 15）")
    parser.add_argument("--no-window", action="store_true",
                        help="不开 PyBullet 窗口（只看读数）")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    report = args.report or (ROOT / "outputs" / "vr_quickcheck" /
                             f"vr_check_{args.task}_{datetime.now():%Y%m%d_%H%M%S}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _python(), str(DEVTOOLS / "task_eval.py"),
        "--task", args.task, "--robot", args.robot,
        "--policy", "camera", "--side", args.side,
        "--trials", "1", "--max-sim-s", str(args.seconds),
        "--camera-hand-force", "600", "--hand-smoothing", "0.50",
        "--camera-arm-calibrate-mode", "track",
        "--camera-startup-orientation-deg", "15",
        "--camera-grasp-assist", "on",
        "--json", str(report),
    ]
    if args.vr_h5 is not None:
        if not args.vr_h5.is_file():
            print(f"[ERROR] 录制文件不存在: {args.vr_h5}", file=sys.stderr)
            return 2
        command += ["--vr-h5", str(args.vr_h5)]
    else:
        command += ["--vr-ip", str(args.vr_ip)]
    if not args.no_window:
        command += ["--render"]
    print("[INFO] " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, env=_environment(), check=False)
    _digest(report)
    # 退出码口径：0 = 有数据流（任务是否成功另看 digest）
    return 0 if report.is_file() else 1


if __name__ == "__main__":
    raise SystemExit(main())
