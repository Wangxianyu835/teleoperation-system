"""Vision Pro 一键入口 —— 在 PyCharm 里直接 Run 这个文件就行。

不用设 PYTHONPATH、不用记命令行参数：本文件自己把 ``src`` / ``lib`` 加进 ``sys.path``，
然后给你一个菜单：

    1  连一下 AVP（确认有数据，5 秒）
    2  标定坐标（三个动作，按回车开始，可反复做）
    3  看效果（打开 PyBullet 窗口 + 一屏读数，15 秒）
    4  跑一个任务（写报告 + 图库）
    5  跑 3 台 × 30 个任务（断点续跑）
    6  确认坐标标定文件内容
    9  退出

PyCharm 里需要：Settings → Project → Python Interpreter 选
``E:\\cache\\envs\\teleop-pin\\python.exe``，然后右键本文件 → Run。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "lib"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DEFAULT_IP = "172.20.10.10"
CALIBRATION = ROOT / "outputs" / "vr_calibration" / "axes.json"
MENU = """
==================== Vision Pro 控制台 ====================
  1  连一下 AVP（确认有数据，5 秒）
  2  标定坐标（三个动作，按回车开始）
  3  看效果（开窗口 + 一屏读数，15 秒）
  4  跑一个任务（写报告 + 图库）
  5  跑 3 台 x 30 个任务（可断点续跑）
  6  看坐标标定文件
  9  退出
==========================================================
"""


def _ask(prompt: str, default: str = "") -> str:
    suffix = f"（回车 = {default}）" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default
    return answer or default


def _ask_ip() -> str:
    ip = _ask("AVP 地址（Tracking Streamer 上显示的）", DEFAULT_IP)
    if not ip:
        print("  [错误] 没有地址就什么都做不了。")
    return ip


def _say_step(number: int, text: str) -> None:
    print(f"\n---- {number}. {text} ----")


def do_connect(ip: str) -> None:
    """只验证数据流：连上、有帧、腕有值。"""
    from teleoperation.inputs.visionpro_frames import (
        VisionProFrameSource, is_local_ipv4)

    if not is_local_ipv4(ip):
        print(f"  [错误] 「{ip}」不是合法 IP（形如 {DEFAULT_IP}）")
        return
    try:
        source = VisionProFrameSource(ip=ip, side="right")
    except RuntimeError as error:
        print(f"  [错误] {error}")
        return
    try:
        print("  连接中…")
        frames = 0
        last = None
        for _ in range(60):
            source.next_frame()
            sample = source.wrist_target("right")
            if sample is not None:
                frames += 1
                last = sample
        print(f"  收到 {frames}/60 帧有腕数据")
        if last is not None:
            wrist = [round(float(v), 3) for v in last["wrist"]]
            print(f"  腕位置 = {wrist}   臂长 = {last['arm_m']:.2f} m")
        if frames < 10:
            print("  [提示] 帧太少：在头显上 Stop -> Start 一次再试。")
        else:
            print("  数据正常，可以做第 2 步。")
    finally:
        source.release()


def do_calibrate(ip: str) -> None:
    from vr.calibrate_axes import main as calibrate_main

    code = calibrate_main(["--ip", ip])
    if code == 0:
        print("  标定完成，可以去做第 3 步看效果。")
    else:
        print("  标定没完成，看上面的提示。")


def do_quickcheck(ip: str) -> None:
    from vr.run_vr_quickcheck import main as quickcheck_main

    seconds = _ask("跑多少秒", "15")
    robot = _ask("哪台机器人 (g1/h1_2/gr1_t2)", "g1")
    task = _ask("哪个任务（例 pickcube）", "pickcube")
    quickcheck_main(["--vr-ip", ip, "--task", task, "--robot", robot,
                     "--seconds", seconds])


def do_one_task(ip: str) -> None:
    from vr.run_vr_task import main as task_main

    number = _ask("任务编号 1-30", "1")
    robot = _ask("哪台机器人 (g1/h1_2/gr1_t2)", "g1")
    task_main(["--task-number", number, "--robot", robot, "--vr-ip", ip,
               "--force"])


def do_all_tasks(ip: str) -> None:
    from vr.run_vr_all import main as all_main

    robots = _ask("哪几台（空格分隔）", "g1 h1_2 gr1_t2").split()
    tasks = _ask("哪几个任务（例 1-3 或 1,5,7，回车 = 全部）", "")
    argv = ["--vr-ip", ip, "--robots"] + robots + ["--headless"]
    if tasks:
        argv += ["--tasks", tasks]
    print(f"  开始批量：{' '.join(argv)}")
    all_main(argv)


def do_show_calibration() -> None:
    if not CALIBRATION.is_file():
        print("  还没有标定文件，先做第 2 步。")
        return
    print(CALIBRATION.read_text(encoding="utf-8"))


ACTIONS = {
    "1": ("连一下 AVP", do_connect),
    "2": ("标定坐标", do_calibrate),
    "3": ("看效果", do_quickcheck),
    "4": ("跑一个任务", do_one_task),
    "5": ("跑 3x30 批量", do_all_tasks),
}


def main() -> int:
    print("Vision Pro 控制台（PyCharm 里直接 Run 本文件）")
    print(f"标定文件：{CALIBRATION}"
          f"{'' if CALIBRATION.is_file() else '  （还没有）'}")
    ip = _ask_ip()
    if not ip:
        return 2
    actions = {
        "1": ("连一下 AVP", lambda: do_connect(ip)),
        "2": ("标定坐标", lambda: do_calibrate(ip)),
        "3": ("看效果", lambda: do_quickcheck(ip)),
        "4": ("跑一个任务", lambda: do_one_task(ip)),
        "5": ("跑 3x30 批量", lambda: do_all_tasks(ip)),
        "6": ("看坐标标定文件", do_show_calibration),
    }
    while True:
        print(MENU)
        choice = _ask("选一个数字")
        if choice in ("9", "q", "quit", ""):
            print("退出。")
            return 0
        entry = actions.get(choice)
        if entry is None:
            print("  没有这个选项。")
            continue
        label, function = entry
        _say_step(int(choice), label)
        try:
            function()
        except KeyboardInterrupt:
            print("\n  已中断，回到菜单。")
        except Exception as error:  # noqa: BLE001 - 控制台要给出原因
            print(f"  [失败] {type(error).__name__}: {error}")
            print("  把这段贴在对话里，我按它改。")


if __name__ == "__main__":
    raise SystemExit(main())
