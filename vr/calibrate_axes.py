"""用三个已知动作标定「AVP 坐标 → 机器人坐标」的旋转，一次 1 分钟。

为什么需要（2026-12-07 现场）：AVP 的关节数据到底哪个轴朝上、哪个轴朝前，只有实际戴着
才能确定；我按文档猜过两轮（Y 前 / Z 上 / X 取反），结果「小臂上下反、手腕不转、抬太高
就抽搐」。这台机器上的真实映射用一个 3×3 旋转矩阵就能表达 —— 那就**量出来**，不再猜。

用法::

    python vr\\calibrate_axes.py --ip 172.20.10.10

流程（跟着提示做，每个姿势保持约 2 秒）：

    ① 手臂伸直朝前（手掌朝下）
    ② 把手抬到肩高以上（屈肘 90°，小臂向上）
    ③ 手臂向右侧平举

产物 ``outputs/vr_calibration/axes.json``：``{"matrix": 3x3, "operator_arm_m": ...}``。
之后 ``VisionProFrameSource`` 会自动用它（``VR_AXIS_MODE`` 显式设置时优先用 env）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "outputs" / "vr_calibration" / "axes.json"
#: MediaPipe pose 系里的目标方向：前 = -Z、上 = +Y、右 = -X（佩戴者右手 = 画面左）。
TARGET = {
    "forward": np.array([0.0, 0.0, -1.0]),
    "up": np.array([0.0, 1.0, 0.0]),
    "right": np.array([-1.0, 0.0, 0.0]),
}


def _unit(vector, fallback):
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1e-6:
        return np.asarray(fallback, dtype=np.float64)
    return value / norm


def _orthonormal(forward, up_hint, right_hint):
    forward = _unit(forward, TARGET["forward"])
    up = np.asarray(up_hint, dtype=np.float64)
    up = up - forward * float(np.dot(up, forward))
    if float(np.linalg.norm(up)) < 1e-6:
        up = np.cross(forward, np.asarray(right_hint, dtype=np.float64))
    up = _unit(up, TARGET["up"])
    right = np.cross(forward, up)
    right = _unit(right, TARGET["right"])
    up = np.cross(right, forward)
    return forward, _unit(up, TARGET["up"]), right


def solve_matrix(forward_avp, up_avp, right_avp) -> np.ndarray:
    """AVP 里的三个方向 → 目标三个方向，求 3×3 旋转（列向量口径）。"""
    forward, up, right = _orthonormal(forward_avp, up_avp, right_avp)
    source = np.stack([forward, up, right], axis=1)
    target = np.stack([TARGET["forward"], TARGET["up"], TARGET["right"]], axis=1)
    return target @ source.T


def _record(source, seconds: float, label: str) -> np.ndarray:
    """采集一段时间里「腕相对头」的平均向量。"""
    print(f"  {label} ... 保持不动 {seconds:.1f} s", flush=True)
    deadline = time.monotonic() + seconds
    samples = []
    give_up = time.monotonic() + max(8.0, seconds * 4.0)
    while time.monotonic() < deadline:
        if not samples and time.monotonic() > give_up:
            break
        observation = source._input.next_observation()
        if observation is None:
            time.sleep(0.01)
            continue
        wrists = getattr(observation, "wrists", None) or {}
        wrist = wrists.get("right")
        head = None
        metadata = getattr(observation, "metadata", None) or {}
        matrix = metadata.get("head_transform")
        if matrix is not None:
            head = np.asarray(matrix, dtype=np.float64)[:3, 3]
        if wrist is None or getattr(wrist, "position", None) is None or head is None:
            time.sleep(0.01)
            continue
        samples.append(np.asarray(wrist.position, dtype=np.float64) - head)
    if not samples:
        raise RuntimeError(
            f"{label}: 8 秒内没有收到腕/头数据。连上了但没帧 —— 在头显上把 "
            "Tracking Streamer 停止后重新 Start，再立刻重跑本命令。")
    values = np.asarray(samples, dtype=np.float64)
    print(f"  {label}: {len(samples)} 帧，均值 {np.round(values.mean(axis=0), 3).tolist()}",
          flush=True)
    return values.mean(axis=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="calibrate_axes")
    parser.add_argument("--ip", required=True, help="Tracking Streamer 显示的 AVP 地址")
    parser.add_argument("--seconds", type=float, default=2.0,
                        help="每个姿势采集多久（默认 2 s）")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from teleoperation.inputs.visionpro import VisionProInput
    from teleoperation.inputs.visionpro_frames import _build_streamer, is_local_ipv4

    if not is_local_ipv4(args.ip):
        print(f"[ERROR] 「{args.ip}」不是合法 IP（形如 172.20.10.10）", flush=True)
        return 2
    try:
        streamer = _build_streamer(args.ip, float(
            __import__("os").environ.get("VR_CONNECT_TIMEOUT_S", "20")))
    except RuntimeError as error:
        print(f"[ERROR] {error}", flush=True)
        return 2
    source = VisionProInput(ip=args.ip, side="right", streamer=streamer)
    print("标定开始：只做三个动作，每个保持 2 秒左右。", flush=True)
    try:
        forward = _record(source, args.seconds, "① 手臂伸直朝前")
        up = _record(source, args.seconds, "② 抬手到肩高以上（屈肘 90°）")
        right = _record(source, args.seconds, "③ 手臂向右侧平举")
    except RuntimeError as error:
        print(f"[ERROR] {error}", flush=True)
        close = getattr(source, "close", None)
        if callable(close):
            close()
        return 2
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()

    matrix = solve_matrix(forward, up - forward, right - forward)
    arm = float(np.linalg.norm(forward)) * 2.0      # 粗略：伸直手臂长度 ≈ 2×腕到头
    payload = {
        "matrix": [[float(value) for value in row] for row in matrix],
        "operator_arm_m": round(max(0.35, min(0.90, arm)), 3),
        "sample_forward": [float(value) for value in forward],
        "sample_up": [float(value) for value in up],
        "sample_right": [float(value) for value in right],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("")
    print(f"已写入 {args.output}")
    print("matrix =", np.round(matrix, 3).tolist())
    print("现在重跑 vr\\start.ps1 -Ip <IP>，坐标会按这份标定走。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
