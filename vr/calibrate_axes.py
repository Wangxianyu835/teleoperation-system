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


class _Canvas:
    """pybullet GUI 画布：把「头 / 肩 / 腕」画出来，标定过程能看见数据在动。"""

    def __init__(self, enabled: bool = True):
        self.p = None
        if not enabled:
            return
        import pybullet as p

        self.p = p
        self.cid = p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=self.cid)
        p.resetDebugVisualizerCamera(
            2.0, 45, -15, [0.0, 1.3, 0.0], physicsClientId=self.cid)
        self._ids = []

    @property
    def alive(self) -> bool:
        if self.p is None:
            return True
        return bool(self.p.isConnected(self.cid))

    def draw(self, head, shoulder, wrist, text_value: str) -> None:
        if self.p is None:
            return
        p = self.p
        for item in self._ids:
            try:
                p.removeUserDebugItem(item, physicsClientId=self.cid)
            except Exception:
                pass
        self._ids = []
        points = []
        if head is not None:
            points.append(("head", np.asarray(head, dtype=float), [0.2, 0.6, 1.0]))
        if shoulder is not None:
            points.append(("shoulder", np.asarray(shoulder, dtype=float),
                           [0.9, 0.8, 0.2]))
        if wrist is not None:
            points.append(("wrist", np.asarray(wrist, dtype=float), [0.2, 0.9, 0.3]))
        for _name, point, color in points:
            self._ids.append(p.addUserDebugLine(
                point + [0, 0, 0], point + [0, 0.01, 0], color,
                lineWidth=8, physicsClientId=self.cid))
        if shoulder is not None and wrist is not None:
            self._ids.append(p.addUserDebugLine(
                shoulder, wrist, [0.85, 0.85, 0.85],
                lineWidth=3, physicsClientId=self.cid))
        if head is not None:
            self._ids.append(p.addUserDebugText(
                text_value, np.asarray(head, dtype=float) + [0.0, 0.12, 0.0],
                textColorRGB=[1, 1, 1], textSize=1.4, physicsClientId=self.cid))
        p.stepSimulation(physicsClientId=self.cid)

    def close(self) -> None:
        if self.p is not None:
            try:
                self.p.disconnect(self.cid)
            except Exception:
                pass
            self.p = None


def _wait_enter(prompt: str, enabled: bool) -> None:
    if not enabled:
        return
    try:
        input(prompt)
    except EOFError:
        pass


def _countdown(seconds: int = 3) -> None:
    for value in range(seconds, 0, -1):
        print(f"     {value} ...", flush=True)
        time.sleep(1.0)


def _record(source, seconds: float, label: str) -> np.ndarray:
    """采集一段时间里「腕 - 肩」的平均向量（三个姿势各给一个方向）。"""
    print(f"  {label} ... 保持不动 {seconds:.1f} s", flush=True)
    deadline = time.monotonic() + seconds
    samples = []
    give_up = time.monotonic() + max(8.0, seconds * 4.0)
    while time.monotonic() < deadline:
        if not samples and time.monotonic() > give_up:
            break
        source.next_frame()
        sample = source.wrist_target("right")
        remaining = max(0.0, deadline - time.monotonic())
        if sample is not None:
            wrist = np.asarray(sample["wrist"], dtype=np.float64)
            shoulder = np.asarray(sample["shoulder"], dtype=np.float64)
            head = shoulder - np.array([0.0, 0.23, 0.0])
            if _CANVAS is not None:
                _CANVAS.draw(head, shoulder, wrist,
                             "%s  %.1fs" % (label, remaining))
            offset = wrist - shoulder
            if np.isfinite(offset).all() and float(np.linalg.norm(offset)) >= 0.02:
                samples.append(offset)
        time.sleep(0.01)
    if not samples:
        raise RuntimeError(
            f"{label}: 8 秒内没有收到腕/头数据。连上了但没帧 —— 在头显上把 "
            "Tracking Streamer 停止后重新 Start，再立刻重跑本命令。")
    values = np.asarray(samples, dtype=np.float64)
    print(f"  {label}: {len(samples)} 帧，均值 {np.round(values.mean(axis=0), 3).tolist()}",
          flush=True)
    return values.mean(axis=0)


_CANVAS = None


def main(argv=None) -> int:
    global _CANVAS
    parser = argparse.ArgumentParser(prog="calibrate_axes")
    parser.add_argument("--ip", required=True, help="Tracking Streamer 显示的 AVP 地址")
    parser.add_argument("--seconds", type=float, default=2.0,
                        help="每个姿势采集多久（默认 2 s）")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    parser.add_argument("--no-window", action="store_true",
                        help="不开 pybullet 窗口（只看终端）")
    parser.add_argument("--no-input", action="store_true",
                        help="不等回车、不倒数（脚本化用）")
    args = parser.parse_args(argv)

    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from teleoperation.inputs.visionpro_frames import (
        VisionProFrameSource, is_local_ipv4)

    if not is_local_ipv4(args.ip):
        print(f"[ERROR] 「{args.ip}」不是合法 IP（形如 172.20.10.10）", flush=True)
        return 2
    try:
        source = VisionProFrameSource(ip=args.ip, side="right")
    except RuntimeError as error:
        print(f"[ERROR] {error}", flush=True)
        return 2
    _CANVAS = _Canvas(enabled=not args.no_window)
    print("窗口里：蓝=头、黄=肩、绿=腕；标题会显示当前姿势和剩余秒数。", flush=True)
    print("标定开始：只做三个动作，每个保持 2 秒左右。", flush=True)
    interactive = not args.no_input
    poses = [
        ("① 手臂伸直朝前", "右手向前平伸，手掌朝下"),
        ("② 抬手到肩高以上（屈肘 90°）", "手保持在肩前，把小臂往上抬成 90 度"),
        ("③ 手臂向右侧平举", "手臂向右侧打开，掌心朝下"),
    ]
    vectors = []
    try:
        for index, (label, hint) in enumerate(poses):
            print("", flush=True)
            print(f"姿势 {label}：{hint}", flush=True)
            _wait_enter("  摆好姿势后按【回车】开始采集（3 秒倒计时）… ",
                        interactive)
            _countdown(3)
            vector = _record(source, args.seconds, label)
            vectors.append(vector)
            print(f"  采到方向 = {np.round(vector, 3).tolist()}", flush=True)
        forward, up, right = vectors
    except RuntimeError as error:
        print(f"[ERROR] {error}", flush=True)
        source.release()
        return 2
    finally:
        source.release()
        if _CANVAS is not None:
            _CANVAS.close()

    matrix = solve_matrix(forward, up, right)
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
