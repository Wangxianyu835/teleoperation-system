"""Apple Vision Pro as a task-pipeline frame source (VR 接口的数据采集层).

任务流水线只要求一个「帧源」：``next_frame()`` 返回手部窗口、``arms()`` 返回
肩/肘/腕三点、``last_raw_frame`` 给手腕朝向用。``CameraFrameSource`` 从摄像头拿、
``ReplayFrameSource`` 从 npz 拿，这里从 Apple Vision Pro 拿 —— **下游一模一样**：
重定向、IK、抓取辅助、判据、遥测、报告、图库都不用改。

AVP 提供的东西和 MediaPipe 不同：

* 手：25 个 4x4 关节变换（``left_fingers`` / ``right_fingers``），不是 21 点；
  用 ``hand_adapters.VisionProMetricAdapter`` 转成掌面坐标下的 21 点（米制）。
* 臂：没有肩/肘，只有手腕位姿（``left_wrist`` / ``right_wrist``，4x4）和头显。
  所以这里用头显位置 + 手腕位置**合成**肩/肘（两段等长，肘朝身体内侧弯），再交给
  ``RealtimeArmBridge``（它按操作者臂长标定，所以形状对就够用）。这是跑通的第一版；
  现场如果觉得肘的角度不对，只改 ``_synthetic_arm`` 这一处。
"""

from __future__ import annotations

import time

import numpy as np

from teleoperation.contracts.observations import RawHandFrame, UpperBodyObservation

SIDES = ("left", "right")
UPPER_ARM_M = 0.26
FOREARM_M = 0.24
#: AVP 坐标（X 右 / Y 前 / Z 上，``docs/RETARGETING_PIPELINE.md`` §4.6 实测）→
#: ``arm_realtime`` 的操作者口径（图像 X 右 / Y 向下 / Z 远离相机）。
#: 两个矩阵都必须是真旋转；竖直轴符号写反会同时造成“抬手变压手”和掌面手性翻转。
AVP_TO_MEDIAPIPE = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0],
                             [0.0, -1.0, 0.0]])
#: 现场翻转用：``VR_AXIS_MODE=identity`` 关掉变换，``=flip`` 把前后/上下同时反向。
#: Y 向上（OpenXR 默认：x 右 / y 上 / z 后）→ 同一操作者口径：x/y 取反，z 保持。
YUP_TO_MEDIAPIPE = np.array([[-1.0, 0.0, 0.0],
                             [0.0, -1.0, 0.0],
                             [0.0, 0.0, 1.0]])

#: 第一帧自动识别出的「上」轴（``y`` / ``z``），由 VisionProFrameSource 写入。
_ACTIVE_AXIS: dict = {}

AXIS_MODES = {
    # 默认：X/Y 取反（佩戴者右手 = 画面左侧，上 -> Y 向下），前后与操作者同号
    "avp": AVP_TO_MEDIAPIPE,
    "yup": YUP_TO_MEDIAPIPE,
    # 不取反 X（左撇子/站到机器人背后时用）
    "mirror": np.array([[1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, -1.0, 0.0]]),
    "identity": np.eye(3),
    "flip": np.array([[1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0],
                      [0.0, 1.0, 0.0]]),
}

#: 头显 → 肩的偏移（AVP 系，Y 向上、Z 朝后）：肩在头下方 20 cm、后方 5 cm。
SHOULDER_FROM_HEAD_M = np.array([0.0, -0.20, 0.05])
#: 没有头显数据时，肩相对手腕的兜底偏移（米）：从手腕往上、往身后放。
SHOULDER_FROM_WRIST_M = np.array([-0.28, 0.22, 0.0])
#: Unitree xr_teleoperate / televuer: wrist pose is head-relative, then moved
#: from the head origin to the robot waist origin.
PAPER_WAIST_OFFSET_M = {
    "h1_2": np.array([0.20, 0.0, 0.45]),
    "gr1_t2": np.array([0.0, 0.0, 0.42]),
    "g1": np.array([0.15, 0.0, 0.45]),
}
#: AVP 的 25 关节（腕 + 五指×5）→ MediaPipe 的 21 点。
#:
#: AVP 每根手指多一个 ``*Metacarpal``（掌骨），MediaPipe 的 21 点没有它；拇指两边都是
#: 4 节，直接 1:1。顺序：腕、拇指 1-4、然后食指/中指/无名/小指各跳过掌骨。
AVP25_TO_MEDIAPIPE21 = np.array(
    [0, 1, 2, 3, 4,
     6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24],
    dtype=int)


def matrix_translation(matrix) -> np.ndarray | None:
    """4x4 齐次矩阵 → 平移；不合法返回 ``None``（AVP 偶尔给占位单位阵）。"""
    try:
        value = np.asarray(matrix, dtype=np.float64)
    except Exception:
        return None
    if value.shape == (1, 4, 4):
        value = value[0]
    if value.shape != (4, 4) or not np.isfinite(value).all():
        return None
    return value[:3, 3].copy()


def _synthetic_arm(shoulder, wrist) -> np.ndarray:
    """肩、腕已知 → 两段臂反解肘（朝身体内侧/下方弯）。返回 (3, 3) 米制。"""
    shoulder = np.asarray(shoulder, dtype=np.float64)
    wrist = np.asarray(wrist, dtype=np.float64)
    delta = wrist - shoulder
    distance = float(np.linalg.norm(delta))
    reach = UPPER_ARM_M + FOREARM_M - 1e-3
    if distance < 1e-6:
        return np.stack([shoulder, shoulder, wrist])
    direction = delta / distance
    distance = min(distance, reach)
    down = np.array([0.0, -1.0, 0.0])
    bend = down - direction * float(np.dot(down, direction))
    if float(np.linalg.norm(bend)) < 1e-6:
        side = np.array([0.0, 0.0, 1.0])
        bend = side - direction * float(np.dot(side, direction))
    bend = bend / max(1e-9, float(np.linalg.norm(bend)))
    along = (UPPER_ARM_M ** 2 - FOREARM_M ** 2 + distance ** 2) / (2.0 * distance)
    height = float(np.sqrt(max(0.0, UPPER_ARM_M ** 2 - along ** 2)))
    elbow = shoulder + direction * along + bend * height
    return np.stack([shoulder, elbow, shoulder + direction * distance])


def is_local_ipv4(text: str) -> bool:
    """``192.168.1.100`` 这类同网段地址。

    为什么必须挡：``avp_stream`` 用「像不像 IP」来选连接模式 —— 不是 IP 就当**房间码**走
    跨网 WebRTC，于是填错格式（例如把占位符 ``192.168.x.x`` 直接粘进去）会静默去连信令
    服务器，卡住几十秒还看不出原因（2026-12-07 现场踩过）。
    """
    parts = str(text or "").strip().split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part.isdigit() or not 0 <= int(part) <= 255:
            return False
    return True


def _build_streamer(ip: str, timeout_s: float):
    """带超时地建 ``VisionProStreamer``：AVP 连不上时 gRPC 会一直重试，必须自己掐断。"""
    import threading

    result: dict = {}

    def work():
        try:
            from avp_stream import VisionProStreamer

            result["streamer"] = VisionProStreamer(ip=ip)
        except Exception as error:  # noqa: BLE001 - 交给下面统一报
            result["error"] = error

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(max(1.0, float(timeout_s)))
    if thread.is_alive():
        raise RuntimeError(
            f"连不上 Apple Vision Pro（{ip}，{timeout_s:.0f} s 超时）。按这个顺序查："
            "① 头显上 Tracking Streamer 是否已点 Start；② AVP 和电脑是否同一个网络"
            "（热点要允许设备互访）；③ 地址是否为 app 上显示的那个；④ 电脑防火墙是否放行 python.exe")
    if "error" in result:
        raise result["error"]
    return result["streamer"]


class VisionProFrameSource:
    """AVP → 任务流水线的帧源（接口与 ``CameraFrameSource`` / ``ReplayFrameSource`` 一致）。

    ``streamer`` 可注入（测试/回放用假数据）；不注入时用
    ``avp_stream.VisionProStreamer(ip=...)``。
    """

    is_visionpro = True

    def __init__(self, ip: str = None, side: str = "both", streamer=None,
                 hand_input_profile=None, source=None):
        from teleoperation.inputs.visionpro import VisionProInput

        self.side = side if side in SIDES else "both"
        if source is not None:
            # 回放/测试：直接注入一个 ``next_observation()`` 对象
            # （``VisionProReplayInput`` 或假 streamer）。
            self._streamer = None
            self._input = source
        else:
            if streamer is None:
                import os

                if ip is not None and not is_local_ipv4(ip):
                    raise ValueError(
                        f"「{ip}」不是合法的同网段 IP（形如 172.20.10.10）。"
                        "avp_stream 会把不是 IP 的字符串当成房间码走跨网 WebRTC，"
                        "于是去连信令服务器并卡住。请填 Tracking Streamer 上显示的地址。")
                timeout_s = float(os.environ.get("VR_CONNECT_TIMEOUT_S", "20"))
                streamer = _build_streamer(ip, timeout_s)
            self._streamer = streamer
            self._input = VisionProInput(ip=ip, side=self.side,
                                         streamer=streamer)
        from teleoperation.simulation.realtime_teleop import _camera_hand_pipeline

        self.hand_input_profile = hand_input_profile
        self.pipeline = _camera_hand_pipeline(
            "world", input_profile=hand_input_profile)
        self.processor = self.pipeline.processor
        self.last_raw_frame = None
        self.last_observation = None
        self.exhausted = False
        self._arms = None
        self._paper_head = None
        self._paper_wrists = {}
        self._wrist_roll_base = {}
        self._start_time = time.time()

    # -- 一帧 ---------------------------------------------------------------
    def next_frame(self):
        try:
            observation = self._input.next_observation()
        except StopIteration:
            self.exhausted = True
            self.last_raw_frame = None
            self._arms = None
            return None
        if observation is None:
            self.last_raw_frame = None
            self._arms = None
            return None
        head = _to_mediapipe(self._head_position(observation))
        wrists = getattr(observation, "wrists", None) or {}
        arms = {}
        raw_frame = {
            "timestamp": round(time.time() - self._start_time, 3),
            "metadata": {
                "source": "visionpro",
                "timestamp_unit": "relative_seconds",
                "source_landmark_space": "mediapipe_normalized",
                "world_landmark_space": "mediapipe_world_meters",
                "world_length_unit": "m",
                "world_origin": "hand_geometric_center",
                "source_scale": 1.0,
            },
        }
        # The live input carries no ``metadata['head_transform']``; only the
        # streamer has it.  Without passing the streamer the shoulder is always
        # ``None``, so the real AVP elbow (world skeleton index 26) is dropped and
        # every frame falls back to the head+wrist synthetic triangle -- whose
        # fallback shoulder sits above the head in this Y-down convention.  Read
        # the live head so the source feeds MediaPipe's (shoulder, elbow, wrist).
        head_matrix = _head_frame(observation, self._streamer)
        paper_head = _head_frame(observation, self._streamer)
        if paper_head is not None:
            self._paper_head = paper_head
        if "up" not in _ACTIVE_AXIS:
            head_value = self._head_position(observation)
            first_wrist = next(
                (_wrist_position(wrists.get(side)) for side in SIDES
                 if wrists.get(side) is not None), None)
            axis = detect_up_axis(head_value, first_wrist)
            if axis is not None:
                _ACTIVE_AXIS["up"] = axis
                print("[vr] AVP 坐标：%s 向上（%s）"
                      % (axis.upper(),
                         "OpenXR 口径" if axis == "y" else "Z-up 口径"),
                      flush=True)
        for side in SIDES:
            wrist_matrix = _raw_wrist_matrix(self._streamer, side)
            if wrist_matrix is not None:
                self._paper_wrists[side] = wrist_matrix
            # 手部点：默认保留真实朝向（腕部旋转需要它）。
            canonical = _hand_points(observation, side)
            if _hand_frame_mode() == "canonical":
                points = canonical
            else:
                points = _hand_points_raw(observation, side)
                if points is None:
                    points = canonical
            wrist_value = _wrist_position(wrists.get(side))
            if wrist_value is None and wrist_matrix is not None:
                wrist_value = wrist_matrix[:3, 3].copy()
            wrist = _to_mediapipe(wrist_value)
            roll = _wrist_roll_value(observation, self._streamer, side)
            elbow = _to_mediapipe(self._elbow_position(observation, side))
            if elbow is not None and wrist is not None:
                elbow_distance = float(np.linalg.norm(elbow - wrist))
                if not 0.08 <= elbow_distance <= 0.60:
                    elbow = None
            shoulder = _to_mediapipe(_shoulder_from_head(head_matrix, side))
            if (wrist is not None and elbow is not None
                    and _arm_source() == "forearm"):
                # 只有前臂、没有肩时是共线手臂（会伸不直也弯不了），保留作调试选项。
                arms[side] = _arm_from_forearm(wrist, elbow)
            elif wrist is not None and shoulder is not None:
                # 真肩（头显姿态）+ 真肘（AVP 前臂）：三点不共线，肘部才会真的弯。
                arms[side] = (np.stack([shoulder, elbow, wrist])
                              if elbow is not None
                              else _synthetic_arm(shoulder, wrist))
            else:
                fallback = (None if wrist is None else
                            (head + SHOULDER_FROM_HEAD_M if head is not None
                             else wrist + SHOULDER_FROM_WRIST_M))
                arms[side] = (None if wrist is None
                              or (points is None and roll is None)
                              else _synthetic_arm(fallback, wrist))
            if points is None and arms[side] is not None:
                if roll is not None:
                    base = self._wrist_roll_base.setdefault(side, float(roll))
                    relative_roll = (
                        float(roll) - base + np.pi) % (2.0 * np.pi) - np.pi
                    points = _synthetic_wrist_hand(
                        arms[side], relative_roll)
                    raw_frame["metadata"].setdefault(
                        "hand_geometry_source", {})[side] = (
                            "avp_wrist_roll")
            if points is None:
                arms[side] = None
            # MediaPipe puts the 2D image landmarks in ``raw_frame[side]`` and the
            # 3D metres in ``raw_frame[world_<side>]``.  The shared pinch
            # arbitration reads x/y from the image slot; a world x/y projection
            # rotates with the hand and produced a false 0.67 pinch vs 0.30 in
            # world space.  Project onto the palm plane instead, so VR keeps the
            # same contract as MediaPipe.
            image_points = _palm_local_image_hand(points)
            raw_frame[side] = points if image_points is None else image_points
            raw_frame[f"world_{side}"] = points
        missing = {side: "visionpro: hand not tracked in this frame"
                   for side in SIDES if raw_frame[side] is None}
        if missing:
            raw_frame["metadata"]["invalid_reasons"] = missing
        self.last_raw_frame = raw_frame
        self._arms = arms
        return self.pipeline.process_window(raw_frame)

    def arms(self):
        if self._arms is None:
            return None
        timestamp = (float(self.last_raw_frame["timestamp"])
                     if self.last_raw_frame else None)
        return UpperBodyObservation(
            {side: None for side in SIDES},
            {side: self._arms[side] is not None for side in SIDES},
            timestamp, "visionpro_wrist_synthetic", "meters",
            world_arms={side: self._arms[side] for side in SIDES})

    def release(self, **kwargs):
        close = getattr(self._input, "close", None)
        if callable(close):
            close()
        return None

    def paper_wrist_position(self, side, robot_type):
        """Unitree-style absolute wrist position in that robot's base frame."""
        return paper_wrist_position(
            self._paper_head, self._paper_wrists.get(side),
            _active_up_axis(), robot_type)

    # -- 内部 ---------------------------------------------------------------
    def _elbow_position(self, observation, side):
        """前臂末端（肘）：实时取 ``*_arm`` 的 ``forearmArm``，回放取 metadata。"""
        metadata = getattr(observation, "metadata", None) or {}
        forearm = metadata.get(f"{side}_forearm_transforms")
        if forearm is not None:
            points = np.asarray(forearm, dtype=np.float64)
            if points.shape[-2:] == (4, 4):
                matrices = points.reshape(-1, 4, 4)
                if len(matrices) >= 2:
                    return matrices[-1][:3, 3].copy()
                return matrices[0][:3, 3].copy()
        if self._streamer is None:
            return None
        try:
            latest = self._streamer.get_latest()
        except Exception:
            return None
        if latest is None or not hasattr(latest, "get"):
            return None
        world_hand = getattr(latest, side, None)
        if world_hand is not None:
            matrices = np.asarray(world_hand, dtype=np.float64)
            if (matrices.ndim == 3 and matrices.shape[1:] == (4, 4)
                    and len(matrices) >= 27
                    and np.isfinite(matrices[26]).all()):
                point = matrices[26, :3, 3].copy()
                if np.linalg.norm(point) > 1e-6:
                    return point
        arm = latest.get(f"{side}_arm")
        if arm is None:
            return None
        try:
            matrices = np.asarray(arm, dtype=np.float64).reshape(-1, 4, 4)
        except Exception:
            return None
        if len(matrices) < 2:
            return None
        point = matrices[-1][:3, 3].copy()
        return point if np.isfinite(point).all() and np.linalg.norm(point) > 1e-6 else None

    def _head_position(self, observation=None):
        """头显位置：回放时从 ``metadata['head_transform']`` 拿，实时从 streamer 拿。"""
        metadata = getattr(observation, "metadata", None) or {}
        matrix = metadata.get("head_transform")
        if matrix is not None:
            return matrix_translation(matrix)
        if self._streamer is None:
            return None
        try:
            latest = self._streamer.get_latest()
        except Exception:
            return None
        if latest is None:
            return None
        value = latest.get("head") if hasattr(latest, "get") else None
        return matrix_translation(value) if value is not None else None


def _arm_from_forearm(wrist, elbow) -> np.ndarray:
    """腕、肘已知 → 肩沿「腕→肘」延长一条上臂长度（AVP 不给肩关节）。"""
    wrist = np.asarray(wrist, dtype=np.float64)
    elbow = np.asarray(elbow, dtype=np.float64)
    forearm = elbow - wrist
    length = float(np.linalg.norm(forearm))
    if length < 1e-6:
        return np.stack([wrist + np.array([0.0, 0.0, UPPER_ARM_M]),
                         elbow, wrist])
    direction = forearm / length
    shoulder = elbow + direction * UPPER_ARM_M
    return np.stack([shoulder, elbow, wrist])


def paper_wrist_position(head, wrist, up_axis, robot_type):
    """Head-relative wrist position from Unitree televuer's coordinate recipe."""
    if head is None or wrist is None or robot_type not in PAPER_WAIST_OFFSET_M:
        return None
    head = np.asarray(head, dtype=np.float64)
    wrist = np.asarray(wrist, dtype=np.float64)
    if head.shape != (4, 4) or wrist.shape != (4, 4):
        return None
    if not np.isfinite(head).all() or not np.isfinite(wrist).all():
        return None
    rotation = (np.array([[0.0, 0.0, -1.0],
                          [-1.0, 0.0, 0.0],
                          [0.0, 1.0, 0.0]])
                if up_axis == "y"
                else np.array([[0.0, 1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0]]))
    head_rotation = rotation @ head[:3, :3] @ rotation.T
    head_position = rotation @ head[:3, 3]
    wrist_position = rotation @ wrist[:3, 3]
    heading = head_rotation[:, 0].copy()
    heading[2] = 0.0
    length = float(np.linalg.norm(heading))
    if not np.isfinite(length) or length <= 1e-6:
        return None
    heading /= length
    left = np.cross([0.0, 0.0, 1.0], heading)
    yaw = np.column_stack([heading, left, [0.0, 0.0, 1.0]])
    position = yaw.T @ (wrist_position - head_position)
    position += PAPER_WAIST_OFFSET_M[robot_type]
    return tuple(float(value) for value in position)


def _active_up_axis():
    import os

    mode = str(os.environ.get("VR_AXIS_MODE", "")).strip().lower()
    if mode == "yup":
        return "y"
    if mode in ("avp", "mirror", "flip"):
        return "z"
    return _ACTIVE_AXIS.get("up")


def _raw_wrist_matrix(streamer, side):
    if streamer is None:
        return None
    try:
        latest = streamer.get_latest()
        value = None if latest is None else latest.get(f"{side}_wrist")
    except Exception:
        return None
    if value is None:
        return None
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (1, 4, 4):
        matrix = matrix[0]
    return (matrix if matrix.shape == (4, 4) and np.isfinite(matrix).all()
            else None)


def _hand_frame_mode() -> str:
    """``raw``（默认，保留真实朝向）/ ``canonical``（掌面标准化，腕部转不动）。"""
    import os

    return str(os.environ.get("VR_HAND_FRAME", "raw")).strip().lower()


def _arm_source() -> str:
    """肩从哪来：``head``（默认，头显+腕估肩，跟踪最好）/ ``forearm``（用 AVP 前臂）。"""
    import os

    return str(os.environ.get("VR_ARM_SOURCE", "head")).strip().lower()


def detect_up_axis(head, wrist):
    """腕在头下方 0.15-0.95 m：哪一轴符合，哪一轴就是「上」。

    2026-12-07 实测两次会话拿到两种约定（上午 Z 向上，换热点后 Y 向上 = OpenXR 口径），
    硬编码必然一半时间是错的，所以在第一帧上量一次。
    """
    if wrist is None:
        return None
    value = np.asarray(wrist, dtype=np.float64)
    if not np.isfinite(value).all():
        return None
    # ① 原点在地面：腕高一般 0.85-1.7 m —— 2026-12-07 下午那组 [-0.121, 1.137, -0.356]
    #    就是这一种（y 是高度）。**先判这个**，因为头显原点常被设在头上，
    #    用 head - wrist 会算成 ~0 从而误判到别的轴（当天实测：误报成 Z-up）。
    for index, name in enumerate(("x", "y", "z")):
        if 0.85 <= abs(float(value[index])) <= 1.70:
            return name
    if head is None:
        return None
    delta = np.asarray(head, dtype=np.float64) - value
    if not np.isfinite(delta).all():
        return None
    # ② 原点在头显：腕在头下方 0.15-0.95 m —— 上午那组 [0.063, 0.323, 0.873]
    for index, name in enumerate(("x", "y", "z")):
        if 0.15 <= float(delta[index]) <= 0.95:
            return name
    return None


def _axis_matrix() -> np.ndarray:
    import os

    mode = os.environ.get("VR_AXIS_MODE")
    if mode:
        return AXIS_MODES.get(str(mode).strip().lower(), AVP_TO_MEDIAPIPE)
    if _ACTIVE_AXIS.get("up") == "y":
        return YUP_TO_MEDIAPIPE
    return AVP_TO_MEDIAPIPE


def _to_mediapipe(point):
    """AVP 点 → MediaPipe pose-world 点（None 原样返回）。"""
    if point is None:
        return None
    value = np.asarray(point, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        return None
    return _axis_matrix() @ value


def _head_frame(observation, streamer=None):
    """头显 4x4（AVP 坐标）；回放/实时都取得到。"""
    metadata = getattr(observation, "metadata", None) or {}
    matrix = metadata.get("head_transform")
    if matrix is None and streamer is not None:
        try:
            latest = streamer.get_latest()
            matrix = None if latest is None else latest.get("head")
        except Exception:
            matrix = None
    if matrix is None:
        return None
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape == (1, 4, 4):
        value = value[0]
    return (value if value.shape == (4, 4) and np.isfinite(value).all()
            else None)


def _shoulder_from_head(head_matrix, side: str):
    """头显姿态 → 肩：头坐标系里「侧向 ±17 cm、后 2 cm、下 23 cm」。"""
    if head_matrix is None:
        return None
    value = np.asarray(head_matrix, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        return None
    sign = 1.0 if side == "right" else -1.0
    offset = np.array([sign * 0.17, -0.02, -0.23])   # AVP: X 右 / Y 前 / Z 上
    return value[:3, :3] @ offset + value[:3, 3]


def _wrist_position(wrist):
    if wrist is None:
        return None
    position = getattr(wrist, "position", None)
    if position is None:
        return None
    value = np.asarray(position, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        return None
    return value.copy()


def _hand_points(observation, side):
    """AVP 的 25 个关节变换 → 掌面坐标下的 21 点（米制）；没检到返回 ``None``。"""
    hands = getattr(observation, "hands", None) or {}
    value = hands.get(side)
    if value is None:
        return None
    try:
        from teleoperation.inputs.hand_adapters import VisionProMetricAdapter

        # RawHandFrame 要求左右两侧的键都在（缺的一侧写 None），只给一侧会 KeyError。
        frame = RawHandFrame(
            hands={name: (None if hands.get(name) is None
                          else np.asarray(hands[name], dtype=np.float64))
                   for name in SIDES},
            timestamp=float(getattr(observation, "timestamp", 0.0) or 0.0),
            source="visionpro",
            metadata={"units": "m", "source_scale": 1.0},
            geometry_encoding={name: "transforms25" for name in SIDES})
        adapted = VisionProMetricAdapter().adapt(frame)
    except Exception:
        return None
    points = (adapted.hands or {}).get(side)
    if points is None:
        return None
    points = np.asarray(points, dtype=np.float64)
    if points.shape == (25, 3):
        # 适配器给的是 AVP 的 25 关节（掌面坐标、米制）；任务流水线要 MediaPipe 的 21 点。
        points = points[AVP25_TO_MEDIAPIPE21]
    return points if points.shape == (21, 3) and np.isfinite(points).all() else None


def _hand_points_raw(observation, side):
    """AVP 原始关节平移 → 21 点（**保留真实朝向**，腕部旋转靠它）。

    ``VisionProMetricAdapter`` 会把掌面标准化到 canonical-right，朝向信息就没了，
    ``RealtimeArmBridge`` 于是算不出掌面法向 —— 现场表现是「手腕完全转不动」
    （2026-12-07）。这里直接用 25 个关节的平移，但不能只换全局轴：AVP SDK 的
    关节坐标还要先经过 ``VisionProMetricAdapter.AXES[side]`` 的逐侧解剖轴变换，
    否则掌面法向仍不是 MediaPipe 语义，腕滚转会一路顶到限位。
    """
    hands = getattr(observation, "hands", None) or {}
    value = hands.get(side)
    if value is None:
        return None
    matrices = np.asarray(value, dtype=np.float64)
    if matrices.shape != (25, 4, 4) or not np.isfinite(matrices).all():
        return None
    points = matrices[:, :3, 3]
    matrix = _axis_matrix()
    points = points @ matrix.T
    points = points[AVP25_TO_MEDIAPIPE21]
    points = points - points.mean(axis=0, keepdims=True)
    if not np.isfinite(points).all():
        return None
    # Some Tracking Streamer builds advertise a 25x4x4 hand array but send
    # only the wrist transform and zero-filled joints.  Treat that as missing
    # hand geometry instead of manufacturing a degenerate palm frame.
    return (points if float(np.ptp(points, axis=0).max()) > 1e-4
            else None)


def _palm_local_image_hand(points):
    """21 world points -> palm-plane 2D hand for the shared pinch arbitration.

    MediaPipe's ``raw_frame[side]`` is the image landmark set and the pinch
    signal reads x/y from it.  VR has no camera image, so project the hand onto
    its own palm plane.  Using the world x/y directly let the projection rotate
    with the wrist and produced a false pinch (image 0.67 vs world 0.30 on the
    live task 02 run, 2026-12-08).  Returns ``None`` when the palm basis is
    degenerate; the caller then keeps the world points as the old fallback.
    """
    value = np.asarray(points, dtype=np.float64)
    if value.shape != (21, 3) or not np.isfinite(value).all():
        return None
    try:
        from teleoperation.retargeting.hand.native_coordinates import (
            MEDIAPIPE_PALM_INDICES, build_palm_basis)

        wrist_relative = value - value[0:1]
        basis = build_palm_basis(wrist_relative, MEDIAPIPE_PALM_INDICES)
        local = wrist_relative @ basis
        local[:, 2] = 0.0
        return local if np.isfinite(local).all() else None
    except Exception:
        return None


def _wrist_roll_value(observation, streamer, side):
    """AVP axial wrist roll in radians, when the SDK provides it."""
    metadata = getattr(observation, "metadata", None) or {}
    value = (metadata.get("wrist_roll") or {}).get(side)
    if value is None and streamer is not None:
        try:
            latest = streamer.get_latest()
            value = (None if latest is None
                     else latest.get(f"{side}_wrist_roll"))
        except Exception:
            value = None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _synthetic_wrist_hand(arm, wrist_roll):
    """Build a MediaPipe-shaped open hand rotated by AVP's axial wrist roll.

    Tracking Streamer can provide valid wrist and arm poses while every finger
    joint is zero-filled.  The shared MediaPipe bridge only needs a palm basis
    for wrist orientation, so construct that basis from the measured forearm
    and the SDK's explicit ``wrist_roll`` scalar.
    """
    points = np.asarray(arm, dtype=np.float64)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        return None
    upper = points[1] - points[0]
    forearm = points[2] - points[1]
    length = float(np.linalg.norm(forearm))
    if not np.isfinite(length) or length <= 1e-9:
        return None
    x_axis = forearm / length
    normal = np.cross(upper, x_axis)
    if float(np.linalg.norm(normal)) <= 1e-6:
        normal = np.cross([0.0, -1.0, 0.0], x_axis)
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length <= 1e-9:
        normal = np.cross([0.0, 0.0, 1.0], x_axis)
        length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length <= 1e-9:
        return None
    normal /= length
    # The shared MediaPipe bridge applies its historical 180-degree palm-face
    # convention after this frame (`hand_roll_deg=180`).  Pre-rotate the
    # synthetic palm by the same half-turn so that convention cancels here
    # instead of consuming the G1 wrist roll range and pinning the joint.
    roll = float(wrist_roll) + np.pi
    z_axis = (np.cos(roll) * normal
              + np.sin(roll) * np.cross(x_axis, normal))
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(1e-9, float(np.linalg.norm(y_axis)))

    joint = np.zeros((21, 3), dtype=np.float64)
    chains = {
        1: (-0.65, (0.25, 0.45, 0.60, 0.72)),
        5: (0.32, (0.35, 0.65, 0.92, 1.15)),
        9: (0.0, (0.38, 0.72, 1.02, 1.28)),
        13: (0.32, (0.35, 0.65, 0.92, 1.15)),
        17: (-0.65, (0.30, 0.55, 0.78, 0.98)),
    }
    for first, (lateral, reaches) in chains.items():
        for offset, reach in enumerate(reaches):
            joint[first + offset] = (
                reach * x_axis - lateral * y_axis)
    return joint - joint.mean(axis=0, keepdims=True)


def main(argv=None) -> int:
    """冒烟测试：连上 AVP 打印帧率与右腕位置，不需要仿真。"""
    import argparse

    parser = argparse.ArgumentParser(prog="visionpro_frames")
    parser.add_argument("--ip", required=True, help="AVP 的 IP（avp_stream）")
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args(argv)
    source = VisionProFrameSource(ip=args.ip)
    printed = 0
    started = time.time()
    while printed < args.frames:
        window = source.next_frame()
        if window is None:
            continue
        printed += 1
        arms = source.arms()
        wrist = None if arms is None else (arms.world_arms or {}).get("right")
        if printed % 10 == 0:
            print("frame %3d  %.1f fps  right_wrist=%s"
                  % (printed, printed / max(1e-6, time.time() - started),
                     "None" if wrist is None
                     else np.round(np.asarray(wrist)[2], 3).tolist()),
                  flush=True)
    source.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
