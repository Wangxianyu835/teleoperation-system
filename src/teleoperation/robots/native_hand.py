"""L21 数据 -> 机器人【原装灵巧手】的降维映射（本项目正式采用的方案）

决策背景（2026-09-12）
---------------------
队友的重定向目标手是 **LinkerHand L21**（17 可动关节），
而论文里三台机器人出厂装的是**各自的手**：

    H1-2   -> Inspire          12 关节/手
    GR1-T2 -> Fourier 原生手    11 关节/手
    G1     -> 轻量三指手         7 关节/手

本项目**决定在仿真里使用机器人原装的手**（不换手），
因此需要把 18 维 L21 数据降维映射到原装手上。

映射原则：语义 1:1，不做无依据的「合并」
--------------------------------------
    L21 mcp_pitch  <->  原装手 proximal      （近端指节屈曲）
    L21 pip        <->  原装手 intermediate  （远端指节屈曲）
    L21 *_mcp_roll ->   丢弃（原装手没有侧摆自由度）
    拇指 cmc_yaw/pitch -> proximal_yaw/pitch
    拇指 mcp/ip        -> intermediate/distal（各机器人略有差异）

[注意] 这是**有损**映射，必须在报告里声明丢弃的自由度：
    H1-2   丢 5 个（4 个 *_mcp_roll + 拇指 cmc_roll）
    GR1-T2 丢 6 个（再丢拇指 1 个）
    G1     丢 10 个（另丢无名指/小指整根 + 拇指 1 个）

符号方向自动判定（关键，否则手指会反着弯）
----------------------------------------
    H1-2   [0.000, +1.700]  屈曲为正
    GR1-T2 [-1.570, 0.000]  屈曲为负
    G1     left 负 / right 正（左右手还不一样）
规则：sign = +1 if |hi| >= |lo| else -1
"""

import numpy as np
from teleoperation.contracts.hand import L21HandDOFs


# 18 维数据的语义名（dim 0 是 hand_base_link 固定占位）
DIM_NAMES = {
    0: 'hand_base_link(占位)',
    1: 'index_mcp_roll', 2: 'index_mcp_pitch', 3: 'index_pip',
    4: 'middle_mcp_roll', 5: 'middle_mcp_pitch', 6: 'middle_pip',
    7: 'ring_mcp_roll', 8: 'ring_mcp_pitch', 9: 'ring_pip',
    10: 'pinky_mcp_roll', 11: 'pinky_mcp_pitch', 12: 'pinky_pip',
    13: 'thumb_cmc_roll', 14: 'thumb_cmc_yaw', 15: 'thumb_cmc_pitch',
    16: 'thumb_mcp', 17: 'thumb_ip',
}

# 原装手的关节名前缀
PREFIX = {
    'h1_2':   {'left': 'L_', 'right': 'R_'},
    'gr1_t2': {'left': 'L_', 'right': 'R_'},
    'g1':     {'left': 'left_hand_', 'right': 'right_hand_'},
}

# 语义名 -> 原装手关节名模板（{P} 替换成上面的前缀）
# 未列出的语义名 = 原装手没有这个自由度，只能丢弃
NATIVE_MAP = {
    'h1_2': {
        'index_mcp_pitch':  '{P}index_proximal_joint',
        'index_pip':        '{P}index_intermediate_joint',
        'middle_mcp_pitch': '{P}middle_proximal_joint',
        'middle_pip':       '{P}middle_intermediate_joint',
        'ring_mcp_pitch':   '{P}ring_proximal_joint',
        'ring_pip':         '{P}ring_intermediate_joint',
        'pinky_mcp_pitch':  '{P}pinky_proximal_joint',
        'pinky_pip':        '{P}pinky_intermediate_joint',
        'thumb_cmc_yaw':    '{P}thumb_proximal_yaw_joint',
        'thumb_cmc_pitch':  '{P}thumb_proximal_pitch_joint',
        'thumb_mcp':        '{P}thumb_intermediate_joint',
        'thumb_ip':         '{P}thumb_distal_joint',
    },
    'gr1_t2': {
        'index_mcp_pitch':  '{P}index_proximal_joint',
        'index_pip':        '{P}index_intermediate_joint',
        'middle_mcp_pitch': '{P}middle_proximal_joint',
        'middle_pip':       '{P}middle_intermediate_joint',
        'ring_mcp_pitch':   '{P}ring_proximal_joint',
        'ring_pip':         '{P}ring_intermediate_joint',
        'pinky_mcp_pitch':  '{P}pinky_proximal_joint',
        'pinky_pip':        '{P}pinky_intermediate_joint',
        'thumb_cmc_yaw':    '{P}thumb_proximal_yaw_joint',
        'thumb_cmc_pitch':  '{P}thumb_proximal_pitch_joint',
        'thumb_ip':         '{P}thumb_distal_joint',
    },
    'g1': {
        # G1 只有 食指 / 中指 / 拇指 三根
        'index_mcp_pitch':  '{P}index_0_joint',
        'index_pip':        '{P}index_1_joint',
        'middle_mcp_pitch': '{P}middle_0_joint',
        'middle_pip':       '{P}middle_1_joint',
        'thumb_cmc_yaw':    '{P}thumb_0_joint',
        'thumb_cmc_pitch':  '{P}thumb_1_joint',
        'thumb_mcp':        '{P}thumb_2_joint',
    },
}

# l21 真正可动的维度数（dim 1~17）
N_MOVABLE = 17

#: 把「L21 满行程」折算成「原装手 fist 行程」的 (方向, 折算) 表，只列需要折算的维度。
#:
#: 为什么需要（2026-12-06 现场：G1 抓取时「拇指收得太快，我摊开了它还在收」）：
#: ``clamp`` 是 1:1 弧度映射，默认假设两边的行程相当。G1 的拇指三轴行程比 L21 的拇指
#: 语义行程小得多 —— 那一场 ``selected_pinch`` 在 0.35-0.65（操作者拇指刚弯到一半）时，
#: ``thumb_1`` 已经走到 fist 的 **3.26 倍**（= 顶在 -1.047 的机械限位上），所以操作者
#: 拇指还开着一半、机器人的拇指已经收死；另外 ``thumb_0`` 的限位对称，``sign_of`` 取 +1，
#: 把拇指偏摆推向了**相反方向**（fist 是 -0.529）。
#:
#: 表里的方向取 ``independent_fist_pose`` 的方向，折算 = |fist| / L21 该维满行程，
#: 于是「操作者满行程 = 机器人 fist」。h1_2 / gr1_t2 的拇指本来就是 1:1 且现场手感
#: 正确，不列在这里（不折算）。
NATIVE_CLOSURE_SCALE = {
    'g1': {
        # dim: (方向, 折算)  —— 注释里是 fist 值与 L21 满行程
        14: (-1.0, 0.331),   # thumb_cmc_yaw  : thumb_0 -0.529 / 1.60
        15: (-1.0, 0.249),   # thumb_cmc_pitch: thumb_1 -0.249 / 1.00
        16: (-1.0, 0.648),   # thumb_mcp      : thumb_2 -1.018 / 1.57
    },
}

# L21 各维的关节限位（来自 l21 URDF，可用 robots/l21.py
# 里的 parse_joint_limits() 复核）。只有 --limit-mode rescale 会用到。
L21_LIMITS = {
    1: (-0.18, 0.18), 2: (0.0, 1.57), 3: (0.0, 1.57),
    4: (-0.18, 0.18), 5: (0.0, 1.57), 6: (0.0, 1.57),
    7: (-0.18, 0.18), 8: (0.0, 1.57), 9: (0.0, 1.57),
    10: (-0.18, 0.18), 11: (0.0, 1.57), 12: (0.0, 1.57),
    13: (-0.60, 0.60), 14: (0.0, 1.60), 15: (0.0, 1.00),
    16: (0.0, 1.57), 17: (0.0, 1.57),
}


def _landmark_array(points, dimensions: int):
    """Return a finite MediaPipe 21-point array, or ``None``."""
    try:
        array = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape != (21, 3) or not np.isfinite(array).all():
        return None
    return array[:, :dimensions]


def _hand_scale(points) -> float:
    """A stable hand-size denominator without trusting one projected palm edge."""
    spans = (
        np.linalg.norm(points[5] - points[17]),
        np.linalg.norm(points[0] - points[9]),
        np.linalg.norm(points[5] - points[9]),
        np.linalg.norm(points[9] - points[17]),
    )
    return float(max(spans))


def _pinch_measurement(points, *, allow_fist: bool):
    """Measure thumb/index/middle closure from one landmark coordinate space."""
    if points is None:
        return None
    scale = _hand_scale(points)
    if scale < 1e-6:
        return None

    # H1-2 and GR1-T2 cannot physically bring the thumb to the ring/pinky tips
    # inside the URDF limits. A ring/pinky pinch therefore falls back to the
    # nearer supported index/middle opposition instead of commanding an
    # unreachable "pinch" that visibly leaves the fingertips far apart.
    tips = {"index": 8, "middle": 12}
    distances = {
        name: float(np.linalg.norm(points[4] - points[slot]))
        for name, slot in tips.items()
    }
    finger = min(distances, key=distances.get)
    # MediaPipe alternates index/middle by a few millimetres during a real
    # pinch. Keep the target on the index unless the middle is clearly nearer.
    if distances["index"] <= distances[finger] + 0.10 * scale:
        finger = "index"
    ratio = distances[finger] / scale
    # An open MediaPipe hand commonly reports a thumb/index centre distance of
    # 0.6-0.8 palm scales. Linear closure from every non-zero distance made the
    # native hand sit half-closed all the time. Require a genuine approach, and
    # reach the exact native pinch endpoint at 0.30 scale or closer.
    pinch_trigger_ratio = 0.58
    strength = float(np.clip(
        (pinch_trigger_ratio - ratio) / 0.28, 0.0, 1.0))

    if allow_fist:
        # A fist closes four fingers even when the thumb rests across their
        # middle phalanges instead of touching the index tip.
        spans = np.array([
            np.linalg.norm(points[tip] - points[mcp]) / scale
            for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20))
        ], dtype=np.float64)
        curl = np.clip((1.0 - spans) / 0.55, 0.0, 1.0)
        # Fist must require all four fingers to curl.  Median curl is too
        # permissive: an index pinch with loosely curled neighbours is often
        # mislabeled as a full fist.  The lower quartile keeps a single-finger
        # pinch from overriding the explicit thumb/finger signal.
        grasp_strength = float(np.percentile(curl, 25))
        if grasp_strength >= 0.65 and grasp_strength >= strength:
            return "fist", grasp_strength, ratio
    if strength <= 0.0:
        return None, 0.0, ratio
    return finger, strength, ratio


def pinch_signal_details(world_hand, image_hand=None):
    """Return the selected pinch signal and both coordinate-space measurements.

    World landmarks give the geometrically correct answer while the hand is
    visible. When the thumb and finger touch, however, MediaPipe often occludes
    one tip and its world-space estimate can jump to a distance of half a palm
    width. The image-space normalized landmarks retain the visible contact much
    more reliably. Once valid image landmarks exist, they therefore arbitrate
    index/middle pinch (including "not pinching"); world data is retained as the
    fallback and its measurement is still reported for diagnosis.
    """
    world_points = _landmark_array(world_hand, 3)
    world = _pinch_measurement(world_points, allow_fist=True)
    image_points = _landmark_array(image_hand, 2)
    image = _pinch_measurement(image_points, allow_fist=False)
    image_fist = _pinch_measurement(image_points, allow_fist=True)
    if (world is not None and world[0] == "fist"
            and image_fist is not None and image_fist[0] == "fist"
            and float(image_fist[1]) >= 0.65):
        # A full fist needs agreement from both views.  Image-only curl can be
        # caused by a foreshortened pointing hand; world-only fist was the
        # historical false positive that silently prevented all-finger grip.
        selected = (
            "fist",
            max(float(world[1]), float(image_fist[1])),
            world[2],
        )
        source = "world+image"
    elif (world is not None and world[0] == "fist"
            and float(world[1]) >= 0.70
            and image is not None and image[0] in ("index", "middle")):
        # When the palm faces the camera, a closed fist foreshortens the thumb
        # and index into what looks like a pinch in image space. A strong world
        # fist requires all four finger chains to curl, so it is the safer
        # interpretation here; genuinely open image hands still veto a weak or
        # ambiguous world-only fist in the branch below.
        selected = ("fist", float(world[1]), world[2])
        source = "world-fist-over-image-pinch"
    elif image is not None:
        selected = image
        source = "image" if image[0] is not None else "image-open"
    elif world is not None:
        selected = world
        source = "world" if world[0] is not None else "world-open"
    else:
        selected = (None, 0.0, None)
        source = "none"

    def describe(measurement):
        if measurement is None:
            return None
        return {
            "finger": measurement[0],
            "strength": round(float(measurement[1]), 3),
            "ratio": None if measurement[2] is None
            else round(float(measurement[2]), 3),
        }

    return {
        "selected": selected,
        "source": source,
        "world": describe(world),
        "image": describe(image),
    }


def pinch_signal(world_hand, image_hand=None):
    """MediaPipe landmarks -> ``(finger, strength, ratio)`` for hand closure."""
    return pinch_signal_details(world_hand, image_hand)["selected"]


class PinchSignalStabilizer:
    """Hold a confirmed closure for a few camera frames while landmarks flicker.

    At the 20 fps task-camera cadence, eight frames are roughly 0.4 seconds.
    The peak strength decays during a continuing weaker signal, so this smooths
    occlusion without permanently latching the hand closed.
    """

    def __init__(self, hold_frames: int = 8, decay: float = 0.90,
                 confirm_frames: int = 1):
        self.hold_frames = max(0, int(hold_frames))
        self.decay = min(max(float(decay), 0.0), 1.0)
        self.confirm_frames = max(1, int(confirm_frames))
        self._held = None
        self._remaining = 0
        self._candidate = None
        self._candidate_frames = 0

    def update(self, signal):
        """Return a stabilized ``(finger, strength, ratio)`` signal."""
        finger, strength, ratio = signal
        strength = float(strength)
        if finger is not None and strength > 0.0:
            if self._candidate is not None and self._candidate[0] == finger:
                self._candidate_frames += 1
                self._candidate = (
                    finger,
                    max(strength, float(self._candidate[1])),
                    ratio,
                )
            else:
                self._candidate = (finger, strength, ratio)
                self._candidate_frames = 1
            if (self._held is None
                    and self._candidate_frames < self.confirm_frames):
                return None, 0.0, ratio
            if self._held is not None and self._held[0] == finger:
                strength = max(strength, float(self._held[1]) * self.decay)
            safe_ratio = None if ratio is None else float(ratio)
            self._held = (str(finger), strength, safe_ratio)
            self._remaining = self.hold_frames
            self._candidate = None
            self._candidate_frames = 0
            return self._held
        if self._held is not None and self._remaining > 0:
            result = self._held
            self._remaining -= 1
            if self._remaining == 0:
                self._held = None
            self._candidate = None
            self._candidate_frames = 0
            return result
        self._held = None
        self._remaining = 0
        self._candidate = None
        self._candidate_frames = 0
        return None, 0.0, ratio


def _pinch_endpoint(robot_type, side: str, selected_finger: str, name: str,
                    low: float, high: float) -> float:
    """Native-hand pose that brings a thumb/finger pair together.

    "Largest absolute limit" is not a pinch for all three hands. The URDFs use
    different axes: on GR1-T2 the index proximal joint closes at 0 while its
    intermediate joint closes at the negative limit; on G1 the distal finger joint
    closes at 0 and the thumb opposition sign is mirrored between hands. Driving
    every joint to its farthest limit therefore moved some fingertips apart.
    """
    lower = name.lower()
    side = "left" if "left" in lower else "right" if "right" in lower else side
    if robot_type == "gr1_t2":
        values = {
            ("right", "index"): {
                "thumb_proximal_yaw": -0.87, "thumb_proximal_pitch": 1.22,
                "thumb_distal": 1.04, "finger_proximal": -0.785,
                "finger_intermediate": -1.74},
            ("right", "middle"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 0.61,
                "thumb_distal": 0.0, "finger_proximal": -1.57,
                "finger_intermediate": -0.87},
            ("left", "index"): {
                "thumb_proximal_yaw": -0.87, "thumb_proximal_pitch": 1.22,
                "thumb_distal": 0.52, "finger_proximal": -1.57,
                "finger_intermediate": -0.87},
            ("left", "middle"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 0.61,
                "thumb_distal": 1.04, "finger_proximal": -1.57,
                "finger_intermediate": -0.87},
            ("right", "fist"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 1.0,
                "thumb_distal": 1.04, "finger_proximal": -1.57,
                "finger_intermediate": -1.74},
            ("left", "fist"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 1.0,
                "thumb_distal": 1.04, "finger_proximal": -1.57,
                "finger_intermediate": -1.74},
            ("right", "grasp"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 1.0,
                "thumb_distal": 1.04, "finger_proximal": -1.57,
                "finger_intermediate": -1.74},
            ("left", "grasp"): {
                "thumb_proximal_yaw": -1.74, "thumb_proximal_pitch": 1.0,
                "thumb_distal": 1.04, "finger_proximal": -1.57,
                "finger_intermediate": -1.74},
        }.get((side, selected_finger), {})
        for role in ("thumb_proximal_yaw", "thumb_proximal_pitch", "thumb_distal"):
            if role in lower and role in values:
                return min(max(values[role], low), high)
        if selected_finger in ("fist", "grasp") or selected_finger in lower:
            if "_proximal_joint" in lower:
                return min(max(values["finger_proximal"], low), high)
            if "_intermediate_joint" in lower:
                return min(max(values["finger_intermediate"], low), high)
    if robot_type == "g1":
        values = {
            ("right", "index"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": -1.0472,
                "thumb_2_joint": 0.0, "finger_0_joint": 1.5708,
                "finger_1_joint": 0.0},
            ("right", "middle"): {
                "thumb_0_joint": 1.0472, "thumb_1_joint": -1.0472,
                "thumb_2_joint": -0.873, "finger_0_joint": 1.5708,
                "finger_1_joint": 0.873},
            ("left", "index"): {
                "thumb_0_joint": -1.0472, "thumb_1_joint": 1.0472,
                "thumb_2_joint": 0.873, "finger_0_joint": -1.5708,
                "finger_1_joint": -0.873},
            ("left", "middle"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": 1.0472,
                "thumb_2_joint": 0.873, "finger_0_joint": -1.5708,
                "finger_1_joint": -0.873},
            ("right", "fist"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": -1.0472,
                "thumb_2_joint": 0.0, "finger_0_joint": 1.5708,
                "finger_1_joint": 1.7453},
            ("left", "fist"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": 1.0472,
                "thumb_2_joint": 0.0, "finger_0_joint": -1.5708,
                "finger_1_joint": -1.7453},
            ("right", "grasp"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": -1.0472,
                "thumb_2_joint": 0.0, "finger_0_joint": 1.5708,
                "finger_1_joint": 0.0},
            ("left", "grasp"): {
                "thumb_0_joint": 0.0, "thumb_1_joint": 1.0472,
                "thumb_2_joint": 0.0, "finger_0_joint": -1.5708,
                "finger_1_joint": 0.0},
        }.get((side, selected_finger), {})
        for role in ("thumb_0_joint", "thumb_1_joint", "thumb_2_joint"):
            if role in lower and role in values:
                return min(max(values[role], low), high)
        if selected_finger in ("fist", "grasp") or selected_finger in lower:
            if "_0_joint" in lower:
                return min(max(values["finger_0_joint"], low), high)
            if "_1_joint" in lower:
                return min(max(values["finger_1_joint"], low), high)
    if robot_type == "h1_2":
        values = {
            ("right", "index"): {
                "thumb_proximal_yaw": 0.6, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.0, "thumb_distal": 0.6,
                "finger_proximal": 1.7, "finger_intermediate": 0.0},
            ("right", "middle"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.25,
                "thumb_intermediate": 0.0, "thumb_distal": 0.6,
                "finger_proximal": 1.7, "finger_intermediate": 0.0},
            ("left", "index"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.4, "thumb_distal": 1.2,
                "finger_proximal": 0.85, "finger_intermediate": 0.85},
            ("left", "middle"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.8, "thumb_distal": 1.2,
                "finger_proximal": 1.7, "finger_intermediate": 0.85},
            ("right", "fist"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.8, "thumb_distal": 1.2,
                "finger_proximal": 1.7, "finger_intermediate": 1.7},
            ("left", "fist"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.8, "thumb_distal": 1.2,
                "finger_proximal": 1.7, "finger_intermediate": 1.7},
            ("right", "grasp"): {
                "thumb_proximal_yaw": 0.6, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.0, "thumb_distal": 0.6,
                "finger_proximal": 1.7, "finger_intermediate": 0.0},
            ("left", "grasp"): {
                "thumb_proximal_yaw": 1.3, "thumb_proximal_pitch": 0.6,
                "thumb_intermediate": 0.4, "thumb_distal": 1.2,
                "finger_proximal": 1.7, "finger_intermediate": 0.0},
        }.get((side, selected_finger), {})
        for role in ("thumb_proximal_yaw", "thumb_proximal_pitch",
                     "thumb_intermediate", "thumb_distal"):
            if role in lower and role in values:
                return min(max(values[role], low), high)
        if selected_finger in ("fist", "grasp") or selected_finger in lower:
            if "_proximal_joint" in lower:
                return min(max(values["finger_proximal"], low), high)
            if "_intermediate_joint" in lower:
                return min(max(values["finger_intermediate"], low), high)
    return high if abs(high) >= abs(low) else low


def _make_pinch_closure(joints, mapping, finger: str, strength: float,
                        robot_type=None, side: str = "right") -> None:
    """Blend the native thumb and selected finger toward a model-specific pinch."""
    if not finger or strength <= 0.0:
        return
    keys = (("thumb", "index", "middle", "ring", "pinky")
            if finger in ("fist", "grasp") else ("thumb", finger))
    for entry in mapping:
        _dim, name, _sign, low, high = entry[:5]
        lower_name = name.lower()
        if not any(key in lower_name for key in keys):
            continue
        endpoint = _pinch_endpoint(
            robot_type, side, finger, name, low, high)
        joints[name] += float(strength) * (endpoint - joints[name])


#: dex 求解器在原装手上「越过接触姿势继续收」的折算，只列实测过头的关节。
#:
#: 2026-12-06 现场遥测（g1 / pickcube，730 帧，``telemetry_02_pickcube_right.jsonl``）：
#:
#: | 关节 | 闭合度（相对 fist）中位 / p95 / 最大 | 单帧最大跳 | 相对 pinch 的滞后 |
#: | --- | --- | --- | --- |
#: | ``thumb_1`` | 1.09 / 4.09 / 4.21 | 3.39（≈48°） | 11 帧（≈0.55 s） |
#: | ``thumb_2`` | 0.49 / 1.20 / 1.47 | 1.30 | 2 帧 |
#: | ``thumb_0`` | 0.15 / 1.00 / 1.00 | 0.94 | 3 帧 |
#: | 食指/中指各轴 | ≤ 1.43 | ≤ 0.49 | 1 帧 |
#:
#: 也就是：操作者拇指还开着一半时，``thumb_1`` 已经走到 fist 的 4 倍（顶在 -1.047 的
#: 限位上），然后一帧之内弹 48° —— 现场就是「拇指总是收得太快、我摊开它还在收」。
#:
#: **但按比例压缩行程是错的**（2026-12-06 第二次现场）：操作者握拳时 ``thumb_1`` 只剩
#: 25% 行程，拇指和食指/中指之间始终留着缝，「完全握拳也抓不住」。要限的是**每帧速率**
#: 而不是范围 —— 见 ``DEX_TRAVEL_SLEW``：慢一点跟，但一直跟到操作者的满行程。
DEX_TRAVEL_GAIN = {}


#: g1 拇指各关节每摄像头帧允许的最大变化量（弧度）。0.18 rad ≈ 10°/帧（20 fps 下
#: 约 0.3 s 走完 fist 行程），既不会「一帧弹 48°」，也不会停在半路。
DEX_TRAVEL_SLEW = {
    "g1": {
        "right_hand_thumb_1_joint": 0.18,
        "right_hand_thumb_2_joint": 0.25,
    },
}


def limit_native_slew(robot_type, side, spec, positions, previous=None):
    """把原装手每帧的变化量限制在 ``DEX_TRAVEL_SLEW`` 以内（范围不压缩）。

    ``previous`` 是上一帧**实际下发的** independent 位置；``None`` 时不限速（首帧）。
    与 ``scale_native_travel`` 的区别：那个压的是行程（到不了满行程），这个只压速率，
    只要操作者保持握拳，几帧之后就收敛到满行程。
    """
    values = np.asarray(positions, dtype=np.float64).copy()
    rates = DEX_TRAVEL_SLEW.get(str(robot_type))
    if not rates or previous is None:
        return values
    prev = np.asarray(previous, dtype=np.float64)
    if prev.shape != values.shape:
        return values
    for slot, name in enumerate(spec.independent_joint_names):
        rate = rates.get(name)
        if rate is None and side == "left":
            # 表里写的是右手名；左手的关节名左右对称，按同样的名字换前缀找。
            rate = rates.get(name.replace("left_hand_", "right_hand_"))
        if rate is None:
            continue
        delta = float(values[slot] - prev[slot])
        if abs(delta) > float(rate):
            values[slot] = prev[slot] + np.sign(delta) * float(rate)
    return values


#: 用操作者的捏合强度给 g1 的拇指把关：手还张开时拇指停在张开姿势。
#:
#: 2026-12-06 现场（``telemetry_06_ballmug_right.jsonl``，589 帧）：操作者请求「张开」
#: 的 233 帧里，g1 的 ``thumb_1`` 中位数已经到 -0.344（fist 是 -0.249），最小 -1.047，
#: ``thumb_2`` 最小 -1.524 —— 也就是「我的大拇指没收，机器人的拇指已经收了」。
#: dex 求解器按指尖位姿反解，g1 的拇指短、朝前，张开姿势附近就已经带着闭合量。
#: 所以这里按操作者的 pinch 强度把拇指行程缩放：强度 0 = 完全张开，达到阈值 = 用 dex 的解。
THUMB_PINCH_GATE = ("thumb_0_joint", "thumb_1_joint", "thumb_2_joint")


def gate_thumb_by_pinch(robot_type, side, spec, positions, strength,
                        threshold=0.35):
    """操作者手还张开时，别让 dex 解出来的拇指先收（g1 专用，别的机器人不动）。

    ``strength`` 是这一帧的 pinch 强度（0 = 摊开，1 = 捏住）；``threshold`` 是判定
    「已经捏住」的强度，超过它就完全采用 dex 的解。返回新数组，不改入参。
    """
    values = np.asarray(positions, dtype=np.float64).copy()
    if str(robot_type) != "g1":
        return values
    reference = np.asarray(spec.q_reference, dtype=np.float64)
    gate = min(1.0, max(0.0, float(strength) / max(1e-6, float(threshold))))
    for slot, name in enumerate(spec.independent_joint_names):
        if not any(name.endswith(suffix) for suffix in THUMB_PINCH_GATE):
            continue
        values[slot] = reference[slot] + gate * (values[slot] - reference[slot])
    return values


def scale_native_travel(robot_type, side, spec, positions):
    """按 ``DEX_TRAVEL_GAIN`` 把 dex 解出来的行程折算回接触姿势（未列出的关节不动）。

    ``positions`` 是原装手的 independent 位置（``spec.independent_joint_names`` 顺序），
    返回同形状的副本；参考点是 ``spec.q_reference``（张开姿势）。
    """
    values = np.asarray(positions, dtype=np.float64).copy()
    gains = DEX_TRAVEL_GAIN.get(str(robot_type))
    if not gains:
        return values
    reference = np.asarray(spec.q_reference, dtype=np.float64)
    for slot, name in enumerate(spec.independent_joint_names):
        target = gains.get(name)
        if target is None and side == "left":
            # 表里写的是右手名；左手的关节名左右对称，按同样的名字换前缀找。
            target = gains.get(name.replace("left_hand_", "right_hand_"))
        if target is None:
            continue
        values[slot] = reference[slot] + float(target) * (values[slot] - reference[slot])
    return values


def build_mapping(robot_type, side, joint_ranges):
    """生成映射表：``[(数据维度, 原装手关节名, 方向, 下限, 上限, 折算), ...]``

    ``方向`` 一般是 ±1；``折算`` 只有 ``NATIVE_CLOSURE_SCALE`` 里列出的维度才不是 1，
    用来把「操作者满行程」折算到「原装手 fist 行程」（见那张表的注释）。
    """
    pref = PREFIX[robot_type][side]

    def sign_of(lo, hi):
        return 1.0 if abs(hi) >= abs(lo) else -1.0

    table = NATIVE_MAP[robot_type]
    scaled = NATIVE_CLOSURE_SCALE.get(robot_type, {})
    out = []
    for dim, sem in DIM_NAMES.items():
        tpl = table.get(sem)
        if tpl is None:
            continue                      # 原装手没有这个自由度
        jn = tpl.format(P=pref)
        if jn not in joint_ranges:
            continue
        lo, hi = joint_ranges[jn]
        sign, scale = scaled.get(dim, (sign_of(lo, hi), 1.0))
        out.append((dim, jn, sign, lo, hi, scale))
    return out


def dropped_dims(robot_type, side, mapping):
    """返回被丢弃的数据维度（原装手没有对应自由度）"""
    del side
    used = {d for d, *_ in mapping}
    return [d for d in DIM_NAMES if d != 0 and d not in used]


def map_dofs(row, mapping, limit_mode='clamp', pinch=None,
             robot_type=None, side='right'):
    """把一帧 17DOF 数据映射成 {关节名: 目标角度}（已按符号与限位处理）

    Args:
        row: (17,) 一帧 L21 可动关节角
        mapping: build_mapping() 的输出
        limit_mode:
          'clamp'   （默认，忠实映射）
                    超出原装手限位的值直接【截断】。语义准确，
                    但数据超出原装手行程时手指会"卡"在限位上。
          'rescale' （视觉辅助，不是真实映射）
                    用 L21 的限位把比例线性映射到原装手的限位：
                    保运动形状、幅度等比缩放，不会卡住。
                    代价：改变了角度语义，报告里必须声明。
                    ⚠️ 实测触发原因：L21 拇指 cmc_pitch 行程 0~1.0，
                       而 H1-2 原装手 thumb_proximal_pitch 只有 -0.1~0.6
                       -> 右撇子有 50% 的帧被截断。

    Returns:
        (joints: dict, n_clipped: int)
    """
    row = np.asarray(row, dtype=np.float64)
    if row.shape != (17,): raise ValueError("Native hand mapping requires 17DOF without placeholder")
    joints, clipped = {}, 0
    for entry in mapping:
        # 5 元组是历史写法（方向里不含折算），6 元组带 NATIVE_CLOSURE_SCALE 的折算。
        d, jn, sg, lo, hi = entry[:5]
        scale = float(entry[5]) if len(entry) > 5 else 1.0
        v = sg * scale * float(row[d - 1])
        if limit_mode == 'rescale' and d in L21_LIMITS:
            l21lo, l21hi = L21_LIMITS[d]
            span = l21hi - l21lo
            v = lo + (v - l21lo) / span * (hi - lo) if span > 1e-9 else lo
            v = min(max(v, lo), hi)
        else:
            if v < lo or v > hi:
                clipped += 1
            v = min(max(v, lo), hi)
        joints[jn] = v
    if pinch is not None:
        finger, strength, _ratio = pinch
        _make_pinch_closure(joints, mapping, finger, strength, robot_type, side)
    return joints, clipped


def coverage(robot_type, side, mapping):
    """覆盖率（可表达自由度 / 17）"""
    del side
    return len(mapping) / float(N_MOVABLE)


class NativeHandAdapter:
    def __init__(self, robot_type, side, joint_ranges, limit_mode="clamp"):
        if robot_type not in NATIVE_MAP or side not in ("left", "right"): raise ValueError("Unknown robot or hand side")
        self.robot_type, self.side = robot_type, side
        self.mapping = build_mapping(robot_type, side, joint_ranges)
        self.limit_mode = limit_mode

    def map(self, dofs: L21HandDOFs, pinch=None):
        if not isinstance(dofs, L21HandDOFs): raise TypeError("NativeHandAdapter requires L21HandDOFs[17]")
        return map_dofs(dofs.values, self.mapping, self.limit_mode, pinch=pinch,
                        robot_type=self.robot_type, side=self.side)


PREFIX = {
    'h1_2':   {'left': 'L_', 'right': 'R_'},
    'gr1_t2': {'left': 'L_', 'right': 'R_'},
    'g1':     {'left': 'left_hand_', 'right': 'right_hand_'},
}

def link_extent(robot_id, link_ids, client):
    """合并若干 link 的 AABB -> (中心, 各轴边长向量)；无有效 link 时返回 (None, None)

    用途：给「手部特写」相机算目标点与距离。
    [注意] 必须用 AABB，不能用关节原点 —— 关节原点只是 link 坐标系原点，
    手指网格可能偏离好几厘米。而且三台机器人的手在【世界】里的方位
    完全不同（实测右手：H1-2 x=+0.36 / GR1-T2 x=-0.19 / G1 x=+0.25），
    用固定 yaw 的相机会把镜头塞进 GR1-T2 的躯干内部，只能拍到面片背面。

    返回 size 用【向量】而不是标量：`--hand both` 时两只手合起来是一个
    横长条（实测 GR1-T2 宽 0.55 m），用最大边长会算错相机距离，
    用对角线长度 |size| 才是稳的。
    """
    import pybullet as p
    lo = np.array([np.inf, np.inf, np.inf])
    hi = np.array([-np.inf, -np.inf, -np.inf])
    for i in link_ids:
        try:
            a, b = p.getAABB(robot_id, i, physicsClientId=client)
        except p.error:
            continue
        lo = np.minimum(lo, np.asarray(a, dtype=float))
        hi = np.maximum(hi, np.asarray(b, dtype=float))
    if not np.isfinite(lo).all():
        return None, None
    return (lo + hi) / 2.0, (hi - lo)

class NativeHandModel:
    """Actual hand subtree, named independent coordinates and URDF mimic rules.

    Generated, geometry-free URDFs are optimization resources, never replacements
    for the displayed whole-body models.
    """

    def __init__(self, robot_type, side, cache_dir=None):
        import copy
        import hashlib
        from pathlib import Path
        import xml.etree.ElementTree as ET
        from teleoperation.paths import ASSETS_ROOT, PROJECT_ROOT, ROBOTS_ROOT
        from teleoperation.robots.specification import ROBOT_SPECS

        if robot_type not in ROBOT_SPECS or side not in ("left", "right"):
            raise ValueError("Unknown native hand")
        self.robot_type, self.side = robot_type, side
        self.source_path = Path(ROBOTS_ROOT) / ROBOT_SPECS[robot_type]["urdf"]
        source = ET.parse(self.source_path).getroot()
        prefix = PREFIX[robot_type][side]
        self.root_link = ({"h1_2": prefix + "hand_base_link",
                           "gr1_t2": side[0] + "_hand_base_link",
                           "g1": prefix + "palm_link"})[robot_type]
        selected, links = [], {self.root_link}
        while True:
            added = [j for j in source.findall("joint") if j not in selected
                     and j.find("parent").get("link") in links]
            if not added:
                break
            selected.extend(added)
            links.update(j.find("child").get("link") for j in added)
        tree = ET.Element("robot", name=f"dex_{robot_type}_{side}")
        for link in source.findall("link"):
            if link.get("name") in links:
                node = copy.deepcopy(link)
                for visual in list(node.findall("visual")) + list(node.findall("collision")):
                    node.remove(visual)
                tree.append(node)
        tree.extend(copy.deepcopy(j) for j in selected)
        active = [j for j in selected if j.get("type") != "fixed"]
        self.joint_names = tuple(j.get("name") for j in active)
        self.independent_names = tuple(j.get("name") for j in active if j.find("mimic") is None)
        expected = {"h1_2": (12, 6), "gr1_t2": (11, 6), "g1": (7, 7)}[robot_type]
        if (len(active), len(self.independent_names)) != expected:
            raise ValueError(f"Unexpected hand topology: {robot_type}/{side}")
        self.limits = {j.get("name"): (float(j.find("limit").get("lower")),
                                       float(j.find("limit").get("upper"))) for j in active}
        velocities = {j.get("name"): float(j.find("limit").get("velocity")) for j in active}
        mimic = {j.get("name"): j.find("mimic").attrib for j in active if j.find("mimic") is not None}
        def relation(name, visiting=()):
            if name in visiting:
                raise ValueError("Cyclic mimic chain")
            if name not in mimic:
                return name, 1., 0.
            rule = mimic[name]
            driver, a, b = relation(rule["joint"], (*visiting, name))
            multiplier, offset = float(rule.get("multiplier", 1)), float(rule.get("offset", 0))
            return driver, a * multiplier, b * multiplier + offset
        self.relations = {name: relation(name) for name in self.joint_names}
        self.bounds = np.array([self.limits[n] for n in self.independent_names], dtype=float)
        self.velocity_limits = np.array([velocities[n] for n in self.independent_names])
        for name, (driver, a, b) in self.relations.items():
            index = self.independent_names.index(driver)
            low, high = self.limits[name]
            if a == 0:
                if not low <= b <= high:
                    raise ValueError("Impossible constant mimic joint")
                continue
            projected = sorted(((low - b) / a, (high - b) / a))
            self.bounds[index, 0] = max(self.bounds[index, 0], projected[0])
            self.bounds[index, 1] = min(self.bounds[index, 1], projected[1])
            self.velocity_limits[index] = min(self.velocity_limits[index], velocities[name] / abs(a))
        if np.any(self.bounds[:, 0] > self.bounds[:, 1]) or np.any(self.velocity_limits <= 0):
            raise ValueError("Infeasible native joint constraints")
        self.fingers = ("thumb", "index", "middle") if robot_type == "g1" else (
            "thumb", "index", "middle", "ring", "pinky")
        self.human_tip_indices = np.array([4, 9, 14, 19, 24][:len(self.fingers)])
        self.tip_frames, self.tip_offsets = [], []
        donor_bytes = b""
        if robot_type != "gr1_t2":
            relative = (f"inspire_hand/inspire_hand_{side}.urdf" if robot_type == "h1_2"
                        else f"unitree_hand/unitree_dex3_{side}.urdf")
            donor = next(
                (
                    candidate
                    for candidate in (
                        ASSETS_ROOT / relative,
                        ASSETS_ROOT / "robots" / relative,
                    )
                    if candidate.is_file()
                ),
                None,
            )
            if donor is None:
                raise FileNotFoundError(
                    f"Native-hand donor URDF not found below {ASSETS_ROOT}: {relative}"
                )
            donor_bytes = donor.read_bytes()
            donor_tree = ET.fromstring(donor_bytes)
        for finger in self.fingers:
            if robot_type == "gr1_t2":
                frame = prefix + finger + "_tip"
                self.tip_frames.append(frame)
                self.tip_offsets.append((frame, np.zeros(3)))
                continue
            node = next(j for j in donor_tree.findall("joint")
                        if j.find("child").get("link") == finger + "_tip")
            parent = node.find("parent").get("link")
            if robot_type == "h1_2":
                parent = prefix + parent
            if parent not in links:
                raise ValueError(f"Tip donor parent is absent: {parent}")
            frame = f"dex_{side}_{finger}_tip"
            fixed = copy.deepcopy(node)
            fixed.set("name", frame + "_joint")
            fixed.find("parent").set("link", parent)
            fixed.find("child").set("link", frame)
            tree.append(ET.Element("link", name=frame))
            tree.append(fixed)
            xyz = np.fromstring(node.find("origin").get("xyz"), sep=" ")
            self.tip_frames.append(frame)
            self.tip_offsets.append((parent, xyz))
        xml = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
        self.config_hash = hashlib.sha256(self.source_path.read_bytes() + donor_bytes + xml).hexdigest()
        directory = Path(cache_dir) if cache_dir else PROJECT_ROOT / "outputs/tmp_dex_native/models"
        directory.mkdir(parents=True, exist_ok=True)
        self.urdf_path = directory / f"{robot_type}_{side}_{self.config_hash[:16]}.urdf"
        if not self.urdf_path.exists():
            self.urdf_path.write_bytes(xml)
        self._kinematics = None

    @property
    def kinematics(self):
        if self._kinematics is None:
            try:
                from dex_retargeting.robot_wrapper import RobotWrapper
            except ImportError as error:
                raise ImportError("Native dex requires the unified environment; see docs/unified-environment.md") from error
            self._kinematics = RobotWrapper(str(self.urdf_path))
        return self._kinematics

    def expand(self, independent):
        values = np.asarray(independent, dtype=float)
        if values.shape != (len(self.independent_names),) or not np.isfinite(values).all():
            raise ValueError("Invalid independent native hand coordinates")
        if np.any(values < self.bounds[:, 0] - 1e-8) or np.any(values > self.bounds[:, 1] + 1e-8):
            raise ValueError("Independent command exceeds coupled joint limits")
        drivers = dict(zip(self.independent_names, np.clip(values, *self.bounds.T)))
        return {name: drivers[driver] * a + b for name, (driver, a, b) in self.relations.items()}

    def positions(self, independent, frames=None):
        robot = self.kinematics
        joints = self.expand(independent)
        robot.compute_forward_kinematics(np.array([joints[n] for n in robot.dof_joint_names]))
        return np.array([robot.get_link_pose(robot.get_link_index(n))[:3, 3]
                         for n in (frames or self.tip_frames)])

    def palm_reference(self):
        from teleoperation.retargeting.hand.native_coordinates import build_palm_basis
        prefix = PREFIX[self.robot_type][self.side]
        suffix = "_0_link" if self.robot_type == "g1" else "_proximal"
        points = self.positions(np.clip(np.zeros(len(self.independent_names)), *self.bounds.T),
                                [self.root_link, prefix + "index" + suffix, prefix + "middle" + suffix])
        return build_palm_basis(points, (0, 1, 2)), float(np.linalg.norm(points[2] - points[0]))

    def bullet_positions(self, p, body, client, independent):
        """Query original whole-body geometry, restoring positions AND velocities."""
        infos = [p.getJointInfo(body, i, physicsClientId=client)
                 for i in range(p.getNumJoints(body, physicsClientId=client))]
        joints = {info[1].decode(): i for i, info in enumerate(infos)}
        links = {info[12].decode(): i for i, info in enumerate(infos)}
        movable = [i for i, info in enumerate(infos) if info[2] != p.JOINT_FIXED]
        saved = p.getJointStates(body, movable, physicsClientId=client)
        try:
            for name, value in self.expand(independent).items():
                p.resetJointState(body, joints[name], value, physicsClientId=client)
            def pose(name):
                state = p.getLinkState(body, links[name], computeForwardKinematics=True, physicsClientId=client)
                return state[4], state[5]
            inverse = p.invertTransform(*pose(self.root_link))
            result = []
            for name, offset in self.tip_offsets:
                world = p.multiplyTransforms(*pose(name), offset, [0, 0, 0, 1])
                result.append(p.multiplyTransforms(*inverse, *world)[0])
            return np.array(result)
        finally:
            for index, state in zip(movable, saved):
                p.resetJointState(body, index, state[0], targetVelocity=state[1], physicsClientId=client)
