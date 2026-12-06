import numpy as np
import pybullet as p
from .base import BaseTask
from .registry import register_task


UPREARCUP_MAX_TILT_DEG = 30.0


def cylinder_tilt_from_vertical_deg(orientation) -> float:
    """Angle between the cylinder's local +Z axis and world +Z."""
    rotation = np.asarray(
        p.getMatrixFromQuaternion(orientation), dtype=float).reshape(3, 3)
    return float(np.degrees(np.arccos(
        np.clip(abs(float(rotation[2, 2])), -1.0, 1.0))))


@register_task('pushcube')
class PushCube(BaseTask):
    """将方块推到蓝色目标区域"""
    def _load_objects(self):
        self.load_fixed_table()
        self.load_box('cube', [0.03, 0.03, 0.03], [0, 0, 0],
                      color=[0.8, 0.4, 0.2, 1.0], mass=0.1, friction=0.4)
        # 目标区域
        self.target_center = np.array([0.3, 0.3, 0.43])
        self.load_box('target', [0.05, 0.05, 0.005], self.target_center,
                      color=[0.2, 0.4, 0.8, 0.5], mass=0)

    def _set_initial_positions(self):
        p.resetBasePositionAndOrientation(
            self.objects['cube'], [0.5, -0.2, 0.43], [0, 0, 0, 1],
            physicsClientId=self.client)

    def check_success(self) -> bool:
        return self._distance_between('cube', 'target') < self.pos_threshold


@register_task('pickcube')
class PickCube(BaseTask):
    """拿起方块并放下（提升>15cm）"""
    def _load_objects(self):
        self.load_fixed_table()
        # 4 cm matches the native pinch envelope.  The previous 6 cm cube was
        # almost as wide as the fully open thumb-index span.
        cube = self.load_box('cube', [0.02, 0.02, 0.02], [0, 0, 0],
                             color=[0.9, 0.5, 0.1, 1.0], mass=0.04,
                             friction=1.2)
        p.changeDynamics(cube, -1, linearDamping=0.2, angularDamping=0.5,
                         physicsClientId=self.client)

    def _set_initial_positions(self):
        p.resetBasePositionAndOrientation(
            self.objects['cube'], [0.5, 0, 0.43], [0, 0, 0, 1],
            physicsClientId=self.client)

    def check_success(self) -> bool:
        pos = self.get_object_position('cube')
        table = self.objects.get('table')
        if table is None:
            return False
        _table_low, table_high = p.getAABB(table, physicsClientId=self.client)
        # Keep the intended roughly 15 cm lift relative to the support surface.
        return pos[2] > float(table_high[2]) + 0.18


@register_task('pickplacecube')
class PickPlaceCube(BaseTask):
    """拿起方块放到盘子上。

    成功判据（2026-12-06 现场改）：**方块必须静置在盘面上**。原来用的是
    ``_is_above(cube, plate, 0.05)``（xy 距盘心 <5 cm 且 z 比盘高），于是「把方块
    举在盘正上方不动」也算成功 —— 现场指出那不是「放下去」。
    """
    #: 方块中心距盘心的水平容差（米）。盘半径 0.08、方块半宽 0.02。
    PLACE_XY_TOLERANCE_M = 0.06
    #: 静置高度带（米）：盘顶 + 方块半宽上下这么多都算「落在盘面上」。
    PLACE_REST_Z_BAND_M = 0.02
    #: 静置速度上限（米/秒）：还在地上弹、或被手带着走都不算放下。
    PLACE_REST_SPEED_M_S = 0.05
    CUBE_HALF_EXTENT_M = 0.02
    PLATE_HALF_HEIGHT_M = 0.005

    def _load_objects(self):
        self.load_fixed_table()
        cube = self.load_box('cube', [0.02, 0.02, 0.02], [0, 0, 0],
                             color=[0.9, 0.5, 0.1, 1.0], mass=0.04,
                             friction=1.2)
        p.changeDynamics(cube, -1, linearDamping=0.2, angularDamping=0.5,
                         physicsClientId=self.client)
        # 盘子
        self.load_cylinder('plate', 0.08, 0.01, [0, 0, 0],
                           color=[0.9, 0.9, 0.9, 1.0], mass=0.05, friction=0.6)

    def _set_initial_positions(self):
        p.resetBasePositionAndOrientation(
            self.objects['cube'], [0.5, -0.2, 0.43], [0, 0, 0, 1],
            physicsClientId=self.client)
        p.resetBasePositionAndOrientation(
            self.objects['plate'], [0.3, 0.3, 0.42], [0, 0, 0, 1],
            physicsClientId=self.client)

    def resting_on_plate(self) -> bool:
        """方块是否已经静止地落在盘面上（不含「举着」）。"""
        cube = np.asarray(self.get_object_position('cube'), dtype=float)
        plate = np.asarray(self.get_object_position('plate'), dtype=float)
        if float(np.linalg.norm(cube[:2] - plate[:2])) > self.PLACE_XY_TOLERANCE_M:
            return False
        rest_z = float(plate[2]) + self.PLATE_HALF_HEIGHT_M + self.CUBE_HALF_EXTENT_M
        if abs(float(cube[2]) - rest_z) > self.PLACE_REST_Z_BAND_M:
            return False
        try:
            linear, _angular = p.getBaseVelocity(
                self.objects['cube'], physicsClientId=self.client)
        except (AttributeError, KeyError, TypeError, p.error):
            return False
        return float(np.linalg.norm(np.asarray(linear, dtype=float))) <= (
            self.PLACE_REST_SPEED_M_S)

    def check_success(self) -> bool:
        return self.resting_on_plate()


@register_task('uprearcup')
class UpRearCup(BaseTask):
    """拿起杯子并竖直放置"""
    def _load_objects(self):
        self.load_fixed_table()
        # 杯子：一个圆柱体
        self.load_cylinder('cup', 0.04, 0.1, [0, 0, 0],
                           color=[0.3, 0.7, 0.3, 1.0], mass=0.08, friction=0.5)

    def _set_initial_positions(self):
        # 杯子侧放（绕Y轴旋转90度）
        p.resetBasePositionAndOrientation(
            self.objects['cup'], [0.5, 0, 0.43],
            p.getQuaternionFromEuler([0, np.pi / 2, 0]),
            physicsClientId=self.client)

    def check_success(self) -> bool:
        _, orn = self.get_object_pose('cup')
        table_high = p.getAABB(
            self.objects['table'], physicsClientId=self.client)[1]
        return (
            cylinder_tilt_from_vertical_deg(orn)
            <= UPREARCUP_MAX_TILT_DEG
            and self.get_object_position('cup')[2] > table_high[2] + 0.02)


@register_task('balltrashcan')
class BallTrashCan(BaseTask):
    """拿起球放入垃圾桶"""
    def _load_objects(self):
        self.load_fixed_table()
        self.load_sphere('ball', 0.03, [0, 0, 0],
                         color=[1.0, 0.2, 0.2, 1.0], mass=0.03, friction=0.5)
        # 真正的开口容器；实心圆柱会让球只能落在顶面并滚走。
        self.load_hollow_cylinder(
            'trashcan', 0.09, 0.15, [0, 0, 0],
            color=[0.3, 0.3, 0.3, 1.0], mass=0.0, friction=0.5,
            wall_thickness=0.008, bottom_thickness=0.008)

    def _set_initial_positions(self):
        p.resetBasePositionAndOrientation(
            self.objects['ball'], [0.5, -0.3, 0.43], [0, 0, 0, 1],
            physicsClientId=self.client)
        p.resetBasePositionAndOrientation(
            self.objects['trashcan'], [0.6, 0.4, 0.42], [0, 0, 0, 1],
            physicsClientId=self.client)

    def check_success(self) -> bool:
        p_ball = self.get_object_position('ball')
        p_can = self.get_object_position('trashcan')
        xy_dist = np.linalg.norm(p_ball[:2] - p_can[:2])
        return xy_dist < 0.04 and p_ball[2] < p_can[2] + 0.08
