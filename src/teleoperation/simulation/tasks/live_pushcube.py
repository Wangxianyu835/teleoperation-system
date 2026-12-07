"""Right-hand pushing practice for the native LTA and FFG control scene."""

import numpy as np

from .base import BaseTask


# World coordinates for each fixed-base model: cube x, lane y, table top z, goal x.
_LAYOUTS = {
    'h1_2': (0.34, -0.21, 0.70, 0.44),
    'gr1_t2': (0.23, -0.16, 0.68, 0.305),
    'g1': (0.22, -0.12, 0.54, 0.32),
}
_CUBE_HALF = 0.03
_GOAL_RADIUS = 0.045
_GOAL_HOLD_S = 0.35


class LivePushCube(BaseTask):
    def __init__(self, backend):
        self.p, client, robot = backend.bullet_binding
        super().__init__(client)
        self.set_robot(robot)
        x, y, top, goal_x = _LAYOUTS[backend.robot_id]
        self.start_position = (x, y, top + _CUBE_HALF)
        self.goal_position = (goal_x, y, top + _CUBE_HALF)
        self.reset()
        if backend.scene.gui:
            self.p.resetDebugVisualizerCamera(
                1.15, 55, -25, [x, y * 0.6, top + 0.23], physicsClientId=self.client,
            )

    def _load_objects(self):
        x, y, z = self.start_position
        top = z - _CUBE_HALF
        self.load_fixed_table([x + 0.17, y, top - 0.02], [0.23, 0.27, 0.02])
        self.load_box('cube', [_CUBE_HALF] * 3, self.start_position,
                      color=[0.92, 0.43, 0.10, 1.], mass=0.10, friction=0.4)
        # The marker is visual only so it cannot snag or bounce the cube.
        visual = self.p.createVisualShape(
            self.p.GEOM_CYLINDER, radius=_GOAL_RADIUS, length=0.002,
            rgbaColor=[0.13, 0.42, 0.94, 1.], physicsClientId=self.client,
        )
        self.objects['target'] = self.p.createMultiBody(
            baseVisualShapeIndex=visual, basePosition=(*self.goal_position[:2], top + 0.001),
            physicsClientId=self.client,
        )

    def _set_initial_positions(self):
        self.elapsed_s = self.in_goal_s = 0.
        self.completion_s = None
        self.cube_position = np.asarray(self.start_position)

    def check_success(self):
        x, y, z = self.cube_position
        gx, gy, gz = self.goal_position
        return np.hypot(x - gx, y - gy) <= _GOAL_RADIUS and abs(z - gz) <= 0.015

    def observe(self, dt):
        self.elapsed_s += dt
        self.cube_position = self.get_object_position('cube')
        if self.completion_s is not None:
            return False
        self.in_goal_s = self.in_goal_s + dt if self.check_success() else 0.
        if self.in_goal_s < _GOAL_HOLD_S:
            return False
        self.completion_s = self.elapsed_s
        self.success = True
        self.p.changeVisualShape(self.objects['target'], -1, rgbaColor=[0.12, 0.75, 0.28, 1.],
                                 physicsClientId=self.client)
        return True

    def summary(self):
        return {
            'name': 'pushcube',
            'success': self.success,
            'completion_s': self.completion_s,
            'simulation_s': self.elapsed_s,
            'start_xyz_m': self.start_position,
            'goal_xyz_m': self.goal_position,
            'final_xyz_m': self.cube_position.tolist(),
            'final_distance_xy_m': float(np.linalg.norm(self.cube_position[:2] - self.goal_position[:2])),
        }
