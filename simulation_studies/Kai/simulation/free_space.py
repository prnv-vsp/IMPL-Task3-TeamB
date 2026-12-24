"""A planar circle trajectory for testing Cartesian tracking without an RCM constraint."""
from __future__ import annotations

import numpy as np

from board import Board


class FreeSpaceCirclePlan:
    def __init__(self, board: Board, app_board, circle, speed: float, height: float):
        from rcmdraw.robot.plans import PathPlan

        self.board = board
        self.height = height
        self.rotation = board.pen_down_rotation()
        points = np.asarray(circle.points, dtype=float)
        u, v = app_board.to_drawing(points[:, 0], points[:, 1])
        virtual_points = np.column_stack((u, v, np.zeros_like(u)))
        self.path = PathPlan(self.rotation, self.rotation, ramp_s=0.0)
        self.path.smooth(virtual_points, speed, stroke=0)
        self.duration = self.path.duration

    def __call__(self, time: float):
        virtual, _, force = self.path(time)
        position = self.board.to_base(virtual[0], virtual[1], self.height)
        return position, self.rotation, force

    def virtual_at(self, time: float):
        virtual, _, force = self.path(time)
        return virtual, force

    def stroke_at(self, time: float) -> int:
        return self.path.stroke_at(time)


class RcmCirclePlan:
    def __init__(self, geometry, app_board, circle, speed: float, lift: float):
        from rcmdraw.robot.plans import PathPlan

        points = np.asarray(circle.points, dtype=float)
        u, v = app_board.to_drawing(points[:, 0], points[:, 1])
        self.virtual_points = np.column_stack((u, v, np.full_like(u, lift)))
        self.path = PathPlan(np.eye(3), np.eye(3), ramp_s=0.0)
        self.path.smooth(self.virtual_points, speed, stroke=0)
        self.duration = self.path.duration
        self.geometry = geometry

    def __call__(self, time: float):
        virtual, _, force = self.path(time)
        pose = self.geometry.pose(*virtual)
        return pose[:3, 3], pose[:3, :3], force

    def virtual_at(self, time: float):
        virtual, _, force = self.path(time)
        return virtual, force

    def stroke_at(self, time: float) -> int:
        return self.path.stroke_at(time)
