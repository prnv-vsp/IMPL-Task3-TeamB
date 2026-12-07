"""The board frame (from the TASK2 repo, impedance_sim/board.py, trimmed).

calib/board.yaml holds T_base_drawing: 4x4, origin = marker 0, x -> marker 1, z = board normal (up),
and marker_centres_base: {0..3: [x, y, z]} in the robot base frame.
"""
from pathlib import Path

import numpy as np
import yaml


class Board:
    def __init__(self, T_base_drawing, corners):
        T = np.asarray(T_base_drawing, float)
        self.R, self.origin = T[:3, :3], T[:3, 3]
        self.normal = self.R[:, 2]
        self.corners = np.asarray(corners, float)

    @staticmethod
    def load(path):
        d = yaml.safe_load(Path(path).read_text())
        mc = d["marker_centres_base"]
        return Board(d["T_base_drawing"], [mc[k] for k in sorted(mc, key=int)])

    # board (u, v, height) <-> base frame
    def to_base(self, u, v, h=0.0):
        return self.origin + self.R @ np.array([u, v, h], float)

    def to_board(self, p_base):
        return self.R.T @ (np.asarray(p_base, float) - self.origin)

    def height(self, p_base):
        return float(self.normal @ (np.asarray(p_base, float) - self.origin))

    def extent(self, margin):
        """(u0, u1, v0, v1): the marker centres + margin, in the board frame."""
        cu, cv = np.array([self.to_board(p)[:2] for p in self.corners]).T
        return cu.min() - margin, cu.max() + margin, cv.min() - margin, cv.max() + margin

    def centre(self):
        return self.corners.mean(0)

    def pen_down_rotation(self):
        """Tool orientation with the pen pointing into the board (tool z = -normal)."""
        return self.R @ np.diag([1.0, -1, -1])
