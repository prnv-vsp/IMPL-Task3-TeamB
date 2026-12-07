"""The hole in the plate: centre c (the remote centre of motion) and the plate normal.

calib/hole.yaml uses the format proposed in hole_calibration/README.md:
centre_base_m (middle of the plate thickness), plate_normal_base (unit, up).
"""
from pathlib import Path

import numpy as np
import yaml

import config as C


class Hole:
    def __init__(self, centre, normal, diameter=C.HOLE_DIAMETER, thickness=C.PLATE_THICKNESS):
        self.centre = np.asarray(centre, float)
        n = np.asarray(normal, float)
        self.normal = n / np.linalg.norm(n)
        self.diameter, self.thickness = diameter, thickness

    @staticmethod
    def load(path):
        d = yaml.safe_load(Path(path).read_text())
        return Hole(d["centre_base_m"], d["plate_normal_base"])

    def axis_distance(self, p, z):
        """Distance of the line through p along z (the pen axis) from the hole centre."""
        r = self.centre - np.asarray(p, float)
        return float(np.linalg.norm(r - (r @ z) * z))

    def room(self, tilt, shaft_diameter):
        """Gap left in the hole for a shaft at this tilt (rad) from the plate normal: < 0 means it jams."""
        return self.diameter * np.cos(tilt) - self.thickness * np.sin(tilt) - shaft_diameter


def rot_min(a, b):
    """Smallest rotation taking unit vector a onto unit vector b (Rodrigues)."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-12:
        raise ValueError("opposite vectors")
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rcm_pose(hole, q, lift, R_ref):
    """Pen tip pose (p, R) with the pen axis through the hole centre (docs/PLAN.md).

    q      board point of the tip (base frame);  lift  retraction along the pen axis (0: on the board)
    R_ref  tool orientation pointing straight into the board; its z axis is the pen direction
    """
    u = np.asarray(q, float) - hole.centre
    u /= np.linalg.norm(u)
    return q - lift * u, rot_min(R_ref[:, 2], u) @ R_ref
