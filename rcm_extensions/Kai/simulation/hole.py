"""The hole in the plate: centre c (the remote centre of motion) and the plate normal.

calib/hole.yaml uses the format of hole_calibration/README.md: centre_base_m, plate_normal_base (unit, up).
The hole is a funnel (CAD): narrowest (diameter) at the plate's bottom face, rounded with radius `fillet` up to the
top face. c is the centre of the narrowest section, so the plate spans 0 .. thickness above c.
"""
from pathlib import Path

import numpy as np
import yaml

import config as C


class Hole:
    def __init__(self, centre, normal, diameter=C.HOLE_DIAMETER, thickness=C.PLATE_THICKNESS, fillet=C.HOLE_FILLET):
        self.centre = np.asarray(centre, float)
        n = np.asarray(normal, float)
        self.normal = n / np.linalg.norm(n)
        self.diameter, self.thickness, self.fillet = diameter, thickness, fillet

    @staticmethod
    def load(path):
        d = yaml.safe_load(Path(path).read_text())
        return Hole(d["centre_base_m"], d["plate_normal_base"])

    def axis_distance(self, p, z):
        """Distance of the line through p along z (the pen axis) from the hole centre."""
        r = self.centre - np.asarray(p, float)
        return float(np.linalg.norm(r - (r @ z) * z))

    def clearance(self, tilt, shaft_diameter):
        """Room per side between the tilted shaft and the funnel hole edge."""
        t = abs(tilt)
        if self.fillet <= 0:
            return self.diameter / 2 * np.cos(t) - self.thickness / 2 * np.sin(t) - shaft_diameter / 2
        h = np.linspace(0.0, self.thickness, 201)
        k = np.minimum(h, self.fillet)
        radius = self.diameter / 2 + self.fillet - np.sqrt(self.fillet ** 2 - k ** 2)
        side = h * np.tan(t) + shaft_diameter / 2 / np.cos(t)
        return float((radius - side).min() * np.cos(t))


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
