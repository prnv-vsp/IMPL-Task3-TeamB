"""Remote centre of motion (RCM): the pen axis always passes through the hole centre c.

The pen is rigid in a long extension and passes through a fixed hole in a plate above the board. A tip position on
the board therefore fixes the pen direction; only the roll about the pen axis is free. Motions are planned in
virtual coordinates (u, v, lift):

    u, v   board point in the drawing frame (m, origin marker 0, see rcmdraw.board)
    lift   retraction along the pen axis (m): 0 = tip on the board, > 0 = pulled back through the hole,
           < 0 = pressed into the board along the axis

and turned into a pose only at the end:

    q   = board point (u, v) in the base frame
    a   = (q - c) / |q - c|               pen direction, from c towards the tip
    p   = q - lift * a                    tip
    R   = Rot_min(-n_board -> a) @ R_ref  smallest rotation from the reference orientation (pen perpendicular to the
                                          board): the roll about the axis stays continuous, no jumps
    O_T_EE = [R | p]                      EE = pen tip, z axis along the pen towards the tip

So every planned pose passes through c by construction. All lengths in metres, angles in radians.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


# Called every tick of the 1 kHz loop: written out for 3-vectors (np.cross / np.linalg.norm / np.eye cost several
# microseconds each on such tiny arrays; the loop must answer the robot well within 1 ms).
def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = math.sqrt(float(v @ v))
    if n < 1e-12:
        raise ValueError("Zero vector has no direction.")
    return v / n


def min_rotation(a, b) -> np.ndarray:
    """The smallest rotation that turns direction a onto direction b (3x3)."""
    a, b = _unit(a), _unit(b)
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    c = a0 * b0 + a1 * b1 + a2 * b2
    if c < -1 + 1e-9:                                   # opposite: turn 180 deg about any axis normal to a
        k = _unit(np.cross(a, [1.0, 0, 0]) if abs(a0) < 0.9 else np.cross(a, [0, 1.0, 0]))
        return 2 * np.outer(k, k) - np.eye(3)
    x, y, z = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0          # v = a x b
    f = 1.0 / (1.0 + c)                                 # R = I + [v]x + [v]x^2 / (1 + c)
    return np.array([[1 - f * (y * y + z * z), -z + f * x * y, y + f * x * z],
                     [z + f * x * y, 1 - f * (x * x + z * z), -x + f * y * z],
                     [-y + f * x * z, x + f * y * z, 1 - f * (x * x + y * y)]])


def axis_distance(T, c) -> float:
    """Distance of the point c from the tool axis (z axis of the pose T through its origin): the RCM error."""
    T = np.asarray(T, float)
    z, p = T[:3, 2], T[:3, 3]
    d = np.asarray(c, float) - p
    e = d - float(d @ z) * z
    return math.sqrt(float(e @ e))


def hole_clearance(tilt, diameter, thickness, shaft_diameter, fillet=0.0) -> float:
    """Room left between the shaft and the hole edge (m, per side) for a shaft tilted by `tilt` against the hole
    axis, its axis through the hole centre c.

    fillet = 0: a straight hole, c mid-plate. The tightest spot is a plate face in the tilt plane: seen from the
    shaft the hole is  diameter * cos(tilt) - thickness * sin(tilt)  wide there.
    fillet > 0: a funnel (our printed plate): narrowest (`diameter`) at the bottom face, the edge rounded with
    radius `fillet` up to the top face; c at the narrowest section. Checked on horizontal sections through the plate.
    """
    t = abs(tilt)
    if fillet <= 0:
        return diameter / 2 * np.cos(t) - thickness / 2 * np.sin(t) - shaft_diameter / 2
    h = np.linspace(0.0, thickness, 201)                       # height above the narrowest section
    k = np.minimum(h, fillet)
    radius = diameter / 2 + fillet - np.sqrt(fillet ** 2 - k ** 2)
    side = h * np.tan(t) + shaft_diameter / 2 / np.cos(t)      # shaft's outer side in the section, from the axis
    return float((radius - side).min() * np.cos(t))


def max_tilt(diameter, thickness, shaft_diameter, clearance=0.0, fillet=0.0) -> float:
    """The largest tilt that leaves `clearance` per side (inverse of hole_clearance). 0 if not even upright."""
    R, h, r = diameter / 2, thickness / 2, shaft_diameter / 2 + clearance
    if r > R:
        return 0.0
    if fillet <= 0:
        phi = np.arctan2(h, R)
        return float(max(np.arccos(min(r / np.hypot(R, h), 1.0)) - phi, 0.0))
    lo, hi = 0.0, np.pi / 2 - 1e-6                             # clearance falls with the tilt: bisect
    for _ in range(60):
        mid = (lo + hi) / 2
        if hole_clearance(mid, diameter, thickness, shaft_diameter, fillet) >= clearance:
            lo = mid
        else:
            hi = mid
    return float(lo)


# ---------------------------------------------------------------- hole
@dataclass
class Hole:
    """The hole in the plate, in the robot base frame."""
    centre: np.ndarray                     # c (m): mid-plate; with a fillet the centre of the narrowest section
    normal: np.ndarray | None = None       # plate normal, pointing up; None: same as the board normal
    diameter: float = 0.021                # narrowest diameter
    thickness: float = 0.0                 # plate thickness (m); 0 if not measured yet
    fillet: float = 0.0                    # radius of the rounded top edge (m); 0: straight hole
    uncertainty: float = 0.0               # how far the true centre may be from `centre` (m)
    source: str = ""

    @property
    def top(self) -> float:
        """Plate top face above c (m)."""
        return self.thickness if self.fillet > 0 else self.thickness / 2

    @property
    def bottom(self) -> float:
        """Plate bottom face above c (m, <= 0)."""
        return 0.0 if self.fillet > 0 else -self.thickness / 2

    def clearance(self, tilt, shaft_diameter) -> float:
        return hole_clearance(tilt, self.diameter, self.thickness, shaft_diameter, self.fillet)

    def max_tilt(self, shaft_diameter, clearance=0.0) -> float:
        return max_tilt(self.diameter, self.thickness, shaft_diameter, clearance, self.fillet)

    @classmethod
    def from_yaml(cls, path_or_dict, setup: dict | None = None, board=None) -> "Hole":
        """Read the hole calibration (see hole_calibration/README.md); `setup` is config/rcm_setup.yaml
        (diameter, plate thickness, fillet) for what the calibration file does not give. Instead of centre_base_m
        the file may give the centre relative to the board (centre_on_board_mm: middle or [x, y] in board mm,
        height_above_board_mm): `board` (the calibrated BoardGeometry) turns it into the base frame."""
        import yaml
        d = path_or_dict
        source = "hole calibration"
        if not isinstance(d, dict):
            source = str(d)
            d = yaml.safe_load(Path(d).read_text())
        if not isinstance(d, dict) or ("centre_base_m" not in d and "centre_on_board_mm" not in d):
            raise ValueError("Not a hole calibration: no centre_base_m (or centre_on_board_mm).")
        hole_setup = (setup or {}).get("hole", {}) or {}
        mm = lambda v: None if v is None else float(v) / 1000.0
        n = d.get("plate_normal_base")
        if "centre_base_m" in d:
            centre = np.asarray(d["centre_base_m"], float)
        else:                                             # relative to the board: needs its calibration
            if board is None or board.T_base_drawing is None:
                raise ValueError("This hole file gives the centre relative to the board (centre_on_board_mm): "
                                 "calibrate the board first (Board tab).")
            xy = d["centre_on_board_mm"]
            h = d.get("height_above_board_mm")
            if h is None or float(h) <= 0:
                raise ValueError("centre_on_board_mm needs height_above_board_mm > 0.")
            nb = np.asarray(board.T_base_drawing, float)[:3, 2]                # board normal, up
            if xy == "middle":                  # the middle of the area the 4 markers span (their mean)
                centre = board.marker_middle_base() + float(h) / 1000.0 * nb
            else:
                centre = board.to_base(float(xy[0]), float(xy[1]), float(h) / 1000.0)
            if n is None:
                n = nb                                                         # plate parallel to the board
        return cls(centre=centre,
                   normal=_unit(n) if n is not None else None,
                   diameter=mm(d.get("diameter_mm", hole_setup.get("diameter_mm", 21.0))),
                   thickness=mm(d.get("plate_thickness_mm", hole_setup.get("plate_thickness_mm"))) or 0.0,
                   fillet=mm(d.get("fillet_mm", hole_setup.get("fillet_mm"))) or 0.0,
                   uncertainty=mm(d.get("uncertainty_mm", 0.0)) or 0.0,
                   source=str(d.get("source", source)))


# ---------------------------------------------------------------- geometry
@dataclass
class RcmGeometry:
    """Board frame + hole + reference orientation: maps (u, v, lift) to tool-tip poses through the hole."""
    T_board: np.ndarray                    # 4x4 drawing frame in the base frame (z = board normal, up)
    hole: Hole
    R_ref: np.ndarray                      # EE orientation with the pen perpendicular to the board (z = -board normal)

    def __post_init__(self):
        self.T_board = np.asarray(self.T_board, float)
        self.R_ref = np.asarray(self.R_ref, float)
        if not np.allclose(self.R_ref[:3, 2], -self.n_board, atol=1e-6):
            raise ValueError("R_ref must point the pen (EE z) along the negative board normal.")
        if self.height <= 0:
            raise ValueError("The hole centre is not above the board.")

    @classmethod
    def build(cls, T_board, hole: Hole, R_start=None) -> "RcmGeometry":
        """R_ref from a start orientation (e.g. the home pose): its roll is kept, only the pen is made
        perpendicular to the board. Without one: EE x along the board's u axis."""
        T_board = np.asarray(T_board, float)
        down = -T_board[:3, 2]
        if R_start is None:
            R_ref = np.column_stack([T_board[:3, 0], -T_board[:3, 1], down])
        else:
            R_start = np.asarray(R_start, float)
            R_ref = min_rotation(R_start[:3, 2], down) @ R_start
        return cls(T_board, hole, R_ref)

    # ---- board
    @property
    def n_board(self) -> np.ndarray:
        return self.T_board[:3, 2]

    @property
    def n_plate(self) -> np.ndarray:
        return self.hole.normal if self.hole.normal is not None else self.n_board

    @property
    def c(self) -> np.ndarray:
        return np.asarray(self.hole.centre, float)

    @property
    def height(self) -> float:
        """Hole centre above the board (m)."""
        return float((self.c - self.T_board[:3, 3]) @ self.n_board)

    @property
    def centre_uv(self) -> tuple[float, float]:
        """The board point straight below the hole (centre of the drawing circle)."""
        u, v, _ = self.T_board[:3, :3].T @ (self.c - self.T_board[:3, 3])
        return float(u), float(v)

    def board_point(self, u, v) -> np.ndarray:
        return self.T_board[:3, 3] + self.T_board[:3, :3] @ np.array([u, v, 0.0])

    def radius(self, u, v) -> float:
        """Distance on the board from the point below the hole (m)."""
        cu, cv = self.centre_uv
        return float(np.hypot(u - cu, v - cv))

    # ---- pen
    def direction(self, u, v) -> np.ndarray:
        """Pen direction for the tip at board point (u, v): from c towards the tip."""
        return _unit(self.board_point(u, v) - self.c)

    def insertion(self, u, v) -> float:
        """Distance from c to the tip on the board along the pen (m)."""
        d = self.board_point(u, v) - self.c
        return math.sqrt(float(d @ d))

    def tilt(self, u, v) -> float:
        """Angle of the pen against the board normal."""
        return float(np.arccos(np.clip(-self.direction(u, v) @ self.n_board, -1.0, 1.0)))

    def tilt_in_hole(self, u, v) -> float:
        """Angle of the pen against the hole axis (plate normal): what the hole clearance depends on."""
        return float(np.arccos(np.clip(-self.direction(u, v) @ self.n_plate, -1.0, 1.0)))

    def rotation(self, u, v) -> np.ndarray:
        return min_rotation(-self.n_board, self.direction(u, v)) @ self.R_ref

    def tip(self, u, v, lift) -> np.ndarray:
        return self.board_point(u, v) - lift * self.direction(u, v)

    def pose(self, u, v, lift) -> np.ndarray:
        """4x4 tool-tip pose (O_T_EE with EE = pen tip) for the virtual coordinates (u, v, lift)."""
        T = np.eye(4)
        T[:3, :3] = self.rotation(u, v)
        T[:3, 3] = self.tip(u, v, lift)
        return T

    def pose_at_tip(self, p) -> np.ndarray:
        """4x4 tool-tip pose with the tip at p (base frame) and the pen axis through the hole centre c."""
        p = np.asarray(p, float)
        T = np.eye(4)
        T[:3, :3] = min_rotation(-self.n_board, _unit(p - self.c)) @ self.R_ref
        T[:3, 3] = p
        return T

    def lift_out(self, above_plate: float) -> float:
        """Lift at the centre that puts the tip `above_plate` over the plate's top face (pen out of the hole)."""
        return self.height + self.hole.top + above_plate


# ---------------------------------------------------------------- workspace
@dataclass
class Limits:
    circle_diameter: float = 0.200         # drawing circle on the board around the point below the hole (m)
    shaft_diameter: float | None = None    # extension where it passes the hole (m); None: not checked
    min_clearance: float = 0.0001          # room to keep between shaft and hole edge, beyond the hole uncertainty
    pen_length: float | None = None        # flange -> tip (m); None: flange height not checked
    flange_above_plate: float = 0.030      # flange this far above the plate's top face


def check(geom: RcmGeometry, limits: Limits, uvl, max_report: int = 5) -> list[str]:
    """Problems of the virtual points uvl (N x 3: u, v, lift) against the drawing circle, the hole and the
    flange height. Empty list: all fine. Each kind of problem is reported once, at its worst point."""
    uvl = np.atleast_2d(np.asarray(uvl, float))
    worst: dict[str, tuple[float, str]] = {}

    def bad(kind, score, text):
        if kind not in worst or score > worst[kind][0]:
            worst[kind] = (score, text)

    r_max = limits.circle_diameter / 2
    t_hole = (geom.hole.max_tilt(limits.shaft_diameter, limits.min_clearance + geom.hole.uncertainty)
              if limits.shaft_diameter else None)
    plate_top = geom.hole.top
    for u, v, lift in uvl:
        r = geom.radius(u, v)
        if r > r_max + 1e-6:
            bad("circle", r, f"outside the drawing circle: {r * 2000:.0f} mm diameter > {r_max * 2000:.0f} mm")
        a = geom.direction(u, v)
        p = geom.board_point(u, v) - lift * a
        in_hole_or_above = (p - geom.c) @ geom.n_plate > geom.hole.bottom - 0.002
        if in_hole_or_above and r > 0.0005:
            bad("upright", r, f"the pen tip is at the plate but the pen is tilted ({r * 1000:.1f} mm off centre): "
                              "insert and pull out only upright below the hole")
        th = geom.tilt_in_hole(u, v)
        if t_hole is not None and th > t_hole + 1e-9:
            bad("hole", th, f"tilt {np.degrees(th):.1f}° > {np.degrees(t_hole):.1f}°: the shaft gets closer than "
                            f"{(limits.min_clearance + geom.hole.uncertainty) * 1000:.1f} mm to the hole edge")
        if limits.pen_length is not None:
            flange = p - limits.pen_length * a
            above = float((flange - geom.c) @ geom.n_plate) - plate_top
            if above < limits.flange_above_plate:
                bad("flange", -above, f"flange only {above * 1000:.0f} mm above the plate "
                                      f"(< {limits.flange_above_plate * 1000:.0f} mm)")
        if lift < -0.010:
            bad("press", -lift, f"pen pressed {-lift * 1000:.1f} mm into the board along its axis")
    return [text for _, text in worst.values()][:max_report]
