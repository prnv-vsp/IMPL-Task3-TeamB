"""Strokes (board mm) -> motion plan through the hole.

The plan is built in virtual coordinates (u, v, lift) with EraseBot's PathPlan (min-jerk moves, SmoothPath with
rounded corners and no velocity jumps) and turned into tool-tip poses with rcm.RcmGeometry.pose at the end. So the
pen axis passes through the hole centre at every instant of the virtual part.

    approach   start pose -> pen upright above the hole (tip `above_plate` over the plate), free Cartesian move
    insert     straight down: slowly through the hole, faster below the plate, to `lift` (upright)
    per stroke travel retracted -> lower to `approach` -> settle -> creep onto the board -> press `depth` along the
               axis while ramping the force up -> follow the stroke -> ramp down -> retract to `lift`
    withdraw   back below the hole, straight up out of it (ends upright above the hole)

plan(t) -> (tip position, rotation, force along the pen axis), the interface of PathPlan, so pose_runner can run it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..board import BoardGeometry
from ..drawing.strokes import Stroke
from .plans import PathPlan, _min_jerk, _rot_error, _rotvec_to_R
from .rcm import RcmGeometry


@dataclass
class RcmSettings:
    push_n: float = 1.0           # force along the pen axis while drawing (rigid pen: at most ~1 N)
    speed: float = 0.030          # m/s along the stroke on the board
    travel: float = 0.060         # m/s on the board between strokes (pen retracted)
    lift: float = 0.010           # m: retraction along the pen axis between strokes
    above_plate: float = 0.030    # m: tip above the plate's top face before inserting / after pulling out
    hole_speed: float = 0.020     # m/s while the tip passes the plate (from `above_plate` to `below_plate`)
    below_plate: float = 0.010    # m: tip this far below the plate's bottom face before speeding up
    insert_speed: float = 0.080   # m/s straight down / up in the free space below the plate
    vertical: float = 0.015       # m/s lowering / retracting along the axis
    approach: float = 0.004       # m: settle this far before the board...
    approach_speed: float = 0.005 # ...then creep on at this speed (m/s), ending on the board
    settle_s: float = 0.25
    depth: float = 0.0003         # m: target this far into the board along the axis while drawing (~1 N at the
                                  #    robot's 3000 N/m; the force control along the axis does the rest)
    press_s: float = 0.3          # s to ramp the force up and down, standing still
    min_move_s: float = 0.6       # s: short moves take at least this long
    hover: float = 0.0            # m: dry run, everything this much more retracted, no contact, no force
    depth_right: float = 0.0      # extra depth along the pen per metre to the right of the point below the hole
    depth_up: float = 0.0         #   ... and per metre upwards (board UI frame; 0.01 = 0.1 mm more per 10 mm).
                                  #   A plane, so the motion stays smooth: corrects a board that is lower on one side
    corner_cut: float = 0.0008    # m: rounded corners pass at most this far from the corner point
    a_lat: float = 0.5            # m/s^2 sideways in a corner arc
    a_tan: float = 0.5            # m/s^2 along the path
    stroke_smooth_s: float = 0.05 # s: the progress along a stroke averaged over this window, so its start, stop and
                                  #   corner slow-downs have no acceleration steps (jerk <= ~20 m/s^3); 0: as before
    approach_min_s: float = 1.5   # s: the free move from the start pose takes at least this long
    approach_rad_s: float = 0.4   # rad/s: mean turn rate of the free move
    min_jerk_strokes: bool = False  # each stroke is one minimum-jerk move along its points (rest to rest, no
                                    #   acceleration steps) instead of the constant-acceleration ramps of the smooth
                                    #   path. For a line or a finely sampled smooth curve (e.g. a circle every
                                    #   0.01 mm), not for corners: the direction would jump there.


class RcmPlan:
    """A free approach move followed by the virtual plan through the hole."""

    def __init__(self, geom: RcmGeometry, virtual: PathPlan, start_pos=None, R_start=None, rs: RcmSettings = None):
        self.geom, self.virtual = geom, virtual
        u, v, lift = virtual.moves[0].pts[0]
        T0 = geom.pose(u, v, lift)
        self.p_in, self.R_in = T0[:3, 3], T0[:3, :3]
        self.p_start = self.p_in if start_pos is None else np.asarray(start_pos, float)
        self.R_start = self.R_in if R_start is None else np.asarray(R_start, float)
        self._w = _rot_error(self.R_in, self.R_start)
        rs = rs or RcmSettings()
        dist = float(np.linalg.norm(self.p_in - self.p_start))
        ang = float(np.linalg.norm(self._w))
        self.approach_s = 0.0 if dist < 1e-6 and ang < 1e-6 else max(
            1.875 * dist / rs.travel, 1.875 * ang / rs.approach_rad_s, rs.approach_min_s)

    @property
    def duration(self) -> float:
        return self.approach_s + self.virtual.duration

    def virtual_at(self, t):
        """(u, v, lift) and force at time t, or None during the free approach."""
        if t < self.approach_s:
            return None
        uvl, _, force = self.virtual(t - self.approach_s)
        return uvl, force

    def stroke_at(self, t) -> int:
        return -1 if t < self.approach_s else self.virtual.stroke_at(t - self.approach_s)

    def __call__(self, t):
        t = min(max(t, 0.0), self.duration)
        if t < self.approach_s:
            a = _min_jerk(t / self.approach_s)
            return (self.p_start + a * (self.p_in - self.p_start), _rotvec_to_R(a * self._w) @ self.R_start, 0.0)
        uvl, force = self.virtual_at(t)
        T = self.geom.pose(*uvl)
        return T[:3, 3], T[:3, :3], force

    def samples(self, dt: float = 0.005) -> np.ndarray:
        """The virtual path (u, v, lift) every dt seconds: for the workspace check and the preview."""
        ts = np.arange(0.0, self.virtual.duration + dt, dt)
        return np.array([self.virtual(min(t, self.virtual.duration))[0] for t in ts])


def rcm_strokes_plan(geom: RcmGeometry, board: BoardGeometry, strokes: list[Stroke], start_pos=None, R_start=None,
                     rs: RcmSettings | None = None) -> RcmPlan:
    """Strokes in board mm (UI frame) -> RcmPlan. start_pos / R_start: the current tool-tip pose (None: start
    upright above the hole)."""
    if not strokes:
        raise ValueError("No strokes to run.")
    rs = rs or RcmSettings()
    push, depth = rs.push_n, rs.depth
    if rs.hover > 0:                                   # dry run: same path, retracted, nothing pressed
        push, depth = 0.0, 0.0
    cu, cv = geom.centre_uv

    def V(xy, lift):
        u, v = board.to_drawing(*xy)
        extra = rs.depth_right * (float(u) - cu) + rs.depth_up * (float(v) - cv)   # 0 below the hole
        return np.array([float(u), float(v), lift + rs.hover - extra])

    def C(lift):
        return np.array([cu, cv, lift + rs.hover])

    out, mt, d = geom.lift_out(rs.above_plate), rs.min_move_s, -depth
    passed = geom.height + geom.hole.bottom - rs.below_plate                      # tip just below the plate
    if passed <= rs.lift:
        raise ValueError("The plate is too close to the board for the retraction between strokes.")
    plan = PathPlan(np.eye(3), np.eye(3), ramp_s=0.0)
    plan.line(C(out), C(passed), rs.hole_speed, min_t=mt)                           # insert: through the hole
    plan.line(C(passed), C(rs.lift), rs.insert_speed, min_t=mt)                     # down below the plate
    prev = None
    for i, s in enumerate(strokes):
        p0 = s.points[0]
        plan.line(C(rs.lift) if prev is None else V(prev, rs.lift), V(p0, rs.lift), rs.travel, min_t=mt, stroke=i)
        plan.line(V(p0, rs.lift), V(p0, rs.approach), rs.vertical, min_t=mt, stroke=i)
        plan.wait(V(p0, rs.approach), rs.settle_s, stroke=i)
        plan.line(V(p0, rs.approach), V(p0, 0.0), rs.approach_speed, stroke=i)      # lands slowly
        plan.line(V(p0, 0.0), V(p0, d), 1.0, 0.0, push, min_t=rs.press_s, stroke=i)
        if len(s.points) > 1 and rs.min_jerk_strokes:
            plan.polyline([V(p, d) for p in s.points], rs.speed, push, push, min_t=mt, stroke=i)
        elif len(s.points) > 1:
            plan.smooth([V(p, d) for p in s.points], rs.speed, push, push, stroke=i,
                        max_cut=rs.corner_cut, a_lat=rs.a_lat, a_tan=rs.a_tan, smooth_s=rs.stroke_smooth_s)
        last = s.points[-1]
        plan.line(V(last, d), V(last, 0.0), 1.0, push, 0.0, min_t=rs.press_s, stroke=i)
        plan.line(V(last, 0.0), V(last, rs.lift), rs.vertical, min_t=mt, stroke=i)
        prev = last
    plan.line(V(prev, rs.lift), C(rs.lift), rs.travel, min_t=mt)                     # back below the hole
    plan.line(C(rs.lift), C(passed), rs.insert_speed, min_t=mt)                     # up below the plate
    plan.line(C(passed), C(out), rs.hole_speed, min_t=mt)                           # pull out through the hole
    return RcmPlan(geom, plan, start_pos, R_start, rs)
