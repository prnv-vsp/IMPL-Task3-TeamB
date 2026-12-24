"""Place an SVG in the drawing circle and summarise the motion plan for the UI."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .board import BoardGeometry
from .drawing import SvgDrawing, svg_to_strokes
from .drawing.strokes import Placement, Stroke
from .robot.rcm import Limits, RcmGeometry, check
from .robot.rcm_plans import RcmPlan, RcmSettings, rcm_strokes_plan


def circle_centre_mm(board: BoardGeometry, geom: RcmGeometry) -> tuple[float, float]:
    """The point below the hole in the UI frame (mm)."""
    x, y = board.from_drawing(*geom.centre_uv)
    return float(x), float(y)


def maximum_safe_circle_stroke(board: BoardGeometry, geom: RcmGeometry, limits: Limits,
                               samples: int = 720) -> tuple[Stroke, float]:
    """Create a closed circle stroke at the largest configured diameter that fits the board and hole clearance."""
    if limits.shaft_diameter is None:
        raise ValueError("A shaft diameter is required to calculate the maximum safe circle.")
    if samples < 8:
        raise ValueError("Circle clearance needs at least 8 angular samples.")

    cx, cy = circle_centre_mm(board, geom)
    margin = board.margin_mm
    board_radius = min(cx - margin, board.width_mm - margin - cx,
                       cy - margin, board.height_mm - margin - cy)
    if board_radius <= 0:
        raise ValueError("The point below the hole is outside the board's drawable area.")
    max_radius = min(limits.circle_diameter * 500, board_radius)
    angles = np.linspace(0.0, 2 * np.pi, samples, endpoint=False)
    required_clearance = limits.min_clearance + geom.hole.uncertainty

    def clearance(radius: float) -> float:
        x = cx + radius * np.cos(angles)
        y = cy - radius * np.sin(angles)
        u, v = board.to_drawing(x, y)
        return min(geom.hole.clearance(geom.tilt_in_hole(a, b), limits.shaft_diameter)
                   for a, b in zip(u, v))

    if clearance(0.0) < required_clearance:
        raise ValueError("The shaft cannot meet minimum hole clearance even at the circle centre.")
    if clearance(max_radius) >= required_clearance:
        radius = max_radius
    else:
        lo, hi = 0.0, max_radius
        for _ in range(50):
            mid = (lo + hi) / 2
            if clearance(mid) >= required_clearance:
                lo = mid
            else:
                hi = mid
        radius = lo

    path_angles = np.linspace(0.0, 2 * np.pi, samples + 1)
    points = [(float(cx + radius * np.cos(a)), float(cy - radius * np.sin(a))) for a in path_angles]
    return Stroke(points, source="maximum-safe-circle"), 2 * radius / 1000


def fit_in_circle(drawing: SvgDrawing, centre_mm, diameter_mm: float, dx_mm: float = 0.0,
                  dy_mm: float = 0.0) -> Placement:
    """Scale the drawing so its bounding box just fits a circle of `diameter_mm` (its diagonal = the diameter),
    centred on `centre_mm` shifted by (dx, dy)."""
    _, _, w, h = drawing.bbox
    s = diameter_mm / float(np.hypot(w, h))
    cx, cy = centre_mm[0] + dx_mm, centre_mm[1] + dy_mm
    return Placement(cx - w * s / 2, cy - h * s / 2, w * s, h * s)


@dataclass
class PlanSummary:
    strokes: int
    length_mm: float
    duration_s: float
    max_tilt_deg: float
    max_circle_mm: float                  # diameter of the smallest circle around the hole centre holding the drawing
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def plan_drawing(board: BoardGeometry, geom: RcmGeometry, limits: Limits, strokes: list[Stroke],
                 rs: RcmSettings, start_pos=None, R_start=None) -> tuple[RcmPlan, PlanSummary, np.ndarray]:
    """Plan + summary + the virtual path (u, v, lift) sampled every 20 ms for the preview."""
    plan = rcm_strokes_plan(geom, board, strokes, start_pos, R_start, rs)
    uvl = plan.samples(0.02)
    pts = np.array([p for s in strokes for p in s.points], float)
    u, v = board.to_drawing(pts[:, 0], pts[:, 1])
    radii = [geom.radius(a, b) for a, b in zip(u, v)]
    tilts = [geom.tilt(a, b) for a, b in zip(u, v)]
    summary = PlanSummary(strokes=len(strokes), length_mm=sum(s.length() for s in strokes),
                          duration_s=plan.duration, max_tilt_deg=float(np.degrees(max(tilts))),
                          max_circle_mm=float(2000 * max(radii)), problems=check(geom, limits, uvl))
    return plan, summary, uvl
