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
