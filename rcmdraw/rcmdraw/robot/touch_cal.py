"""Board and hole from points touched with the pen tip (hand-guided, read only): the maths behind the Calibration
page's "by touching" sections.

Each point is a recorded flange pose (R, p); with the pen from the TCP calibration (flange -> tip t) the tip is

    x = R t + p                     (base frame)

Board: a plane through 3+ points on the board (least squares). The camera calibration still gives where the board is
IN the plane (marker centres, x direction); the touched plane replaces its height and tilt, which the camera gets
wrong by mm and degrees (07 Dec: 17 deg). Saved as the board file's "touch" section, as EraseBot's touch calibration
did, so a new camera calibration keeps it (calibration.keep_touched_planes).

Hole: the circle through 3+ points on the hole's edge (tip_circle), its centre moved down to the narrowest section.
"""
from __future__ import annotations

import time

import numpy as np

from ..calibration import board_section
from .tip_circle import fit_circle, hole_yaml
from .tip_circle import warnings as circle_warnings
from .touch import touched_frame

MIN_PLANE_POINTS = 3


def tips(poses, t) -> np.ndarray:
    """(N, 3) tip positions from flange poses [(R, p)] and flange -> tip t (m)."""
    if not poses:
        return np.zeros((0, 3))
    return np.array([np.asarray(R, float) @ np.asarray(t, float) + np.asarray(p, float) for R, p in poses])


def fit_plane(P) -> dict:
    """Least-squares plane n . x + d = 0 through P (N >= 3), n pointing up (+z). Residuals in m (signed)."""
    P = np.asarray(P, float)
    if len(P) < MIN_PLANE_POINTS:
        raise ValueError(f"need at least {MIN_PLANE_POINTS} points")
    m = P.mean(axis=0)
    _, S, Vt = np.linalg.svd(P - m)
    n = Vt[2] if Vt[2][2] >= 0 else -Vt[2]
    d = float(-n @ m)
    return {"n": n, "d": d, "residuals": P @ n + d, "spread": float(S[1] / np.sqrt(len(P)))}


def plane_warnings(f, P) -> list[str]:
    out = []
    if f["spread"] < 0.02:
        out.append("The points are close together or nearly on a line: spread them over the drawing area (e.g. "
                   "4 points ~100 mm apart around the point below the hole).")
    if len(P) > 3 and np.abs(f["residuals"]).max() > 0.001:
        out.append(f"A point is {np.abs(f['residuals']).max() * 1000:.1f} mm off the plane: was the tip really on "
                   "the board (not pressed in, not above it)?")
    tilt = np.degrees(np.arccos(np.clip(f["n"][2], -1, 1)))
    if tilt > 10:
        out.append(f"The plane is {tilt:.0f}° from horizontal: is that the board?")
    return out


def board_with_touched_plane(board: dict, P, t, method: str = "") -> dict:
    """The board calibration `board` (dict of a board file, from the camera) with the plane touched at the tip
    points P: T_base_drawing moved onto the plane (the camera's in-plane position kept, as T_base_drawing_camera),
    the "board" section on the plane, a "touch" section with the points. A file already corrected by touching is
    corrected again from its camera frame."""
    f = fit_plane(P)
    n, d = f["n"], f["d"]
    T_cam = np.asarray(board.get("T_base_drawing_camera") or board["T_base_drawing"], float)
    mc = board["marker_centres_base"]
    centres = {i: np.asarray(mc[i] if i in mc else mc[str(i)], float) for i in (0, 1, 2, 3)}
    out = dict(board)
    out["board"] = board_section(centres, n, d)
    out["T_base_drawing_camera"] = T_cam.tolist()
    out["T_base_drawing"] = touched_frame(T_cam, n, d).tolist()
    cam_n = T_cam[:3, 2]
    out["touch"] = {
        "plane_normal_form": {"n": [float(v) for v in n], "d": float(d), "equation": "n . p + d = 0"},
        "method": method or f"pen tip touched on the board at {len(P)} points (hand-guided)",
        "points_base_m": [[float(v) for v in x] for x in np.asarray(P, float)],
        "residuals_mm": [float(r * 1000) for r in f["residuals"]],
        "flange_to_tip_m": [float(v) for v in t],
        "angle_to_camera_plane_deg": float(np.degrees(np.arccos(np.clip(abs(cam_n @ n), -1, 1)))),
        "camera_plane_offset_mm": float((n @ T_cam[:3, 3] + d) * 1000),
        "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "plane where the pen tip touched: valid for the pen length it was touched with",
    }
    return out


HOLE_UNCERTAINTY_MIN_MM = 0.1    # the centre from touched points: never trusted better than this
HOLE_UNCERTAINTY_3_MM = 0.3      # with exactly 3 points the circle fits exactly: no residuals to judge by


def hole_uncertainty_mm(f, n_points: int) -> float:
    """How far the true centre may be from the fitted one (mm): the points' RMS distance from the circle (how
    exactly the tip sat on the edge), at least HOLE_UNCERTAINTY_MIN_MM. The planner keeps this much more room
    between the shaft and the hole edge: a fixed 1 mm left no tilt at all for our Ø19 shaft in the Ø21 hole."""
    if n_points <= 3:
        return HOLE_UNCERTAINTY_3_MM
    rms = float(np.sqrt(np.mean(np.asarray(f["residuals"], float) ** 2))) * 1000
    return round(max(HOLE_UNCERTAINTY_MIN_MM, rms), 2)


def hole_from_points(P, depth_m: float, normal=None, diameter_mm: float | None = None,
                     uncertainty_mm: float | None = None) -> tuple[dict, dict, list[str]]:
    """(hole calibration dict, circle fit, warnings) from tip points on the hole's edge. depth_m: from the touched
    edge down to the narrowest section along the plate normal (touched the top edge of our plate: its thickness).
    normal: the plate normal to use (e.g. the board's), else the circle's. uncertainty_mm: None = from the fit
    (hole_uncertainty_mm)."""
    f = fit_circle(P)
    if uncertainty_mm is None:
        uncertainty_mm = hole_uncertainty_mm(f, len(P))
    w = circle_warnings(f, np.asarray(P, float))
    if normal is not None:
        w = [x for x in w if "--board-normal" not in x]      # the board normal is used already
    w = [x.replace("--board-normal", '"plate parallel to the board"') for x in w]
    h = hole_yaml(f, depth_m, uncertainty_mm, normal, diameter_mm)
    h["source"] = h["source"].replace("tip_circle:", "touched in the UI:")
    h["points_base_m"] = [[float(v) for v in x] for x in np.asarray(P, float)]
    return h, f, w
