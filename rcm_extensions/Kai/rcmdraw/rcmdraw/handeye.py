"""Hand-eye calibration (eye in hand): where the camera's optical frame sits on the flange, T_flange_camera.

Target: the board with its 4 ArUco markers (sizes from the board calibration or measured). The arm is guided by
hand to several views of the board (different heights, tilts and turns about the camera axis), held still, and a
view is added each time:

    T_base_flange   from the robot state (O_T_EE · F_T_EE⁻¹, independent of the EE set in Desk)
    T_cam_target    solvePnP on all marker corners in view (target frame = the drawing frame of the board)

    T_base_flange_i · X · T_cam_target_i = T_base_target  (the same for every view)  ->  X = T_flange_camera

solved with OpenCV's calibrateHandEye. The check: how much T_base_target scatters over the views with the solution
(it should be one fixed board).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from .board import MARKER_IDS
from .calibration import EDGE_MARGIN_PX, STILL_RAD, _as_T, _detector

MIN_VIEWS = 6
GOOD_VIEWS = 15                      # with ~0.3 px corner noise: ~2 mm error at 6 views, ~0.6 mm at 20 (synthetic)
MIN_MARKERS = 3                      # per view: enough points for a good pose
GOOD_ROTATION_DEG = 30.0             # the views should differ by at least this much in orientation


def flange_pose(state) -> np.ndarray:
    """Base -> flange from a pylibfranka RobotState."""
    return _as_T(state.O_T_EE) @ np.linalg.inv(_as_T(state.F_T_EE))


def target_points(width_mm: float, height_mm: float, marker_mm: float) -> dict[int, np.ndarray]:
    """{id: 4x3 corners (TL, TR, BR, BL as detected) in the target frame, m}: the drawing frame (origin marker 0,
    x towards marker 1, y towards marker 3), markers upright on the board."""
    W, H, s = width_mm / 1000, height_mm / 1000, marker_mm / 2000
    centres = {0: (0.0, 0.0), 1: (W, 0.0), 2: (W, H), 3: (0.0, H)}
    offs = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    return {i: np.array([*c, 0.0]) + offs for i, c in centres.items()}


def detect(image_rgb) -> dict[int, np.ndarray]:
    """Board markers fully in view (not cut by the image edge): {id: 4x2 corners px}."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = _detector().detectMarkers(gray)
    h, w = gray.shape
    found = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        uv = c.reshape(4, 2).astype(float)
        if int(i) not in MARKER_IDS:
            continue
        if (uv < EDGE_MARGIN_PX).any() or (uv[:, 0] > w - EDGE_MARGIN_PX).any() or (uv[:, 1] > h - EDGE_MARGIN_PX).any():
            continue
        found[int(i)] = uv
    return found


def target_pose(markers: dict[int, np.ndarray], K, dist, points: dict[int, np.ndarray]):
    """(T_cam_target 4x4, mean reprojection error px) from the detected corners."""
    ids = [i for i in MARKER_IDS if i in markers]
    if len(ids) < MIN_MARKERS:
        raise ValueError(f"Only {len(ids)} board markers fully in view (need {MIN_MARKERS}).")
    obj = np.concatenate([points[i] for i in ids])
    img = np.concatenate([markers[i] for i in ids])
    K = np.asarray(K, float)
    dist = None if dist is None else np.asarray(dist, float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP failed.")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, err


@dataclass
class View:
    T_base_flange: np.ndarray
    T_cam_target: np.ndarray
    markers: tuple[int, ...]
    reproj_px: float
    q: list[float] = field(default_factory=list)


def capture(state_reader, frame_reader, points, n_frames: int = 5) -> View:
    """One view: robot state, a few frames (the pose from the frame with the most markers), state again (must
    not have moved). state_reader() -> RobotState, frame_reader() -> CameraFrame with K."""
    s0 = state_reader()
    best = None
    for _ in range(n_frames):
        f = frame_reader()
        if f is not None and f.K is not None:
            m = detect(f.image)
            if best is None or len(m) > len(best[1]):
                best = (f, m)
        time.sleep(0.05)
    s1 = state_reader()
    if np.abs(np.asarray(s1.q, float) - np.asarray(s0.q, float)).max() > STILL_RAD:
        raise ValueError("The arm moved while the view was taken: hold it still and add the view again.")
    if best is None:
        raise ValueError("No camera image with intrinsics (needs the D435).")
    f, m = best
    T_ct, err = target_pose(m, f.K, f.dist, points)
    return View(flange_pose(s1), T_ct, tuple(sorted(m)), err, list(np.asarray(s1.q, float)))


def _rot_angle(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rotation_range_deg(views: list[View]) -> float:
    """Largest orientation difference between two views' flanges: small = the solution is poorly determined."""
    Rs = [v.T_base_flange[:3, :3] for v in views]
    return max((_rot_angle(a.T @ b) for i, a in enumerate(Rs) for b in Rs[i + 1:]), default=0.0)


@dataclass
class Result:
    T_flange_camera: np.ndarray
    spread_mm: float                  # max distance of a view's board origin from their mean
    spread_deg: float                 # max angle of a view's board orientation from their mean
    per_view_mm: list[float]
    rotation_range_deg: float
    method: str
    warnings: list[str] = field(default_factory=list)


METHODS = {"Park": cv2.CALIB_HAND_EYE_PARK, "Tsai": cv2.CALIB_HAND_EYE_TSAI, "Horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}


def evaluate(views: list[View], X: np.ndarray):
    """Scatter of the board pose over the views with X = T_flange_camera."""
    Tb = [v.T_base_flange @ X @ v.T_cam_target for v in views]
    P = np.array([T[:3, 3] for T in Tb])
    d = np.linalg.norm(P - P.mean(axis=0), axis=1) * 1000
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Tb))
    R_mean = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    ang = [_rot_angle(R_mean.T @ T[:3, :3]) for T in Tb]
    return d, ang


def solve(views: list[View], method: str = "best") -> Result:
    """T_flange_camera from the views. method: one of METHODS, or "best" (the one with the least scatter)."""
    if len(views) < MIN_VIEWS:
        raise ValueError(f"{len(views)} views: add at least {MIN_VIEWS}.")
    R_g2b = [v.T_base_flange[:3, :3] for v in views]
    t_g2b = [v.T_base_flange[:3, 3] for v in views]
    R_t2c = [v.T_cam_target[:3, :3] for v in views]
    t_t2c = [v.T_cam_target[:3, 3] for v in views]
    results = []
    for name in (METHODS if method == "best" else [method]):
        R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=METHODS[name])
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, np.asarray(t).ravel()
        d, ang = evaluate(views, X)
        results.append((float(d.max()), name, X, d, ang))
    spread, name, X, d, ang = min(results, key=lambda r: r[0])
    rr = rotation_range_deg(views)
    warnings = []
    if rr < GOOD_ROTATION_DEG:
        warnings.append(f"The views differ by only {rr:.0f}° in orientation: tilt and turn the camera more "
                        f"(≥ {GOOD_ROTATION_DEG:.0f}°) for a reliable result.")
    if len(views) < GOOD_VIEWS:
        warnings.append(f"{len(views)} views: {GOOD_VIEWS} or more make the result clearly more accurate.")
    if spread > 3.0:
        warnings.append(f"The board scatters by up to {spread:.1f} mm over the views: check the board size and "
                        "marker size, or remove views with a large error.")
    return Result(X, spread, float(max(ang)), [float(x) for x in d], rr, name, warnings)


def save(result: Result, views: list[View], setup: dict, record: Path) -> None:
    """T_flange_camera into the setup (saved by the caller) and all views into `record` (for checking later)."""
    setup.setdefault("camera", {})["T_flange_camera"] = [[float(v) for v in row] for row in result.T_flange_camera]
    setup["camera"]["hand_eye"] = {"stamp": time.strftime("%Y-%m-%d %H:%M:%S"), "views": len(views),
                                   "spread_mm": round(result.spread_mm, 2), "method": result.method}
    record.write_text(yaml.safe_dump({
        "T_flange_camera": setup["camera"]["T_flange_camera"],
        "method": result.method, "spread_mm": result.spread_mm, "spread_deg": result.spread_deg,
        "rotation_range_deg": result.rotation_range_deg, "stamp": setup["camera"]["hand_eye"]["stamp"],
        "views": [{"T_base_flange": v.T_base_flange.tolist(), "T_cam_target": v.T_cam_target.tolist(),
                   "markers": list(v.markers), "reproj_px": v.reproj_px, "q": v.q} for v in views],
    }, sort_keys=False))
