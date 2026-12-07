"""Hand-eye calibration (eye in hand): where the camera's optical frame sits on the flange, T_flange_camera.

Target: a ChArUco board (Charuco: chessboard corners, identified by the ArUco markers in the white squares, sub-pixel
accurate and fine when partly out of view), or the drawing board's 4 ArUco markers (MarkerTarget). The arm is
guided by hand to several views of the target (different heights, tilts and turns about the camera axis), held
still, and a view is added each time:

    T_base_flange   from the robot state (O_T_EE · F_T_EE⁻¹, independent of the EE set in Desk)
    T_cam_target    solvePnP on the target's points in view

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
MIN_CORNERS = 8                      # ChArUco corners per view
DICTIONARIES = ("DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000", "DICT_5X5_50", "DICT_5X5_100",
                "DICT_5X5_250", "DICT_5X5_1000", "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
                "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000", "DICT_ARUCO_ORIGINAL",
                "DICT_APRILTAG_36h11")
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
    return _pnp(obj, img, K, dist)


def _pnp(obj, img, K, dist):
    """(T_cam_target, mean reprojection error px): solvePnP + Levenberg-Marquardt refinement."""
    K = np.asarray(K, float)
    dist = None if dist is None else np.asarray(dist, float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP failed.")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1).mean())
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, err


# ---------------------------------------------------------------- targets
@dataclass(frozen=True)
class Charuco:
    """A ChArUco board. squares_x / squares_y: squares along x (columns) and y (rows); square / marker: side
    lengths (mm, measured on the print); legacy: the pattern of OpenCV < 4.6 (boards with an even number of rows
    printed by older tools, e.g. calib.io with "legacy" ticked). Target frame: OpenCV's board frame (origin at the
    outer corner of the first square, x along the columns, y along the rows, z into the board). Defaults: the lab's
    printed board (Calitar, 10 rows x 7 columns, 5x5 dictionary, first square black; nominal 30 / 22 mm, the print
    measures 23.6 mm squares and 17.2 mm markers)."""
    squares_x: int = 7
    squares_y: int = 10
    square_mm: float = 23.6
    marker_mm: float = 17.2
    dictionary: str = "DICT_5X5_100"
    legacy: bool = False

    def check(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("A ChArUco board needs at least 3 x 3 squares.")
        if not 0 < self.marker_mm < self.square_mm:
            raise ValueError("The marker must be smaller than the square.")
        if self.dictionary not in DICTIONARIES:
            raise ValueError(f"Unknown ArUco dictionary {self.dictionary!r}.")

    @property
    def board(self):
        b = _CHARUCO_CACHE.get(self)
        if b is None:
            self.check()
            d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
            b = cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm / 1000,
                                       self.marker_mm / 1000, d)
            b.setLegacyPattern(self.legacy)
            _CHARUCO_CACHE[self] = (b, cv2.aruco.CharucoDetector(b))
            b = _CHARUCO_CACHE[self]
        return b[0]

    @property
    def detector(self):
        self.board
        return _CHARUCO_CACHE[self][1]

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)

    def detect(self, image_rgb) -> tuple[np.ndarray, np.ndarray]:
        """(corners N x 2 px, ids N) of the chessboard corners found (sub-pixel)."""
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return np.zeros((0, 2)), np.zeros(0, int)
        return corners.reshape(-1, 2).astype(float), ids.ravel().astype(int)

    def pose(self, found, K, dist):
        """(T_cam_target, reprojection px, ids used) from detect()'s result."""
        corners, ids = found
        if len(ids) < MIN_CORNERS:
            raise ValueError(f"Only {len(ids)} ChArUco corners found (need {MIN_CORNERS}).")
        obj = np.asarray(self.board.getChessboardCorners(), float)[ids]
        if np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0), tol=1e-6) < 2:
            raise ValueError("The ChArUco corners found lie on one line: show more of the board.")
        T, err = _pnp(obj, corners, K, dist)
        return T, err, tuple(int(i) for i in ids)

    def draw(self, image_rgb, found):
        out = image_rgb.copy()
        corners, ids = found
        if len(ids):
            cv2.aruco.drawDetectedCornersCharuco(out, corners.reshape(-1, 1, 2).astype(np.float32),
                                                 ids.reshape(-1, 1), (255, 0, 120))
        return out

    def image(self, px_per_square: int = 100, margin_px: int = 0):
        """The board as an image (to print or to test with)."""
        size = (self.squares_x * px_per_square + 2 * margin_px, self.squares_y * px_per_square + 2 * margin_px)
        return self.board.generateImage(size, marginSize=margin_px)

    def as_dict(self) -> dict:
        return {"squares_x": self.squares_x, "squares_y": self.squares_y, "square_mm": self.square_mm,
                "marker_mm": self.marker_mm, "dictionary": self.dictionary, "legacy": self.legacy}


_CHARUCO_CACHE: dict = {}


@dataclass(frozen=True)
class MarkerTarget:
    """The drawing board's 4 ArUco markers (target_points)."""
    points: dict

    def detect(self, image_rgb):
        return detect(image_rgb)

    def pose(self, found, K, dist):
        T, err = target_pose(found, K, dist, self.points)
        return T, err, tuple(sorted(found))

    def __hash__(self):
        return id(self)


def _n(found) -> int:
    return len(found[1]) if isinstance(found, tuple) else len(found)


@dataclass
class View:
    T_base_flange: np.ndarray
    T_cam_target: np.ndarray
    markers: tuple[int, ...]
    reproj_px: float
    q: list[float] = field(default_factory=list)


def capture(state_reader, frame_reader, target, n_frames: int = 5) -> View:
    """One view: robot state, a few frames (the pose from the frame with the most target points), state again
    (must not have moved). state_reader() -> RobotState, frame_reader() -> CameraFrame with K. target: a Charuco,
    a MarkerTarget, or the 4 markers' points (dict, as target_points)."""
    if isinstance(target, dict):
        target = MarkerTarget(target)
    s0 = state_reader()
    best = None
    for _ in range(n_frames):
        f = frame_reader()
        if f is not None and f.K is not None:
            m = target.detect(f.image)
            if best is None or _n(m) > _n(best[1]):
                best = (f, m)
        time.sleep(0.05)
    s1 = state_reader()
    if np.abs(np.asarray(s1.q, float) - np.asarray(s0.q, float)).max() > STILL_RAD:
        raise ValueError("The arm moved while the view was taken: hold it still and add the view again.")
    if best is None:
        raise ValueError("No camera image with intrinsics (needs the D435).")
    f, m = best
    T_ct, err, used = target.pose(m, f.K, f.dist)
    return View(flange_pose(s1), T_ct, used, err, list(np.asarray(s1.q, float)))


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
    rr = rotation_range_deg(views)
    same = [i + 1 for i in range(1, len(views))
            if np.abs(views[i].T_base_flange - views[i - 1].T_base_flange).max() < 1e-5]
    if same:
        raise ValueError(f"View {', '.join(map(str, same))}: the robot pose did not change from the view before. Is "
                         "the robot pose live (Robot mode: connected, no error)? Remove these views and add them again.")
    results, failed = [], []
    for name in (METHODS if method == "best" else [method]):
        try:                          # a method can fail on poorly spread views ("does not converge", OpenCV)
            R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=METHODS[name])
            X = np.eye(4)
            X[:3, :3], X[:3, 3] = R, np.asarray(t).ravel()
            if not np.all(np.isfinite(X)):
                raise ValueError("no finite solution")
            d, ang = evaluate(views, X)
            results.append((float(d.max()), name, X, d, ang))
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            failed.append(f"{name}: {str(exc).strip().splitlines()[-1]}")
    if not results:
        raise ValueError(f"No hand-eye method found a solution ({'; '.join(failed)}). The views differ by only "
                         f"{rr:.0f}° in orientation: tilt and turn the camera much more between the views (aim for "
                         f"≥ {GOOD_ROTATION_DEG:.0f}°, about different axes), and check the ChArUco sizes.")
    spread, name, X, d, ang = min(results, key=lambda r: r[0])
    warnings = []
    if failed:
        warnings.append(f"Not every method converged ({'; '.join(failed)}): the views are probably too similar. "
                        "The result is from the others; more varied views make it safer.")
    if rr < GOOD_ROTATION_DEG:
        warnings.append(f"The views differ by only {rr:.0f}° in orientation: tilt and turn the camera more "
                        f"(≥ {GOOD_ROTATION_DEG:.0f}°) for a reliable result.")
    if len(views) < GOOD_VIEWS:
        warnings.append(f"{len(views)} views: {GOOD_VIEWS} or more make the result clearly more accurate.")
    if spread > 3.0:
        warnings.append(f"The target scatters by up to {spread:.1f} mm over the views: check its measured sizes "
                        "(square, marker), or remove views with a large error.")
    return Result(X, spread, float(max(ang)), [float(x) for x in d], rr, name, warnings)


def _plain(x):
    """numpy scalars / arrays (e.g. joint angles from the robot state) -> plain Python, which yaml.safe_dump writes."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def save(result: Result, views: list[View], setup: dict, record: Path, target=None) -> None:
    """T_flange_camera into the setup (saved by the caller) and all views into `record` (for checking later)."""
    setup.setdefault("camera", {})["T_flange_camera"] = [[float(v) for v in row] for row in result.T_flange_camera]
    setup["camera"]["hand_eye"] = {"stamp": time.strftime("%Y-%m-%d %H:%M:%S"), "views": len(views),
                                   "spread_mm": round(float(result.spread_mm), 2), "method": result.method}
    record.write_text(yaml.safe_dump(_plain({
        "T_flange_camera": setup["camera"]["T_flange_camera"],
        "method": result.method, "spread_mm": result.spread_mm, "spread_deg": result.spread_deg,
        "rotation_range_deg": result.rotation_range_deg, "stamp": setup["camera"]["hand_eye"]["stamp"],
        "target": target.as_dict() if isinstance(target, Charuco) else "board markers",
        "views": [{"T_base_flange": v.T_base_flange.tolist(), "T_cam_target": v.T_cam_target.tolist(),
                   "markers": list(v.markers), "reproj_px": v.reproj_px, "q": v.q} for v in views],
    }), sort_keys=False))
