"""Hand-eye calibration on synthetic views: a known flange-camera transform, a board in front of the robot, flange
poses looking at it from different heights and angles; the marker corners are projected with a pinhole camera
(plus pixel noise) and the solution must give the transform back."""
import unittest

import cv2
import numpy as np

from rcmdraw.handeye import MIN_CORNERS, Charuco, View, detect, solve, target_points, target_pose

K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
POINTS = target_points(450, 300, 50)


def T_from(rvec, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.asarray(rvec, float))[0], t
    return T


X_TRUE = T_from([0.02, -0.03, 1.60], [0.045, -0.032, 0.061])          # flange -> camera optical frame
T_BASE_TARGET = T_from([0, 0, 0.05], [0.30, -0.15, 0.01])              # the board (drawing frame)


def look_at(eye, target, roll):
    """Camera pose (optical frame: z forward, y down) at `eye` looking at `target`, turned by `roll` about z."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z]) @ cv2.Rodrigues(np.array([0, 0, roll]))[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, eye
    return T


def synthetic_views(n=10, noise_px=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centre = T_BASE_TARGET[:3, 3] + T_BASE_TARGET[:3, :3] @ [0.225, 0.15, 0]
    views = []
    while len(views) < n:
        eye = centre + np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.45, 0.65)])
        T_bc = look_at(eye, centre + rng.normal(0, 0.03, 3), rng.uniform(-0.6, 0.6))
        T_ct = np.linalg.inv(T_bc) @ T_BASE_TARGET
        markers = {}
        for i, P in POINTS.items():
            uv, _ = cv2.projectPoints(P, cv2.Rodrigues(T_ct[:3, :3])[0], T_ct[:3, 3], K, None)
            markers[i] = uv.reshape(4, 2) + rng.normal(0, noise_px, (4, 2))
        T_ct_est, err = target_pose(markers, K, None, POINTS)
        views.append(View(T_bc @ np.linalg.inv(X_TRUE), T_ct_est, tuple(markers), err))
    return views


class HandEyeTests(unittest.TestCase):
    def test_target_pose_exact(self):
        T_ct = np.linalg.inv(look_at(np.array([0.5, 0.0, 0.6]), np.array([0.52, 0.0, 0.01]), 0.3)) @ T_BASE_TARGET
        markers = {i: cv2.projectPoints(P, cv2.Rodrigues(T_ct[:3, :3])[0], T_ct[:3, 3], K, None)[0].reshape(4, 2)
                   for i, P in POINTS.items()}
        T, err = target_pose(markers, K, None, POINTS)
        self.assertTrue(np.allclose(T, T_ct, atol=1e-6))
        self.assertLess(err, 1e-4)

    def test_recovers_flange_camera(self):
        r = solve(synthetic_views(20))
        self.assertLess(np.linalg.norm(r.T_flange_camera[:3, 3] - X_TRUE[:3, 3]) * 1000, 1.5)
        ang = np.degrees(np.arccos(np.clip((np.trace(r.T_flange_camera[:3, :3].T @ X_TRUE[:3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(ang, 0.3)
        self.assertLess(r.spread_mm, 3.0)
        self.assertGreater(r.rotation_range_deg, 30)
        self.assertEqual(r.warnings, [])

    def test_exact_without_noise(self):
        r = solve(synthetic_views(6, noise_px=0.0))
        self.assertTrue(np.allclose(r.T_flange_camera, X_TRUE, atol=1e-6))
        self.assertTrue(any("15 or more" in w for w in r.warnings))

    def test_save_with_numpy_values(self):
        """Joint angles straight from the robot state are numpy floats: the record and the setup must still save."""
        import tempfile
        from pathlib import Path

        import yaml

        from rcmdraw.handeye import save
        views = synthetic_views(6, noise_px=0.0)
        for v in views:
            v.q = list(np.array([0.0, -0.78, 0.0, -1.7336937189102173, 0.0, 1.57, 0.78]))   # np.float64 items
            v.reproj_px = np.float64(v.reproj_px)
        r = solve(views)
        setup = {}
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "hand_eye.local.yaml"
            save(r, views, setup, rec, Charuco())
            back = yaml.safe_load(rec.read_text())
            yaml.safe_dump(setup)                                   # what the UI saves into the setup next
        self.assertAlmostEqual(back["views"][0]["q"][3], -1.7336937189102173)
        self.assertEqual(len(back["views"]), 6)

    def test_too_few_views(self):
        with self.assertRaises(ValueError):
            solve(synthetic_views(3))

    def test_needs_three_markers(self):
        with self.assertRaises(ValueError):
            target_pose({0: np.zeros((4, 2)), 1: np.ones((4, 2))}, K, None, POINTS)

    def test_detect_on_rendered_board(self):
        """Markers drawn into an image are found (and a cut-off one is ignored)."""
        img = np.full((720, 1280, 3), 255, np.uint8)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for i, (x, y) in {0: (200, 500), 1: (900, 500), 2: (900, 150), 3: (1250, 150)}.items():
            m = cv2.aruco.generateImageMarker(d, i, 100)
            w = min(100, 1280 - x)
            img[y:y + 100, x:x + w] = m[:, :w, None]
        found = detect(img)
        self.assertEqual(sorted(found), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()


class CharucoTests(unittest.TestCase):
    """The ChArUco target: corners found on a rendered board, and the hand-eye solution from its corners."""
    BOARD = Charuco(squares_x=7, squares_y=10, square_mm=30.0, marker_mm=22.0, dictionary="DICT_5X5_100")   # the lab board

    def test_detects_all_corners_on_a_render(self):
        rgb = cv2.cvtColor(self.BOARD.image(80, 40), cv2.COLOR_GRAY2RGB)
        corners, ids = self.BOARD.detect(rgb)
        self.assertEqual(len(ids), self.BOARD.n_corners)
        # wrong dictionary or square count: nothing (or too little) to use
        other = Charuco(squares_x=7, squares_y=10, square_mm=30.0, marker_mm=22.0, dictionary="DICT_6X6_100")
        self.assertLess(len(other.detect(rgb)[1]), MIN_CORNERS)

    def test_solves_from_charuco_corners(self):
        rng = np.random.default_rng(1)
        obj = np.asarray(self.BOARD.board.getChessboardCorners(), float)
        T_base_target = T_BASE_TARGET
        centre = T_base_target[:3, 3] + T_base_target[:3, :3] @ obj.mean(0)
        views = []
        while len(views) < 25:
            eye = centre + np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(0.35, 0.55)])
            T_bc = look_at(eye, centre + rng.normal(0, 0.02, 3), rng.uniform(-0.6, 0.6))
            T_ct = np.linalg.inv(T_bc) @ T_base_target
            uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_ct[:3, :3])[0], T_ct[:3, 3], K, None)
            ids = np.arange(len(obj))
            T_est, err, used = self.BOARD.pose((uv.reshape(-1, 2) + rng.normal(0, 0.2, (len(obj), 2)), ids), K, None)
            views.append(View(T_bc @ np.linalg.inv(X_TRUE), T_est, used, err))
        r = solve(views)
        self.assertLess(np.linalg.norm(r.T_flange_camera[:3, 3] - X_TRUE[:3, 3]) * 1000, 1.5)
        self.assertLess(r.spread_mm, 3.0)

    def test_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            Charuco(square_mm=20, marker_mm=25).check()
        with self.assertRaises(ValueError):
            self.BOARD.pose((np.zeros((3, 2)), np.arange(3)), K, None)


class RobustSolveTests(unittest.TestCase):
    """A hand-eye method that fails (OpenCV: "Algorithm doesn't converge") must not fail the calibration."""

    def test_one_method_fails(self):
        from unittest import mock
        real = cv2.calibrateHandEye

        def flaky(*a, method=None):
            if method == cv2.CALIB_HAND_EYE_HORAUD:
                raise cv2.error("Algorithm doesn't converge (complex eigen values)")
            return real(*a, method=method)

        with mock.patch.object(cv2, "calibrateHandEye", flaky):
            r = solve(synthetic_views(10))
        self.assertNotEqual(r.method, "Horaud")
        self.assertTrue(any("Not every method converged" in w for w in r.warnings))

    def test_all_fail_and_stale_pose_explained(self):
        from unittest import mock

        def broken(*a, method=None):
            raise cv2.error("Algorithm doesn't converge (complex eigen values)")

        views = synthetic_views(8)
        with mock.patch.object(cv2, "calibrateHandEye", broken), self.assertRaises(ValueError) as cm:
            solve(views)
        self.assertIn("tilt and turn the camera", str(cm.exception))
        stale = [View(views[0].T_base_flange, v.T_cam_target, v.markers, v.reproj_px) for v in views]
        with self.assertRaises(ValueError) as cm:
            solve(stale)
        self.assertIn("robot pose did not change", str(cm.exception))
