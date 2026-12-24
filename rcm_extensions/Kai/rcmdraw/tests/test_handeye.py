"""Hand-eye calibration on synthetic views: a known flange-camera transform, a board in front of the robot, flange
poses looking at it from different heights and angles; the marker corners are projected with a pinhole camera
(plus pixel noise) and the solution must give the transform back."""
import unittest

import cv2
import numpy as np

from rcmdraw.handeye import View, detect, solve, target_points, target_pose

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
