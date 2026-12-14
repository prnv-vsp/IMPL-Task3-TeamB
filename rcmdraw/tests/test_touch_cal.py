"""Board plane and hole from points touched with the pen tip (Calibration page, "by touching")."""
import unittest

import numpy as np
import yaml

from rcmdraw import calibration
from rcmdraw.board import BoardGeometry
from rcmdraw.robot import touch_cal
from rcmdraw.robot.rcm import Hole
from rcmdraw.robot.tcp_pivot import _rot

T_TIP = np.array([-0.00056, -0.00133, 0.3363])
DOWN = np.diag([1.0, -1.0, -1.0])


def poses_at(points, rng):
    """Flange poses whose pen tips are at `points`, each tilted differently."""
    out = []
    for x in points:
        R = _rot(rng.normal(size=3), rng.uniform(0, 25)) @ DOWN
        out.append((R, np.asarray(x) - R @ T_TIP))
    return out


def camera_board(n, d):
    """A board file as the camera calibration writes it, on the plane n . x + d = 0."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    xy = np.array([[0.30, -0.15], [0.75, -0.15], [0.75, 0.15], [0.30, 0.15]])
    P = np.array([[x, y, -(d + n[0] * x + n[1] * y) / n[2]] for x, y in xy])
    T, _ = calibration.drawing_frame(P, n, d)
    return {"board": calibration.board_section(dict(enumerate(P)), n, d),
            "marker_centres_base": {i: P[i].tolist() for i in range(4)},
            "plane_normal_form": {"n": n.tolist(), "d": float(d)}, "T_base_drawing": T.tolist(), "method": "camera"}


class BoardTouchTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.n_true = np.array([-0.013, 0.013, 1.0]) / np.linalg.norm([-0.013, 0.013, 1.0])
        self.d_true = -0.014
        cam_n = _rot((1, 0, 0), 3.0) @ self.n_true                      # the camera: 3 deg off, 10 mm too low
        self.cam = camera_board(cam_n, self.d_true + 0.010)
        xy = [(0.45, -0.05), (0.55, -0.05), (0.55, 0.05), (0.45, 0.05), (0.50, 0.0)]
        self.P_true = np.array([[x, y, -(self.d_true + self.n_true[0] * x + self.n_true[1] * y) / self.n_true[2]]
                                for x, y in xy])

    def test_the_touched_plane_replaces_the_cameras(self):
        P = touch_cal.tips(poses_at(self.P_true, self.rng), T_TIP)
        self.assertTrue(np.allclose(P, self.P_true, atol=1e-9))
        new = touch_cal.board_with_touched_plane(self.cam, P, T_TIP)
        board = BoardGeometry.from_calibration(yaml.safe_dump(new, sort_keys=False))
        self.assertTrue(np.allclose(np.asarray(board.T_base_drawing)[:3, 2], self.n_true, atol=1e-9))
        for x in self.P_true:                                           # the touched points lie on the board
            self.assertAlmostEqual(board.from_base(x)[2], 0.0, places=9)
        cam = BoardGeometry.from_calibration(yaml.safe_dump(self.cam))
        self.assertAlmostEqual(board.width_mm, cam.width_mm, delta=1.0)  # the markers in the plane stay
        self.assertAlmostEqual(new["touch"]["angle_to_camera_plane_deg"], 3.0, delta=0.01)
        self.assertEqual(touch_cal.plane_warnings(touch_cal.fit_plane(P), P), [])
        # touched again: corrected from the camera frame, not from the touched one
        again = touch_cal.board_with_touched_plane(new, P, T_TIP)
        self.assertTrue(np.allclose(again["T_base_drawing"], new["T_base_drawing"]))
        # a new camera calibration keeps the touched plane
        fresh = camera_board(self.cam["plane_normal_form"]["n"], self.d_true + 0.010)
        self.assertEqual(calibration.keep_touched_planes(new, fresh), ["pen"])
        self.assertTrue(np.allclose(np.asarray(fresh["T_base_drawing"])[:3, 2], self.n_true, atol=1e-9))

    def test_points_on_a_line_are_flagged(self):
        P = np.array([[0.4 + 0.05 * i, 0.0, 0.01] for i in range(3)]) + [[0, 0, 0], [0, 1e-4, 0], [0, 0, 0]]
        w = touch_cal.plane_warnings(touch_cal.fit_plane(P), P)
        self.assertTrue(any("on a line" in x for x in w))


class HoleTouchTests(unittest.TestCase):
    def test_hole_from_the_top_edge(self):
        rng = np.random.default_rng(2)
        c_top, r = np.array([0.5, 0.0, 0.25]), 0.0155
        P = [c_top + r * np.array([np.cos(a), np.sin(a), 0.0]) for a in np.radians([10, 100, 200, 300])]
        P = touch_cal.tips(poses_at(P, rng), T_TIP)
        h, f, w = touch_cal.hole_from_points(P, 0.005, normal=[0, 0, 1.0])
        self.assertTrue(np.allclose(h["centre_base_m"], c_top - [0, 0, 0.005], atol=1e-9))
        self.assertAlmostEqual(h["measured_diameter_mm"], 31.0, places=2)
        self.assertNotIn("diameter_mm", h)                               # the setup's (narrowest) diameter is used
        self.assertEqual(h["uncertainty_mm"], touch_cal.HOLE_UNCERTAINTY_MIN_MM)   # exact points: the minimum
        noisy = [x + 0.0004 * np.array([np.cos(a), np.sin(a), 0.0]) * s
                 for x, a, s in zip(P, np.radians([10, 100, 200, 300]), (1, -1, 1, -1))]
        hn, fn, _ = touch_cal.hole_from_points(noisy, 0.005, normal=[0, 0, 1.0])
        self.assertAlmostEqual(hn["uncertainty_mm"], np.sqrt(np.mean(fn["residuals"] ** 2)) * 1000, places=2)
        self.assertGreater(hn["uncertainty_mm"], 0.2)                   # 0.4 mm off: about that much
        h3, _, _ = touch_cal.hole_from_points(P[:3], 0.005, normal=[0, 0, 1.0])
        self.assertEqual(h3["uncertainty_mm"], touch_cal.HOLE_UNCERTAINTY_3_MM)
        self.assertFalse(any("--board-normal" in x for x in w))
        setup = {"hole": {"diameter_mm": 21.0, "plate_thickness_mm": 5.0, "fillet_mm": 5.0}}
        hole = Hole.from_yaml(yaml.safe_load(yaml.safe_dump(h)), setup)
        self.assertTrue(np.allclose(hole.centre, c_top - [0, 0, 0.005]))
        h2, _, _ = touch_cal.hole_from_points(P, 0.005, normal=[0, 0, 1.0], diameter_mm=21.0)
        self.assertEqual(h2["diameter_mm"], 21.0)


if __name__ == "__main__":
    unittest.main()
