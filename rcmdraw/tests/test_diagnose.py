"""Diagnosis camera vs robot: agreeing calibrations give ratio 1, a wrong scale or tilt shows."""
import unittest

import numpy as np

from rcmdraw.vision import diagnose


def _look_down(c, yaw_deg=30.0, tilt_deg=8.0):
    """Camera pose at c looking roughly down (z down), turned and tilted a little."""
    a, t = np.radians(yaw_deg), np.radians(tilt_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    T = np.eye(4)
    T[:3, :3] = Rz @ np.diag([1.0, -1.0, -1.0]) @ Rx
    T[:3, 3] = c
    return T


class DiagnoseTests(unittest.TestCase):
    def setUp(self):
        self.board = np.eye(4)
        self.board[:3, 3] = [0.3, -0.2, -0.01]
        self.markers = {0: [0.30, -0.20, -0.01], 1: [0.62, -0.20, -0.01], 2: [0.62, 0.05, -0.01],
                        3: [0.30, 0.05, -0.01]}
        self.T_bc = _look_down([0.46, -0.08, 0.30])

    def centres(self, scale=1.0, T=None):
        Tcb = np.linalg.inv(self.T_bc if T is None else T)
        return {i: scale * (Tcb[:3, :3] @ np.asarray(p) + Tcb[:3, 3]) for i, p in self.markers.items()}

    def test_agree(self):
        r = diagnose.compare(self.centres(), self.T_bc, self.board)
        self.assertAlmostEqual(r["lens_above_board_robot_mm"], 310.0, places=6)
        self.assertAlmostEqual(r["lens_above_board_camera_mm"], 310.0, places=6)
        for m in r["markers"].values():
            self.assertAlmostEqual(m["ratio"], 1.0, places=9)
            self.assertAlmostEqual(m["height_mm"], 0.0, places=6)
        self.assertAlmostEqual(r["spacing_mm"][(0, 1)], 320.0, places=6)
        self.assertAlmostEqual(r["board_tilt_camera_vs_robot_deg"], 0.0, places=5)
        self.assertIn("agree", diagnose.verdict(r)[0])

    def test_wrong_scale_and_tilt(self):
        r = diagnose.compare(self.centres(scale=2.8), self.T_bc, self.board)
        self.assertTrue(all(abs(m["ratio"] - 2.8) < 1e-9 for m in r["markers"].values()))
        self.assertIn("2.80×", diagnose.verdict(r)[0])
        seen_from = _look_down([0.46, -0.08, 0.30], tilt_deg=26.0)        # hand-eye rotation 18° off
        r = diagnose.compare(self.centres(T=seen_from), self.T_bc, self.board)
        self.assertAlmostEqual(r["board_tilt_camera_vs_robot_deg"], 18.0, places=6)


if __name__ == "__main__":
    unittest.main()
