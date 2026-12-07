"""Circle through pen-tip points (Yash's tip_circle): centre, radius, normal; the hole calibration it writes."""
import contextlib
import io
import unittest

import numpy as np

from rcmdraw.robot import tip_circle as tcirc
from rcmdraw.robot.rcm import Hole

T_PEN = np.array([-0.00056, -0.00133, 0.3363])
C, R = np.array([0.42, -0.31, 0.235]), 0.0105
N = np.array([0.02, -0.015, 1.0]) / np.linalg.norm([0.02, -0.015, 1.0])


class TipCircleTests(unittest.TestCase):
    def test_selftest(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(tcirc.selftest())

    def test_three_points_exact_any_tilt(self):
        rng = np.random.default_rng(3)
        Rs, ps = tcirc.synthetic(T_PEN, C, N, R, [20, 150, 260], rng)
        f = tcirc.fit_circle(tcirc.tip_points(Rs, ps, T_PEN))
        np.testing.assert_allclose(f["centre"], C, atol=1e-9)
        self.assertAlmostEqual(f["radius"], R, places=9)
        self.assertGreater(f["normal"] @ N, 1 - 1e-12)
        self.assertGreater(f["normal"][2], 0)                 # points up

    def test_wrong_pen_length_moves_the_centre(self):
        rng = np.random.default_rng(4)
        Rs, ps = tcirc.synthetic(T_PEN, C, N, R, [0, 120, 240], rng)
        f = tcirc.fit_circle(tcirc.tip_points(Rs, ps, T_PEN + [0, 0, 0.005]))
        self.assertGreater(np.linalg.norm(f["centre"] - C), 0.001)

    def test_points_on_a_line_are_flagged(self):
        P = np.array([[0.4, -0.3, 0.2], [0.41, -0.3, 0.2], [0.42, -0.3, 0.2001]])
        self.assertTrue(any("line" in w for w in tcirc.warnings(tcirc.fit_circle(P), P)))

    def test_hole_yaml_is_read_by_the_app(self):
        rng = np.random.default_rng(5)
        Rs, ps = tcirc.synthetic(T_PEN, C, N, R, [0, 120, 240], rng)
        f = tcirc.fit_circle(tcirc.tip_points(Rs, ps, T_PEN))
        hole = Hole.from_yaml(tcirc.hole_yaml(f, 0.005, 1.0), {"hole": {"diameter_mm": 21.0}})
        np.testing.assert_allclose(hole.centre, C - 0.005 * N, atol=1e-9)
        np.testing.assert_allclose(hole.normal, N, atol=1e-9)
        up = tcirc.hole_yaml(f, 0.0, 1.0, normal=[0, 0, 2.0])
        np.testing.assert_allclose(up["plate_normal_base"], [0, 0, 1.0])


if __name__ == "__main__":
    unittest.main()
