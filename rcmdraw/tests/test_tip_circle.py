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

    def test_tripod_rim_centre_height_and_hole_diameter(self):
        """3 points on a big rim (a tripod table top, r 150 mm): its centre and height are the RCM point; the hole
        diameter written is the one given, not the rim's."""
        rng = np.random.default_rng(6)
        c, n = np.array([0.45, 0.05, 0.31]), np.array([0.0, 0.0, 1.0])
        Rs, ps = tcirc.synthetic(T_PEN, c, n, 0.150, [15, 140, 255], rng)
        f = tcirc.fit_circle(tcirc.tip_points(Rs, ps, T_PEN))
        np.testing.assert_allclose(f["centre"], c, atol=1e-9)
        self.assertAlmostEqual(f["radius"], 0.150, places=9)
        d = tcirc.hole_yaml(f, 0.0, 1.0, diameter_mm=30.0)
        self.assertEqual(d["diameter_mm"], 30.0)
        self.assertAlmostEqual(d["measured_diameter_mm"], 300.0, places=2)
        hole = Hole.from_yaml(d, {"hole": {"diameter_mm": 21.0}})
        np.testing.assert_allclose(hole.centre, c, atol=1e-9)
        self.assertAlmostEqual(hole.diameter, 0.030)
        self.assertNotIn("diameter_mm", tcirc.hole_yaml(f, 0.0, 1.0))          # not given: rcm_setup's is used

    def test_save_hole_writes_backup_and_readable_file(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from rcmdraw import config
        rng = np.random.default_rng(7)
        Rs, ps = tcirc.synthetic(T_PEN, C, N, 0.150, [0, 120, 240], rng)
        f = tcirc.fit_circle(tcirc.tip_points(Rs, ps, T_PEN))
        with tempfile.TemporaryDirectory() as d:
            hole_path = Path(d) / "hole_calibration.local.yaml"
            hole_path.write_text("old: 1\n")
            with mock.patch.object(config, "HOLE", hole_path), mock.patch.object(config, "load_board", lambda: None), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                tcirc.save_hole(f, 0.0, 1.0, diameter_mm=30.0)
            backups = list(Path(d).glob("hole_calibration.before_*.local.yaml"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(), "old: 1\n")
            hole = Hole.from_yaml(str(hole_path), {"hole": {}})
            np.testing.assert_allclose(hole.centre, C, atol=1e-9)
            self.assertAlmostEqual(hole.diameter, 0.030)
            self.assertIn("RCM point", out.getvalue())


if __name__ == "__main__":
    unittest.main()
