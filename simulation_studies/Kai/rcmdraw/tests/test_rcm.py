"""RCM geometry, workspace check and the motion plan through the hole, on a board tilted by 2 deg with the hole
220 mm above it."""
import unittest

import numpy as np

from rcmdraw.board import BoardGeometry
from rcmdraw.drawing.strokes import Stroke
from rcmdraw.layout import maximum_safe_circle_stroke
from rcmdraw.robot.rcm import (Hole, Limits, RcmGeometry, axis_distance, check, hole_clearance, max_tilt,
                               min_rotation)
from rcmdraw.robot.rcm_plans import RcmSettings, rcm_strokes_plan

H = 0.220
DOWN = np.diag([1.0, -1.0, -1.0])            # Franka "hand down" orientation


def tilted_board():
    a = np.radians(2.0)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.35, -0.15, 0.02]
    return T


def setup(thickness=0.005):
    T = tilted_board()
    board = BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T)
    c = T[:3, 3] + T[:3, :3] @ np.array([0.225, 0.150, H])        # above the board's middle
    geom = RcmGeometry.build(T, Hole(centre=c, thickness=thickness), DOWN)
    return board, geom


class RotationTests(unittest.TestCase):
    def test_min_rotation(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            a, b = rng.normal(size=3), rng.normal(size=3)
            R = min_rotation(a, b)
            self.assertTrue(np.allclose(R @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-9))
            self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-9))
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)
        R = min_rotation([0, 0, 1], [0, 0, -1])                       # opposite directions
        self.assertTrue(np.allclose(R @ [0, 0, 1], [0, 0, -1]))
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.board, self.geom = setup()

    def test_centre_and_height(self):
        self.assertAlmostEqual(self.geom.height, H, places=9)
        cu, cv = self.geom.centre_uv
        self.assertAlmostEqual(cu, 0.225, places=9)
        self.assertAlmostEqual(cv, 0.150, places=9)
        self.assertAlmostEqual(self.geom.tilt(cu, cv), 0.0, places=9)
        self.assertTrue(np.allclose(self.geom.rotation(cu, cv), self.geom.R_ref, atol=1e-9))

    def test_axis_through_hole_everywhere(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            u, v = rng.uniform(0.1, 0.35), rng.uniform(0.05, 0.25)
            lift = rng.uniform(-0.003, 0.05)
            T = self.geom.pose(u, v, lift)
            self.assertLess(axis_distance(T, self.geom.c), 1e-9)
            self.assertTrue(np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9))
            # the tool z axis points from the hole towards the tip
            self.assertGreater((T[:3, 3] - self.geom.c) @ T[:3, 2], 0)

    def test_lift_moves_along_axis_above_board(self):
        u, v = 0.30, 0.20
        tilt = self.geom.tilt(u, v)
        on = self.board.from_base(self.geom.tip(u, v, 0.0))
        self.assertAlmostEqual(on[2], 0.0, places=9)
        self.assertAlmostEqual(on[0], 300.0, places=6)
        self.assertAlmostEqual(on[1], 300 - 200.0, places=6)
        up = self.board.from_base(self.geom.tip(u, v, 0.010))
        self.assertAlmostEqual(up[2], 0.010 * np.cos(tilt), places=9)

    def test_tilt_at_circle_edges(self):
        cu, cv = self.geom.centre_uv
        self.assertAlmostEqual(np.degrees(self.geom.tilt(cu + 0.075, cv)), 18.82, places=1)   # 150 mm circle
        self.assertAlmostEqual(np.degrees(self.geom.tilt(cu, cv + 0.100)), 24.44, places=1)   # 200 mm circle

    def test_roll_continuous(self):
        """Small steps on the board give small rotations, also across the centre."""
        cu, cv = self.geom.centre_uv
        prev = None
        for x in np.linspace(-0.1, 0.1, 401):
            R = self.geom.rotation(cu + x, cv + 0.3 * x)
            if prev is not None:
                ang = np.arccos(np.clip((np.trace(R @ prev.T) - 1) / 2, -1, 1))
                self.assertLess(ang, 0.01)
            prev = R

    def test_build_keeps_roll_of_start(self):
        yaw = np.radians(30)
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        geom = RcmGeometry.build(tilted_board(), self.geom.hole, Rz @ DOWN)
        self.assertTrue(np.allclose(geom.R_ref[:, 2], -tilted_board()[:3, 2]))
        self.assertGreater(geom.R_ref[:, 0] @ (Rz @ DOWN)[:, 0], 0.99)


class HoleTests(unittest.TestCase):
    def test_clearance_upright_and_tilted(self):
        self.assertAlmostEqual(hole_clearance(0.0, 0.021, 0.005, 0.012), 0.0045, places=9)
        self.assertLess(hole_clearance(np.radians(24), 0.021, 0.005, 0.012), 0.0045)

    def test_max_tilt_inverts_clearance(self):
        for t, s, cl in [(0.005, 0.012, 0.0), (0.008, 0.015, 0.001), (0.0, 0.010, 0.002)]:
            th = max_tilt(0.021, t, s, cl)
            self.assertAlmostEqual(hole_clearance(th, 0.021, t, s), cl, places=9)
        self.assertEqual(max_tilt(0.021, 0.005, 0.022), 0.0)

    def test_funnel_from_the_cad(self):
        """Our plate: Ø21 at the bottom face, R5 top edge, 5 mm thick; the Ø19 tube passes it."""
        hole = Hole(centre=np.zeros(3), diameter=0.021, thickness=0.005, fillet=0.005)
        self.assertAlmostEqual(hole.clearance(0.0, 0.019), 0.001, places=9)          # 1 mm per side upright
        self.assertAlmostEqual(hole.top, 0.005)
        self.assertAlmostEqual(hole.bottom, 0.0)
        # the 150 mm circle at 220 mm (18.8°) still passes, with ~0.2 mm
        self.assertGreater(hole.clearance(np.arctan(0.075 / 0.220), 0.019), 0.0001)
        th = hole.max_tilt(0.019, 0.0001)
        self.assertAlmostEqual(hole.clearance(th, 0.019), 0.0001, places=7)
        self.assertTrue(np.radians(19) < th < np.radians(21))
        # the rounded edge is tighter than the bare 21 mm circle: the tube leans into the funnel above it
        self.assertLess(hole.clearance(np.radians(18), 0.019), hole_clearance(np.radians(18), 0.021, 0.0, 0.019))
        # fillet 0 is the straight hole
        self.assertAlmostEqual(max_tilt(0.021, 0.005, 0.012, 0.001, fillet=0.0), max_tilt(0.021, 0.005, 0.012, 0.001))

    def test_from_yaml(self):
        hole = Hole.from_yaml({"centre_base_m": [0.5, 0, 0.3], "uncertainty_mm": 1.5},
                              {"hole": {"diameter_mm": 21.0, "plate_thickness_mm": 5.0, "fillet_mm": 5.0}})
        self.assertAlmostEqual(hole.fillet, 0.005)
        self.assertAlmostEqual(hole.diameter, 0.021)
        self.assertAlmostEqual(hole.thickness, 0.005)
        self.assertAlmostEqual(hole.uncertainty, 0.0015)
        self.assertIsNone(hole.normal)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.board, self.geom = setup()
        self.cu, self.cv = self.geom.centre_uv

    def test_inside_is_fine(self):
        pts = [[self.cu + 0.07, self.cv, 0.0], [self.cu, self.cv - 0.07, 0.01]]
        self.assertEqual(check(self.geom, Limits(circle_diameter=0.15), pts), [])

    def test_outside_circle(self):
        problems = check(self.geom, Limits(circle_diameter=0.15), [[self.cu + 0.09, self.cv, 0.0]])
        self.assertEqual(len(problems), 1)
        self.assertIn("drawing circle", problems[0])

    def test_tilted_at_plate(self):
        problems = check(self.geom, Limits(), [[self.cu + 0.02, self.cv, H]])
        self.assertTrue(any("upright" in p for p in problems))
        self.assertEqual(check(self.geom, Limits(), [[self.cu, self.cv, H + 0.03]]), [])

    def test_hole_clearance(self):
        lim = Limits(shaft_diameter=0.016, min_clearance=0.001)
        self.assertEqual(check(self.geom, lim, [[self.cu + 0.03, self.cv, 0.0]]), [])
        self.assertTrue(any("hole edge" in p for p in check(self.geom, lim, [[self.cu + 0.095, self.cv, 0.0]])))

    def test_flange_height(self):
        lim = Limits(pen_length=0.26, flange_above_plate=0.03)
        self.assertEqual(check(self.geom, lim, [[self.cu, self.cv, 0.0]]), [])       # flange 37.5 mm above
        self.assertTrue(any("flange" in p for p in check(self.geom, lim, [[self.cu + 0.09, self.cv, 0.0]])))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.board, self.geom = setup()
        cx, cy = self.board.from_drawing(*self.geom.centre_uv)
        self.square = [Stroke([(cx - 40, cy - 40), (cx + 40, cy - 40), (cx + 40, cy + 40), (cx - 40, cy + 40),
                               (cx - 40, cy - 40)]),
                       Stroke([(cx - 60, cy), (cx + 60, cy)])]
        self.start = self.geom.c + 0.08 * self.geom.n_board + np.array([0.05, 0.03, 0.0])
        self.plan = rcm_strokes_plan(self.geom, self.board, self.square, self.start, DOWN, RcmSettings())

    def poses(self, dt=0.001):
        ts = np.arange(0, self.plan.duration + dt, dt)
        return ts, [self.plan(t) for t in ts]

    def test_starts_at_start_and_ends_above_hole(self):
        p0, R0, _ = self.plan(0.0)
        self.assertTrue(np.allclose(p0, self.start))
        self.assertTrue(np.allclose(R0, DOWN))
        p1, R1, f1 = self.plan(self.plan.duration)
        above = (p1 - self.geom.c) @ self.geom.n_board
        self.assertAlmostEqual(above, self.geom.hole.thickness / 2 + RcmSettings().above_plate, places=9)
        self.assertTrue(np.allclose(R1, self.geom.R_ref, atol=1e-9))
        self.assertEqual(f1, 0.0)

    def test_axis_through_hole_after_approach(self):
        ts, poses = self.poses(0.01)
        for t, (p, R, _) in zip(ts, poses):
            if t >= self.plan.approach_s:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p
                self.assertLess(axis_distance(T, self.geom.c), 1e-9, f"t = {t:.2f}")

    def test_no_jumps(self):
        """Commanded tip positions and orientations change smoothly tick by tick (1 kHz)."""
        ts, poses = self.poses()
        P = np.array([p for p, _, _ in poses])
        v = np.diff(P, axis=0) / 0.001
        self.assertLess(np.linalg.norm(v, axis=1).max(), 0.15)
        a = np.diff(v, axis=0) / 0.001
        self.assertLess(np.linalg.norm(a, axis=1).max(), 3.0)
        w = [np.linalg.norm(np.arccos(np.clip((np.trace(R2 @ R1.T) - 1) / 2, -1, 1))) / 0.001
             for (_, R1, _), (_, R2, _) in zip(poses[:-1], poses[1:])]
        self.assertLess(max(w), 1.0)                                     # rad/s

    def test_draws_on_the_board_and_inside_the_circle(self):
        rs = RcmSettings()
        uvl = self.plan.samples()
        drawing = uvl[np.isclose(uvl[:, 2], -rs.depth)]
        self.assertGreater(len(drawing), 100)
        r = [self.geom.radius(u, v) for u, v, _ in uvl]
        self.assertLessEqual(max(r), 0.0601 * np.sqrt(2) + 1e-6)
        self.assertEqual(check(self.geom, Limits(circle_diameter=0.2, shaft_diameter=0.012, pen_length=0.30),
                               uvl), [])

    def test_hover_never_touches(self):
        plan = rcm_strokes_plan(self.geom, self.board, self.square, None, None, RcmSettings(hover=0.005))
        uvl = plan.samples()
        self.assertGreaterEqual(uvl[:, 2].min(), 0.005 - 1e-12)
        self.assertEqual(plan.approach_s, 0.0)
        self.assertTrue(all(plan.virtual_at(t)[1] == 0.0 for t in np.linspace(0, plan.duration, 50)))


class MaximumCircleTests(unittest.TestCase):
    def setUp(self):
        self.board, self.geom = setup()
        self.geom.hole.diameter = 0.021
        self.geom.hole.fillet = 0.005

    def test_builds_closed_maximum_safe_circle(self):
        limits = Limits(circle_diameter=0.200, shaft_diameter=0.019, min_clearance=0.0001)
        stroke, diameter = maximum_safe_circle_stroke(self.board, self.geom, limits)

        self.assertEqual(stroke.source, "maximum-safe-circle")
        self.assertEqual(len(stroke.points), 721)
        self.assertTrue(np.allclose(stroke.points[0], stroke.points[-1]))
        self.assertGreater(diameter, 0.150)
        self.assertLessEqual(diameter, limits.circle_diameter)

        x, y = np.asarray(stroke.points[:-1]).T
        u, v = self.board.to_drawing(x, y)
        clearances = [self.geom.hole.clearance(self.geom.tilt_in_hole(a, b), limits.shaft_diameter)
                      for a, b in zip(u, v)]
        self.assertGreaterEqual(min(clearances), limits.min_clearance - 1e-9)
        plan = rcm_strokes_plan(self.geom, self.board, [stroke], rs=RcmSettings())
        self.assertEqual(check(self.geom, limits, plan.samples(0.02)), [])

    def test_respects_board_drawable_area(self):
        self.board.margin_mm = 120.0
        limits = Limits(circle_diameter=0.200, shaft_diameter=0.019, min_clearance=0.0001)
        stroke, diameter = maximum_safe_circle_stroke(self.board, self.geom, limits)
        self.assertLessEqual(diameter, 0.060 + 1e-9)


if __name__ == "__main__":
    unittest.main()
