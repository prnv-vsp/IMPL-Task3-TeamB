"""The touch_board job (Calibration page, "Touch the 4 corners automatically"): the pen touches 4 points a set
distance in from the corners, position control, every point stopped at the same force; the contacts give the board
where the pen really meets it (here 3 mm below the camera's plane, tilted 1 deg against it)."""
import os
os.environ.setdefault("RCMDRAW_NO_ROBOT", "1")      # tests never start a job on the real robot
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fake_franka"))

from rcmdraw.board import BoardGeometry
from rcmdraw.robot import jobs, touch_cal
from rcmdraw.robot.pose_runner import as_T
from rcmdraw.robot.touch import PlaneBoard, corner_targets


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


T_CAM = np.eye(4)                                   # the board as the camera sees it
T_CAM[:3, 3] = [0.30, -0.20, 0.0]
REAL = np.eye(4)                                    # where it really is: 3 mm lower, tilted 1 deg about its x
REAL[:3, :3] = rot_x(1.0)
REAL[:3, 3] = T_CAM[:3, 3] + [0.0, 0.0, -0.003]


class _Dur:
    def to_sec(self):
        return 0.001


class BoardRobot:
    """Robot and control session in one: the tip goes exactly where it is commanded; pressing into the real board
    costs 20 N/mm along its normal."""

    def __init__(self, T0, k=20000.0):
        self.T, self.k, self.mode, self.finished, self.cmds = T0.copy(), k, None, False, []
        self.real = PlaneBoard(REAL)

    def _state(self):
        s = type("S", (), {})()
        s.O_T_EE = s.O_T_EE_c = self.T.reshape(-1, order="F").tolist()
        s.F_T_EE = s.NE_T_EE = np.eye(4).reshape(-1, order="F").tolist()
        f = self.k * max(0.0, -self.real.height(self.T[:3, 3]))
        s.O_F_ext_hat_K = list(self.real.normal * f) + [0.0, 0.0, 0.0]
        s.dq = [0.0] * 7
        return s

    def read_once(self):
        return self._state()

    def readOnce(self):
        return self._state(), _Dur()

    def writeOnce(self, cmd):
        self.T = as_T(cmd.O_T_EE)
        self.cmds.append(self.T[:3, 3].copy())
        self.finished = cmd.motion_finished

    def start_cartesian_pose_control(self, mode):
        self.mode = mode
        return self

    def set_joint_impedance(self, K):
        pass

    def set_EE(self, T):
        pass


def run(T0, inset=30.0, f_stop=3.0):
    g = BoardGeometry(width_mm=380, height_mm=300)
    job = jobs.touch_board_job(T_CAM, g.width_mm, g.height_mm, inset, 0.336, f_stop=f_stop, speed_mm_s=5.0,
                               marker_mm=47.7)
    job["robot_ip"] = "fake"
    robot, statuses, logs = BoardRobot(T0), [], []
    old = jobs.connect
    jobs.connect = lambda ip, log: robot
    try:
        jobs.run_touch_board(job, lambda **kw: statuses.append(kw), logs.append, threading.Event())
    finally:
        jobs.connect = old
    final = [s for s in statuses if "state" in s][-1]
    run.statuses = statuses
    return robot, final, logs


def start_pose(height=0.15, tilt_deg=0.0):
    T0 = np.eye(4)
    T0[:3, :3] = np.diag([1.0, -1.0, -1.0]) @ rot_x(tilt_deg)
    T0[:3, 3] = PlaneBoard(T_CAM).to_base(0.19, 0.15, height)
    return T0


class CornerTargetTests(unittest.TestCase):
    def test_from_the_markers_inner_corners_along_the_diagonals(self):
        g = BoardGeometry(width_mm=400, height_mm=300)
        mid = np.array([200.0, 150.0])
        inner = {0: (25.0, 275.0), 1: (375.0, 275.0), 2: (375.0, 25.0), 3: (25.0, 25.0)}     # 50 mm markers
        pts = dict(corner_targets(g, 30.0, marker_mm=50.0))
        self.assertEqual(len(pts), 4)
        for i, corner in inner.items():
            p, corner = np.asarray(pts[f"marker {i}"]), np.asarray(corner)
            self.assertAlmostEqual(float(np.linalg.norm(p - corner)), 30.0, places=9)
            self.assertAlmostEqual(float(np.linalg.norm(p - mid)), np.linalg.norm(corner - mid) - 30.0, places=9)
        self.assertEqual(dict(corner_targets(g, 0.0))["marker 3"], (0.0, 0.0))        # 0: the marker centre
        with self.assertRaises(ValueError):
            corner_targets(g, 230.0, marker_mm=50.0)

    def test_pen_turned_into_the_board(self):
        b = PlaneBoard(REAL)
        R = b.tool_rotation(np.diag([1.0, -1.0, -1.0]) @ rot_x(20.0))
        np.testing.assert_allclose(R[:, 2], -b.normal, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)


class TouchBoardJobTests(unittest.TestCase):
    def test_finds_the_real_board_at_the_same_force(self):
        robot, final, logs = run(start_pose(tilt_deg=10.0))
        statuses = run.statuses
        self.assertEqual(final["state"], "done", final)
        self.assertTrue(robot.finished)
        import pylibfranka as plf
        self.assertEqual(robot.mode, plf.ControllerMode.JointImpedance)          # position control
        touch = final["touch"]
        self.assertEqual(len(touch["contacts"]), 4)
        forces = [s["forces"] for s in statuses if s.get("forces")][-1]           # the live force plot
        self.assertGreater(len(forces), 100)
        self.assertGreater(max(f for _, f in forces), 2.0)
        P = np.array(touch["contacts"])
        real = PlaneBoard(REAL)
        for x in P:
            self.assertLess(abs(real.height(x)), 0.0002)                       # on the real board (0.2 mm)
        for f in touch["forces_max"]:
            self.assertLess(f, 3.0 + 1.0)                                       # stopped at the same force
        f = touch_cal.fit_plane(P)
        tilt = np.degrees(np.arccos(np.clip(f["n"] @ real.normal, -1, 1)))
        self.assertLess(tilt, 0.05)
        X = np.array(robot.cmds)                                               # smooth command: no reflex
        a = np.diff(X, 2, axis=0) / 1e-6
        self.assertLess(np.linalg.norm(a, axis=1).max(), 1.0)                  # m/s^2 (Franka: 13)
        self.assertLess(np.linalg.norm(np.diff(a, axis=0), axis=1).max() / 1e-3, 500.0)   # jerk (Franka: 6500)
        g = BoardGeometry(width_mm=380, height_mm=300)
        for (name, xy), x in zip(corner_targets(g, 30.0, 47.7), P):
            u, v = g.to_drawing(*xy)
            self.assertLess(np.linalg.norm((x - PlaneBoard(T_CAM).to_base(u, v))[:2]), 0.001, name)   # at the target

    def test_contact_tick_is_fast(self):
        """The contact is computed after the run, not in the tick that stops a descent (that took ~6 ms: lost
        packets, communication_constraints_violation on the FR3)."""
        import time
        from rcmdraw.robot.touch import TouchPlan
        g = BoardGeometry(width_mm=380, height_mm=300)
        b = PlaneBoard(T_CAM)
        T0 = start_pose()
        plan = TouchPlan(g, b, T0[:3, 3], T0[:3, :3], speed=0.002, f_stop=3.0, targets=corner_targets(g, 60, 47.7))
        t, worst = 0.0, 0.0
        while plan.done_at is None and t < 200:
            pos, _, _ = plan(t)
            n = len(plan._finished)
            t0 = time.perf_counter()
            plan.observe(t, pos, 20000.0 * max(0.0, -0.004 - b.height(pos)) + 0.4)
            if len(plan._finished) > n:
                worst = max(worst, time.perf_counter() - t0)
            t += 0.001
        self.assertLess(worst, 0.0005)                                          # s, in the stopping tick
        for h in plan.result().heights_mm:
            self.assertAlmostEqual(h, -4.0, delta=0.15)

    def test_does_not_start_near_the_board(self):
        with self.assertRaisesRegex(RuntimeError, "above the board"):            # the robot process: state error
            run(start_pose(height=0.02))


if __name__ == "__main__":
    unittest.main()
