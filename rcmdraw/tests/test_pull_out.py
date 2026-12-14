"""The pen in the hole after a stop or a reflex: Go to home refuses (a joint move would drag the tube through the
plate), Pull out of the hole slides it up along its own axis until the tip is above the plate."""
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fake_franka"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcmdraw.robot import jobs  # noqa: E402
from rcmdraw.robot.pose_runner import as_T  # noqa: E402
from rcmdraw.robot.rcm import Hole  # noqa: E402

C = np.array([0.5, 0.0, 0.3])          # hole centre; plate 5 mm with a fillet: its top face 5 mm above C
N = np.array([0.0, 0.0, 1.0])
HOLE = Hole(centre=C, normal=N, diameter=0.021, thickness=0.005, fillet=0.005)
L = 0.3                                # pen length (flange -> tip)


def tip_pose(tip, tilt_deg=0.0):
    """Pen tip pose, z (towards the tip) pointing down, tilted about x."""
    t = np.radians(tilt_deg)
    R = np.array([[1.0, 0.0, 0.0], [0.0, -np.cos(t), np.sin(t)], [0.0, -np.sin(t), -np.cos(t)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tip
    return T


def job(**kw):
    board = type("B", (), {"T_base_drawing": np.eye(4)})()
    return {"kind": "pull_out", "robot_ip": "fake", **jobs.pen_fields(board, HOLE, L), **kw}


class _State:
    def __init__(self, T_tip):
        F_T_tip = np.eye(4)
        F_T_tip[2, 3] = L
        flat = list(np.asarray(T_tip).reshape(-1, order="F"))
        self.O_T_EE = self.O_T_EE_c = flat
        self.F_T_EE = list(F_T_tip.reshape(-1, order="F"))       # EE = the tip
        self.O_F_ext_hat_K = [0.0] * 6
        self.q = [0.0] * 7


class _Dur:
    def to_sec(self):
        return 0.001


class Arm:
    """Follows the commanded tip pose exactly (EE = the tip throughout)."""

    def __init__(self, T_tip):
        self.T = np.asarray(T_tip, float)

    def set_joint_impedance(self, *_):
        pass

    def set_EE(self, *_):
        pass

    def read_once(self):
        return _State(self.T)

    def start_cartesian_pose_control(self, mode):
        return self

    def readOnce(self):
        return _State(self.T), _Dur()

    def writeOnce(self, cmd):
        self.T = as_T(cmd.O_T_EE)


class InHoleTests(unittest.TestCase):
    def test_where_the_pen_is(self):
        inside, below, off = jobs.pen_in_hole(tip_pose(C + [0, 0, -0.020]), HOLE, N)
        self.assertTrue(inside)
        self.assertAlmostEqual(below, 0.025)
        self.assertAlmostEqual(off, 0.0)
        tilted = tip_pose(C + [0, 0.02 * np.tan(np.radians(10)), -0.020], 10.0)    # tilted, axis through C
        self.assertTrue(jobs.pen_in_hole(tilted, HOLE, N)[0])
        self.assertFalse(jobs.pen_in_hole(tip_pose(C + [0, 0, 0.040]), HOLE, N)[0])        # above the plate
        self.assertFalse(jobs.pen_in_hole(tip_pose(C + [0.1, 0, -0.020]), HOLE, N)[0])     # beside the plate

    def test_home_refuses_with_the_pen_in_the_hole(self):
        j = job()
        why = jobs.pen_in_hole_reason(j, _State(tip_pose(C + [0, 0, -0.020])))
        self.assertIn("in the hole", why)
        self.assertIsNone(jobs.pen_in_hole_reason(j, _State(tip_pose(C + [0, 0, 0.040]))))
        self.assertIsNone(jobs.pen_in_hole_reason({"kind": "home"}, _State(tip_pose(C))))   # nothing known: no check
        arm, log = Arm(tip_pose(C + [0, 0, -0.020])), []
        with self.assertRaisesRegex(RuntimeError, "Not moving home: the pen is in the hole"):
            jobs.run_home({**j, "kind": "home"}, lambda **kw: None, log.append, threading.Event(), robot=arm)


class PullOutTests(unittest.TestCase):
    def run_job(self, T_tip):
        arm, log, status = Arm(T_tip), [], {}
        with mock.patch.object(jobs, "connect", lambda ip, log: arm):
            jobs.run_pull_out(job(), lambda **kw: status.update(kw), log.append, threading.Event())
        return arm, status, log

    def test_slides_out_along_the_pen(self):
        T0 = tip_pose(C + [0, 0.025 * np.tan(np.radians(8)), -0.020], 8.0)   # tilted 8°, axis through C
        arm, status, log = self.run_job(T0)
        self.assertEqual(status["state"], "done", status)
        tip = arm.T[:3, 3]
        self.assertAlmostEqual(float((tip - C) @ N) - HOLE.top, jobs.PULL_OUT_ABOVE, places=4)
        a = T0[:3, 2]
        d = tip - T0[:3, 3]
        self.assertLess(np.linalg.norm(d - (d @ a) * a), 1e-6)                # straight along the pen
        np.testing.assert_allclose(arm.T[:3, :3], T0[:3, :3], atol=1e-9)      # not turned
        self.assertFalse(jobs.pen_in_hole(arm.T, HOLE, N)[0])

    def test_not_in_the_hole_does_nothing(self):
        T0 = tip_pose(C + [0, 0, 0.050])
        arm, status, _ = self.run_job(T0)
        self.assertEqual(status["state"], "done")
        self.assertIn("not in the hole", status["message"])
        np.testing.assert_allclose(arm.T, T0)

    def test_axis_off_the_centre_refuses(self):
        with self.assertRaisesRegex(RuntimeError, "by hand"):
            self.run_job(tip_pose(C + [0, 0.008, -0.020]))


if __name__ == "__main__":
    unittest.main()
