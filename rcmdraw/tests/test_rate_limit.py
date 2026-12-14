"""Rate limiter against the robot's last accepted command (libfranka's limitRate, missing in pylibfranka's
readOnce / writeOnce path)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcmdraw.robot import rate_limit as rl  # noqa: E402


class Robot:
    """What the robot accepted: pose, velocity, acceleration (O_T_EE_c, O_dP_EE_c, O_ddP_EE_c). A lost command:
    it goes on with constant acceleration."""

    def __init__(self, T):
        self.T, self.v, self.a = T.copy(), np.zeros(6), np.zeros(6)

    def state(self):
        s = type("S", (), {})()
        s.O_T_EE_c = self.T.reshape(-1, order="F").tolist()
        s.O_dP_EE_c, s.O_ddP_EE_c = list(self.v), list(self.a)
        return s

    def accept(self, T):
        v = np.r_[(T[:3, 3] - self.T[:3, 3]) / rl.DT, rl.rotvec(T[:3, :3] @ self.T[:3, :3].T) / rl.DT]
        jerk = ((v - self.v) / rl.DT - self.a) / rl.DT
        self.a = (v - self.v) / rl.DT
        self.v, self.T = v, T.copy()
        return jerk

    def go_on(self):                                    # no command this tick
        self.v = self.v + self.a * rl.DT
        T = np.eye(4)
        T[:3, 3] = self.T[:3, 3] + self.v[:3] * rl.DT
        T[:3, :3] = rl.rotmat(self.v[3:] * rl.DT) @ self.T[:3, :3]
        self.T = T


def plan(t):
    """A smooth line at 30 mm/s with a slow turn: well within the limits."""
    T = np.eye(4)
    s = 0.03 * t
    T[:3, 3] = [0.4 + s, 0.0, 0.3]
    T[:3, :3] = rl.rotmat(np.array([0.0, 0.0, 0.2 * t]))
    return T


class LimiterTests(unittest.TestCase):
    def test_a_smooth_plan_goes_through_unchanged(self):
        robot, lim = Robot(plan(0.0)), rl.CartesianLimiter()
        for k in range(1, 2000):
            T = lim.limit(plan(k * rl.DT), robot.state())
            robot.accept(T)
        self.assertLess(np.abs(T - plan(1999 * rl.DT)).max(), 1e-9)
        self.assertLess(lim.limited, 200)               # only the start: from rest to 30 mm/s in one tick is a jump,
                                                        # the command joins the plan within ~0.15 s, without ringing

    def test_a_lost_command_does_not_become_a_jump(self):
        """The robot misses commands and goes on by itself; then the plan's next pose comes. Without the limiter
        the jerk the robot sees is far above the FR3's 4500 m/s^3; with it, within the limit, and the command is
        back on the plan within a few ms."""
        def run(limited):
            robot, lim = Robot(plan(0.0)), rl.CartesianLimiter()
            worst = 0.0
            for k in range(1, 1500):
                want = plan(k * rl.DT)
                if k == 300:                            # the robot was speeding up the turn: it overshoots
                    robot.a[3:] = [0.0, 0.0, 5.0]
                if 300 <= k < 303:                      # 3 commands lost
                    robot.go_on()
                    continue
                T = lim.limit(want, robot.state()) if limited else want
                worst = max(worst, float(np.linalg.norm(robot.accept(T)[:3])))
            return worst, float(np.abs(robot.T[:3, 3] - plan(1499 * rl.DT)[:3, 3]).max())
        raw, _ = run(False)
        jerk, off = run(True)
        self.assertGreater(raw, 4500.0)
        self.assertLessEqual(jerk, rl.TRANS[2] * 1.001)
        self.assertLess(off, 1e-6)                      # back on the plan

    def test_the_rotation_stays_a_rotation(self):
        """The robot hands its accepted pose back with tiny rounding errors (here: the x column 1e-8 too long).
        Built on that tick after tick, the command's rotation drifted off orthonormal until libfranka rejected
        it after 2.4 s ("invalid transformation in motion generator", threshold 1e-5)."""
        robot, lim = Robot(plan(0.0)), rl.CartesianLimiter()
        worst = 0.0
        for k in range(1, 3000):
            T = lim.limit(plan(k * rl.DT), robot.state())
            R = T[:3, :3]
            worst = max(worst, float(np.abs(np.linalg.norm(R, axis=0) - 1).max()),
                        float(np.abs(np.linalg.norm(R, axis=1) - 1).max()))
            robot.accept(T)
            robot.T[:3, 0] *= 1.0 + 1e-8                # the rounding error in O_T_EE_c
        self.assertLess(worst, 1e-6)

    def test_rotation_vector_round_trip(self):
        rng = np.random.default_rng(1)
        for w in rng.normal(scale=0.01, size=(100, 3)):
            np.testing.assert_allclose(rl.rotvec(rl.rotmat(w)), w, atol=1e-12)
            R = rl.rotmat(w * 30)                       # the loop's float versions give the same
            np.testing.assert_allclose(rl._rotvec(tuple(R.ravel())), rl.rotvec(R), atol=1e-12)
            np.testing.assert_allclose(np.reshape(rl._rotmat_mul(tuple(w), tuple(R.ravel())), (3, 3)),
                                       rl.rotmat(w) @ R, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
