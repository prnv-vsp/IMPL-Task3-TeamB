"""TCP (pen tip) calibration by pivoting (Yash's tcp_pivot) and the set_EE that puts O_T_EE on the tip whatever end
effector Desk has set."""
import contextlib
import io
import unittest

import numpy as np

from rcmdraw.robot import tcp_pivot
from rcmdraw.robot.jobs import ne_to_tip
from rcmdraw.robot.pose_runner import to_flat


def _rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class _State:
    def __init__(self, O_T_F, F_T_NE, NE_T_EE=np.eye(4)):
        F_T_EE = F_T_NE @ NE_T_EE
        self.O_T_EE, self.F_T_EE, self.NE_T_EE = to_flat(O_T_F @ F_T_EE), to_flat(F_T_EE), to_flat(NE_T_EE)


HAND = np.eye(4)                                     # Desk: Franka Hand
HAND[:3, :3], HAND[2, 3] = _rotz(-45), 0.1034


class PivotTests(unittest.TestCase):
    def test_selftest(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(tcp_pivot.selftest())

    def test_pivot_from_robot_states_with_the_hand_set_in_desk(self):
        t_true, c_true = np.array([0.0006, -0.0004, 0.2875]), np.array([0.5, 0.1, 0.02])
        down = np.diag([1.0, -1.0, -1.0])
        poses = []
        for axis, deg in [(None, 0), ((1, 0, 0), 30), ((1, 0, 0), -30), ((0, 1, 0), 30), ((0, 1, 0), -30)]:
            R = down if axis is None else tcp_pivot._rot(axis, deg) @ down
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, c_true - R @ t_true
            R_, p_, spread = tcp_pivot.pose_from_states([_State(T, HAND)] * 3)
            self.assertLess(spread, 1e-9)
            poses.append((R_, p_))
        r = tcp_pivot.solve_pivot(np.array([R for R, _ in poses]), np.array([p for _, p in poses]))
        self.assertTrue(np.allclose(r["t"], t_true, atol=1e-6))
        self.assertEqual(tcp_pivot.warnings(r, [R for R, _ in poses]), [])
        setup = {}
        tcp_pivot.to_setup(setup, r["t"])
        self.assertAlmostEqual(setup["pen"]["length_mm"], 287.5, places=1)
        self.assertEqual(setup["pen"]["tip_offset_mm"], [0.6, -0.4])

    def test_one_axis_is_flagged(self):
        down = np.diag([1.0, -1.0, -1.0])
        R = np.array([down @ tcp_pivot._rot((0, 0, 1), a) for a in (0, 60, 120, 180)])
        p = np.array([-Ri @ [0, 0, 0.3] for Ri in R])
        w = tcp_pivot.warnings(tcp_pivot.solve_pivot(R, p), R)
        self.assertTrue(any("do not determine" in x for x in w))


class SetEETests(unittest.TestCase):
    def test_ee_on_the_tip_whatever_desk_sets(self):
        F_T_tip = np.eye(4)
        F_T_tip[:3, 3] = [0.0006, -0.0004, 0.2875]
        O_T_F = np.eye(4)
        O_T_F[:3, 3] = [0.4, 0.0, 0.5]
        for F_T_NE, NE_T_EE in [(np.eye(4), np.eye(4)), (HAND, np.eye(4)), (HAND, F_T_tip)]:
            ne = ne_to_tip(_State(O_T_F, F_T_NE, NE_T_EE), F_T_tip)
            self.assertTrue(np.allclose(O_T_F @ F_T_NE @ ne, O_T_F @ F_T_tip))


if __name__ == "__main__":
    unittest.main()
