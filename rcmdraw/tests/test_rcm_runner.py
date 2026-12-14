"""The drawing runner through the hole: on a fake arm that follows the commanded pose exactly, with a board that
pushes back like a spring. The pen axis stays through the hole, the force along the pen settles at the set value,
and a lateral force, an axis off the hole or a stop request end the run smoothly."""
import os
os.environ.setdefault("RCMDRAW_NO_ROBOT", "1")
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fake_franka"))

from rcmdraw.board import BoardGeometry                                   # noqa: E402
from rcmdraw.drawing.strokes import Stroke                                # noqa: E402
from rcmdraw.robot.jobs import draw_job, start_check                      # noqa: E402
from rcmdraw.robot.pose_runner import as_T                                # noqa: E402
from rcmdraw.robot.rcm import Hole, RcmGeometry                           # noqa: E402
from rcmdraw.robot.rcm_plans import RcmSettings, rcm_strokes_plan         # noqa: E402
from rcmdraw.robot.rcm_runner import Safety, run_rcm_plan                 # noqa: E402

K_BOARD = 3000.0            # N/m: the board (and pen) as a spring, about Franka's Cartesian stiffness


class _Dur:
    def to_sec(self):
        return 0.001


class Arm:
    """Follows the commanded tip pose exactly; the board (z = 0) pushes back along its normal when the tip is below
    it; `extra(t, T)` adds a force (base frame)."""

    def __init__(self, T0, extra=None, offset=None):
        self.T, self.t, self.extra, self.offset, self.finished, self.cmds = T0.copy(), 0.0, extra, offset, False, 0

    def readOnce(self):
        self.t += 0.001
        T = self.T.copy()
        if self.offset is not None:
            T[:3, 3] += self.offset(self.t)
        F = np.zeros(3)
        if T[2, 3] < 0:
            F[2] = K_BOARD * -T[2, 3]
        if self.extra is not None:
            F = F + self.extra(self.t, T)
        s = type("S", (), {})()
        s.O_T_EE = T.reshape(-1, order="F").tolist()
        s.O_F_ext_hat_K = list(F) + [0.0, 0.0, 0.0]
        return s, _Dur()

    def writeOnce(self, cmd):
        self.T = as_T(cmd.O_T_EE)
        self.finished = cmd.motion_finished
        self.cmds += 1


def setup(strokes=None, rs=None):
    T_board = np.eye(4)                                     # board frame = base frame, board at z = 0
    board = BoardGeometry(width_mm=300, height_mm=300, T_base_drawing=T_board)
    hole = Hole(centre=np.array([0.15, 0.15, 0.22]), diameter=0.021, thickness=0.005, fillet=0.005)
    R0 = np.diag([1.0, -1.0, -1.0])                         # pen straight down
    geom = RcmGeometry.build(T_board, hole, R0)
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R0, [0.15, 0.15, 0.30]          # tip 75 mm above the plate top, above the hole
    # board mm: x right, y down from the top-left marker; the hole is above (150, 150)
    strokes = strokes or [Stroke(points=[(130, 150), (170, 150)]), Stroke(points=[(150, 120), (150, 180)])]
    rs = rs or RcmSettings(speed=0.03)             # 1 N along the pen
    plan = rcm_strokes_plan(geom, board, strokes, T0[:3, 3], R0, rs)
    return board, hole, geom, T0, plan, rs


class RunnerTests(unittest.TestCase):
    def test_draws_through_the_hole_with_force_along_the_pen(self):
        board, hole, geom, T0, plan, rs = setup()
        arm = Arm(T0)
        reason, log, limiter = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n)
        self.assertEqual(reason, "done")
        self.assertTrue(arm.finished)
        a = log.arrays()
        virtual = a["plan_t"] >= plan.approach_s
        self.assertLess(a["rcm_mm"][virtual].max(), 1e-6)          # the axis passes the hole centre exactly
        drawing = a["stroke"] >= 0
        self.assertGreater(a["axial_n"][drawing].max(), 0.7)
        self.assertLess(a["axial_n"].max(), 4.0)
        # force settles at the set value while drawing (1 N, mean over the contact samples)
        self.assertAlmostEqual(limiter.wipe_force_mean, rs.push_n, delta=0.3)
        # ends upright above the plate, out of the hole
        self.assertGreater(arm.T[2, 3], 0.22 + 0.005 + 0.02)
        self.assertIsNone(start_check(geom, arm.T[:3, 3], rs.above_plate))

    def test_lateral_force_stops_smoothly(self):
        board, hole, geom, T0, plan, rs = setup()
        arm = Arm(T0, extra=lambda t, T: np.array([8.0, 0, 0]) if t > 6.0 else np.zeros(3))
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n, Safety(max_lateral_n=6.0))
        self.assertIn("SAFETY STOP", reason)
        self.assertIn("sideways", reason)
        a = log.arrays()
        step = np.linalg.norm(np.diff(a["target"], axis=0), axis=1)
        self.assertLess(step.max(), 0.002)                          # no jump in the commanded pose (10 ms samples)
        self.assertLess(a["plan_t"][-1], plan.duration)

    def test_axis_off_the_hole_stops(self):
        board, hole, geom, T0, plan, rs = setup()
        arm = Arm(T0, offset=lambda t: np.array([0.005, 0, 0]) if t > 5.0 else np.zeros(3))   # > the 2 mm feedback
        reason, _, _ = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n, Safety(max_rcm_mm=2.0))
        self.assertIn("from the hole centre", reason)

    def test_finishes_only_once_the_arm_is_at_rest(self):
        """A compliant arm lags the plan: after a safety stop the motion is finished only once it is at rest (the
        real FR3 raised "Motion finished commanded, but the robot is still moving"), and the reason is logged."""

        class LagArm(Arm):
            def __init__(self, T0, **kw):
                super().__init__(T0, **kw)
                self.cmd, self.v = T0.copy(), np.zeros(3)

            def readOnce(self):
                s, d = super().readOnce()
                s.dq = [float(np.linalg.norm(self.v)) / 0.3] * 7          # ~ joint speed for a 0.3 m lever
                return s, d

            def writeOnce(self, cmd):
                self.cmd = as_T(cmd.O_T_EE)
                w = 15.0                                                  # lags like the impedance-controlled arm
                acc = w * w * (self.cmd[:3, 3] - self.T[:3, 3]) - 2 * w * self.v
                self.v = self.v + 0.001 * acc
                self.T[:3, :3] = self.cmd[:3, :3]
                self.T[:3, 3] = self.T[:3, 3] + 0.001 * self.v
                self.finished = cmd.motion_finished
                self.speed_at_finish = float(np.linalg.norm(self.v))
                self.cmds += 1

        board, hole, geom, T0, plan, rs = setup()
        arm = LagArm(T0, offset=lambda t: np.array([0.005, 0, 0]) if t > 5.0 else np.zeros(3))
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n, Safety(max_rcm_mm=2.0))
        self.assertIn("from the hole centre", reason)
        self.assertTrue(arm.finished)
        self.assertLess(arm.speed_at_finish * 1000, 2.0)                   # at rest (< 2 mm/s) when finished
        self.assertTrue(any("SAFETY STOP" in e for e in log.events))
        self.assertTrue(any("at rest" in e for e in log.events))
        self.assertIn("SAFETY STOP", log.summary())

    def test_rcm_feedback_pulls_the_axis_back(self):
        """An arm that sags 0.5 mm sideways (compliance): the feedback shifts the pose until the axis passes c."""
        board, hole, geom, T0, plan, rs = setup()
        arm = Arm(T0, offset=lambda t: np.array([0.0005, -0.0003, 0]) if t > 3.0 else np.zeros(3))
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n)
        self.assertEqual(reason, "done")
        a = log.arrays()
        late = a["t"] > 5.0
        self.assertLess(np.median(a["rcm_mm"][late]), 0.05)
        self.assertAlmostEqual(np.median(a["rcm_corr_mm"][late]), np.hypot(0.5, 0.3), delta=0.1)
        off = Arm(T0, offset=lambda t: np.array([0.0005, -0.0003, 0]) if t > 3.0 else np.zeros(3))
        _, log0, _ = run_rcm_plan(lambda: off, plan, lambda: False, rs.push_n, Safety(rcm_gain=0.0))
        self.assertGreater(np.median(log0.arrays()["rcm_mm"][log0.arrays()["t"] > 5.0]), 0.3)

    def test_never_jumps_at_the_start(self):
        """The plan built from a stale pose (the flange taken for the tip, 290 mm along the pen): no move at all."""
        board, hole, geom, T0, plan, rs = setup()
        T_arm = T0.copy()
        T_arm[:3, 3] -= 0.29 * T0[:3, 2]                    # the arm's real tip is the pen length further on
        arm = Arm(T_arm)
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, rs.push_n)
        self.assertIn("SAFETY STOP", reason)
        self.assertIn("not moved", reason)
        self.assertEqual(arm.cmds, 1)
        self.assertTrue(arm.finished)
        self.assertTrue(np.allclose(arm.T, T_arm))          # the only command: hold where it is

    def test_stop_request(self):
        board, hole, geom, T0, plan, rs = setup()
        arm = Arm(T0)
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: arm.t > 3.0, rs.push_n)
        self.assertEqual(reason, "stopped by the user")
        self.assertTrue(arm.finished)

    def test_dry_run_never_touches(self):
        board, hole, geom, T0, plan, rs = setup(rs=RcmSettings(hover=0.02))
        arm = Arm(T0)
        reason, log, limiter = run_rcm_plan(lambda: arm, plan, lambda: False, None)
        self.assertEqual(reason, "done")
        self.assertIsNone(limiter)
        self.assertGreater(log.arrays()["tip"][:, 2].min(), 0.015)

    def test_start_must_be_above_the_plate(self):
        board, hole, geom, T0, plan, rs = setup()
        self.assertIsNone(start_check(geom, [0.15, 0.15, 0.30], rs.above_plate))
        self.assertIn("out of the hole", start_check(geom, [0.15, 0.15, 0.20], rs.above_plate))
        self.assertIn("out of the hole", start_check(geom, [0.30, 0.0, 0.10], rs.above_plate))

    def test_job_round_trip(self):
        board, hole, geom, T0, plan, rs = setup()
        job = draw_job(board, hole, [Stroke(points=[(130, 150), (170, 150)])], rs, 0.33)
        import json
        job = json.loads(json.dumps(job))
        self.assertEqual(job["kind"], "draw")
        self.assertAlmostEqual(job["hole"]["fillet"], 0.005)
        self.assertEqual(RcmSettings(**job["settings"]), rs)


class _ArmWithC(Arm):
    """Arm + the state fields run_draw reads (commanded pose, F_T_EE, NE_T_EE)."""

    def readOnce(self):
        s, d = super().readOnce()
        s.O_T_EE_c = list(s.O_T_EE)
        return s, d


class FakeRobot:
    """The robot object run_draw gets from connect(): records the impedances set and the controller mode."""

    def __init__(self, T0):
        self.arm = _ArmWithC(T0)
        self.mode, self.calls = None, []

    def read_once(self):
        s, _ = self.arm.readOnce()
        s.F_T_EE = list(np.eye(4).ravel(order="F"))
        s.NE_T_EE = list(np.eye(4).ravel(order="F"))
        return s

    def set_cartesian_impedance(self, K):
        self.calls.append("cartesian_impedance")

    def set_joint_impedance(self, K):
        self.calls.append("joint_impedance")

    def set_EE(self, T):
        pass

    def start_cartesian_pose_control(self, mode):
        self.mode = mode
        return self.arm


class AdmittanceTests(unittest.TestCase):
    """"admittance": the stiff joint controller follows the poses; only while the pen is on the board the force
    control moves the pose along the pen to hold the force. On a stiff contact (the pen rigid in the tube, the arm
    stiff) the limiter's default gain rings up to the 4 N stop; ADMITTANCE_GAIN holds ~1 N."""

    def _run(self, k, gain, board_mm=0.0, along="pen"):
        from rcmdraw.robot.jobs import ADMITTANCE_DEPTH
        board, hole, geom, T0, plan, rs = setup(rs=RcmSettings(speed=0.03, depth=ADMITTANCE_DEPTH))
        off = board_mm / 1000
        arm = Arm(T0, extra=lambda t, T: np.array([0.0, 0.0, k * max(0.0, off - T[2, 3])
                                                   - K_BOARD * max(0.0, -T[2, 3])]))     # only the stiff board
        arm.Rs = []
        write = arm.writeOnce
        arm.writeOnce = lambda cmd: (arm.Rs.append(as_T(cmd.O_T_EE)[:3, :3]), write(cmd))
        self.arm = arm
        reason, log, lim = run_rcm_plan(lambda: arm, plan, lambda: False, 1.0,
                                        Safety(max_axial_n=4.0, rcm_gain=0.0), force_gain=gain, force_along=along)
        return reason, log.arrays(), lim

    def test_holds_the_force_on_a_stiff_board_only_while_drawing(self):
        from rcmdraw.robot.jobs import ADMITTANCE_GAIN
        for k in (5000.0, 50000.0):                                  # 5 and 50 N/mm
            for board_mm in (0.0, -0.5):                             # the board as calibrated / 0.5 mm lower
                reason, a, lim = self._run(k, ADMITTANCE_GAIN, board_mm)
                self.assertEqual(reason, "done", (k, board_mm))
                self.assertAlmostEqual(lim.wipe_force_mean, 1.0, delta=0.35)
                on = (a["stroke"] >= 0) & (a["axial_n"] > 0.3)
                self.assertLess(a["axial_n"][on].max(), 3.0)
                self.assertLess(np.abs(a["lift_offset_mm"][a["stroke"] < 0]).max(), 1e-9)   # position control there

    def test_force_along_the_board_normal(self):
        """force_along "normal": the force straight into the board is held (the board pushes along its normal, z);
        the tip moves along the normal and the axis still passes the hole centre exactly."""
        from rcmdraw.robot.jobs import ADMITTANCE_GAIN
        for k in (5000.0, 50000.0):
            for board_mm in (0.0, -0.5):
                reason, a, lim = self._run(k, ADMITTANCE_GAIN, board_mm, along="normal")
                R = self.arm.Rs                                                   # every commanded rotation
                step = [np.arccos(np.clip((np.trace(R[i + 1] @ R[i].T) - 1) / 2, -1, 1)) for i in range(len(R) - 1)]
                self.assertLess(max(step), 0.002, "the commanded rotation jumps (pen through the hole centre?)")
                self.assertEqual(reason, "done", (k, board_mm))
                self.assertAlmostEqual(lim.wipe_force_mean, 1.0, delta=0.35)
                self.assertLess(a["rcm_mm"][a["plan_t"] > 3.0].max(), 1e-6)       # axis through c (mm)
                self.assertLess(np.abs(a["lift_offset_mm"][a["stroke"] < 0]).max(), 1e-9)
        with self.assertRaises(ValueError):
            self._run(5000.0, ADMITTANCE_GAIN, along="sideways")

    def test_the_impedance_gain_rings_on_a_stiff_board(self):
        reason, a, lim = self._run(50000.0, 0.004)
        self.assertIn("SAFETY STOP", reason)


class ControlModeTests(unittest.TestCase):
    """run_draw: control "position" = the robot's joint impedance controller, no force control along the pen;
    "impedance" = Cartesian impedance with force control. Position is the default (UI, draw_cli, draw_job)."""

    def _run(self, control, rs=None, board_mm=None):
        import threading
        import pylibfranka as plf
        from rcmdraw.robot import jobs
        board, hole, geom, T0, plan, rs = setup(rs=rs)
        job = draw_job(board, hole, [Stroke(points=[(140, 150), (160, 150)])], rs, 0.33, control=control)
        job["robot_ip"] = "fake"
        robot, statuses, logs = FakeRobot(T0), [], []
        if board_mm is not None:                       # the real board this far above the calibrated plane
            off = board_mm / 1000
            robot.arm.extra = lambda t, T: np.array([0.0, 0.0, 5000.0 * max(0.0, off - T[2, 3])
                                                     - K_BOARD * max(0.0, -T[2, 3])])
        self.statuses = statuses
        old = jobs.connect
        jobs.connect = lambda ip, log: robot
        try:
            jobs.run_draw(job, lambda **kw: statuses.append(kw), logs.append, threading.Event())
        finally:
            jobs.connect = old
        final = [s for s in statuses if "state" in s][-1]
        return robot, final, logs, plf

    def test_live_view_shows_the_pen_down_with_force_control_on_a_higher_board(self):
        """Admittance on a board 1.5 mm above the calibration: the pen draws there (pressing ~1 N), the live view must
        show it down (red dot, drawn line), not "1 mm above the plane: up"."""
        from rcmdraw.robot.jobs import ADMITTANCE_DEPTH
        robot, final, logs, plf = self._run("admittance", RcmSettings(speed=0.03, depth=ADMITTANCE_DEPTH), board_mm=1.5)
        self.assertEqual(final["state"], "done", final)
        live = [s for s in self.statuses if "tool_down" in s]
        self.assertTrue(any(s["tool_down"] for s in live))
        trace = [s["trace"] for s in self.statuses if "trace" in s][-1]
        drawn = max((len(seg) for seg in trace), default=0)
        self.assertGreater(drawn, 20)                  # the 20 mm line, every 0.5 mm

    def test_position_control(self):
        robot, final, logs, plf = self._run("position", RcmSettings(speed=0.03, depth=0.0))
        self.assertEqual(final["state"], "done", final)
        self.assertEqual(robot.mode, plf.ControllerMode.JointImpedance)
        self.assertIn("joint_impedance", robot.calls)
        self.assertNotIn("cartesian_impedance", robot.calls)
        self.assertTrue(any("POSITION control" in t and "no force control" in t and "RCM feedback off" in t
                            for t in logs), logs)
        self.assertTrue(any("force control: mean" in t for t in logs) is False)

    def test_position_control_is_the_default(self):
        board, hole, geom, T0, plan, rs = setup()
        self.assertEqual(draw_job(board, hole, [Stroke(points=[(140, 150), (160, 150)])], rs, 0.33)["control"],
                         "position")

    def test_admittance_position_control_with_force_only_while_drawing(self):
        from rcmdraw.robot.jobs import ADMITTANCE_DEPTH
        robot, final, logs, plf = self._run("admittance", RcmSettings(speed=0.03, depth=ADMITTANCE_DEPTH))
        self.assertEqual(final["state"], "done", final)
        self.assertEqual(robot.mode, plf.ControllerMode.JointImpedance)          # stiff everywhere
        self.assertNotIn("cartesian_impedance", robot.calls)
        self.assertTrue(any("force control along the pen only on the board" in t and "RCM feedback off" in t
                            for t in logs), logs)
        self.assertTrue(any("force control: mean" in t for t in logs), logs)
        board, hole, geom, T0, plan, rs = setup()
        job = draw_job(board, hole, [Stroke(points=[(140, 150), (160, 150)])], rs, 0.33, control="admittance",
                       force_along="normal")
        self.assertEqual(job["force_along"], "normal")

    def test_impedance_control(self):
        robot, final, logs, plf = self._run("impedance")
        self.assertEqual(final["state"], "done", final)
        self.assertEqual(robot.mode, plf.ControllerMode.CartesianImpedance)
        self.assertIn("cartesian_impedance", robot.calls)
        self.assertTrue(any("force control: mean" in t for t in logs), logs)

    def test_run_log_saved_when_libfranka_raises(self):
        import tempfile
        from rcmdraw.robot import jobs
        arm_read = _ArmWithC.readOnce

        def failing(self):
            if self.t > 0.5:
                raise RuntimeError("Motion finished commanded, but the robot is still moving!")
            return arm_read(self)
        _ArmWithC.readOnce = failing
        old_dir = jobs.RUN_DIR
        try:
            with tempfile.TemporaryDirectory() as d:
                jobs.RUN_DIR = d
                with self.assertRaises(RuntimeError):
                    self._run("position", RcmSettings(speed=0.03, depth=0.0))
                saved = list(Path(d).glob("draw-*.npz"))
                self.assertEqual(len(saved), 1)
                a = np.load(saved[0])
                self.assertIn("RuntimeError: Motion finished", str(a["reason"]))
                self.assertGreater(len(a["t"]), 10)
        finally:
            _ArmWithC.readOnce = arm_read
            jobs.RUN_DIR = old_dir

    def test_strokes_have_no_acceleration_steps(self):
        line = [Stroke(points=[(150, 150), (180, 150)])]
        jerks = []
        for kw in (dict(stroke_smooth_s=0.0), {}, dict(min_jerk_strokes=True)):
            board, hole, geom, T0, plan, rs = setup(strokes=line, rs=RcmSettings(speed=0.03, **kw))
            ts = np.arange(0, plan.duration, 0.001)
            P = np.array([plan(t)[0] for t in ts])
            jerks.append(np.abs(np.diff(P, 3, axis=0)).max() / 0.001 ** 3)
        self.assertGreater(jerks[0], 100)          # constant-acceleration ramps (as before): acceleration steps
        self.assertLess(jerks[1], 25)              # default: the ramps smoothed over 50 ms
        self.assertLess(jerks[2], 10)              # one minimum-jerk move

    def test_min_jerk_circle_is_smooth(self):
        th = np.linspace(0, 2 * np.pi, 6284)
        circle = [Stroke(points=[(150 + 10 * np.cos(a), 150 + 10 * np.sin(a)) for a in th])]
        board, hole, geom, T0, plan, rs = setup(strokes=circle, rs=RcmSettings(speed=0.03, min_jerk_strokes=True))
        ts = np.arange(0, plan.duration, 0.001)
        P = np.array([plan(t)[0] for t in ts])
        self.assertLess(np.linalg.norm(np.diff(P, 3, axis=0), axis=1).max() / 0.001 ** 3, 50)
        on = np.array([k >= 0 for k in map(plan.stroke_at, ts)])
        r = np.hypot(P[on, 0] - 0.15, P[on, 1] - 0.15)
        down = P[on, 2] < 1e-4                                   # on the board: the circle, 10 mm round the centre
        self.assertLess(np.abs(r[down] - 0.010).max(), 5e-5)    # 0.3 mm press along the 2.6° tilted pen

    def test_depth_tilt_presses_deeper_top_right_only_smoothly(self):
        th = np.linspace(0, 2 * np.pi, 6284)
        circle = [Stroke(points=[(150 + 10 * np.cos(a), 150 - 10 * np.sin(a)) for a in th])]   # UI y down
        board, hole, geom, T0, plan, rs = setup(strokes=circle, rs=RcmSettings(
            speed=0.03, depth=0.0, min_jerk_strokes=True, depth_right=0.01, depth_up=0.01))
        ts = np.arange(0, plan.duration, 0.001)
        P = np.array([plan(t)[0] for t in ts])
        down = P[:, 2] < 0.0005
        on = P[down]
        tr = on[(on[:, 0] > 0.155) & (on[:, 1] > 0.155)]          # top right in the base frame (board = base, v up)
        bl = on[(on[:, 0] < 0.145) & (on[:, 1] < 0.145)]
        self.assertLess(tr[:, 2].min(), -0.00012)                 # ~0.14 mm deeper at 45 deg
        self.assertGreater(bl[:, 2].min(), 0.0)                   # above the board on the opposite side
        self.assertLess(np.linalg.norm(np.diff(P, 3, axis=0), axis=1).max() / 0.001 ** 3, 50)

    def test_unknown_control_is_refused(self):
        board, hole, geom, T0, plan, rs = setup()
        with self.assertRaises(ValueError):
            draw_job(board, hole, [Stroke(points=[(140, 150), (160, 150)])], rs, 0.33, control="torque")



class PoseTableTests(unittest.TestCase):
    def test_looked_up_poses_are_the_computed_ones(self):
        """Without force control and RCM feedback the loop looks the pose up (computed for every ms before the
        motion): the same commands as computing it every tick, in about half the time per tick."""
        from rcmdraw.robot import loop_bench as lb
        geom, board, T0, R0, _ = lb._setup()
        stroke = Stroke(points=[(140.0, 150.0), (160.0, 150.0)])
        plan = rcm_strokes_plan(geom, board, [stroke], T0[:3, 3], R0, RcmSettings(speed=0.03, depth=0.0))
        targets = []
        for gain in (0.0, 1e-12):                     # 0: the table; > 0 (no effect): computed every tick
            arm = lb.SimArm(T0)
            reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, None, Safety(rcm_gain=gain))
            self.assertEqual(reason, "done")
            targets.append(np.asarray(log.target))
        self.assertEqual(targets[0].shape, targets[1].shape)
        self.assertLess(np.abs(targets[0] - targets[1]).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
