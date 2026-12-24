"""pylibfranka on the MuJoCo sim: the app's robot jobs (rcmdraw.robot.jobs) run unchanged on the simulator.

The app starts the robot process with this folder first on PYTHONPATH when the robot IP is "sim", so
`import pylibfranka` gives this module. The world is the TASK3 sim (sim_model.build_model: FR3 with torque motors,
the CAD tool and hole stand, board from calib/board.yaml, hole from calib/hole.yaml), and the FR3's own controllers
are emulated in torque, as the TASK2 MuJoCo fake did:
  start_joint_position_control   follows the commanded joints (computed torque)
  start_cartesian_pose_control   follows the commanded pose O_T_EE with the Cartesian impedance set by
                                 set_cartesian_impedance (D = 2 sqrt(K)), task-space inertia feed-forward, a joint
                                 null-space spring, gravity and Coriolis compensated, FR3 torque and torque-rate limits
O_F_ext_hat_K is the exact contact force on the tool (no estimation noise). O_T_EE = flange @ NE_T_EE (set_EE),
no Franka Hand (Desk: no end effector), so F_T_EE = NE_T_EE. Joint friction is off: the real FR3 compensates it.
The ink (where the pen tip presses on the board, as in Pranav's draw.py) shows in the viewer and is kept with the
joints between jobs (SIM_RESET=1 starts on a clean board).

Environment:
  SIM_VIEW=0          no viewer (default: a viewer when there is a display; the sim then runs in real time)
  SIM_TIP=0.350       flange face -> pen tip (m), default the sim's config.TIP_FROM_FLANGE
  SIM_STATE=<file>    where the arm's joints are kept between jobs (default simulation/.sim_state.json)
  SIM_RESET=1         start from the pose above the hole, not from the kept joints
  SIM_KEEP_VIEWER=0   close the viewer when the job ends (default: it stays until closed or the next sim job)
  SIM_DEBUG=1         print the tool's contacts (> 1 N, every 0.1 s) to stderr (-> the app log)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import config as C                                   # noqa: E402  (the sim's config.py)
from board import Board                              # noqa: E402
from hole import Hole                                # noqa: E402
import sim_model                                     # noqa: E402

FAKE = True
SIM_BACKEND = True
TAU_RATE_MAX = 1000.0                # Nm/s, FR3 torque rate limit
STATE_FILE = Path(os.environ.get("SIM_STATE", SIM / ".sim_state.json"))
INK_STEP = 0.0007                     # m between ink points
INK_MIN_N = 0.05                      # N: the tip leaves ink when it presses at least this hard
INK_RGBA = (0.05, 0.1, 0.45, 1.0)
VIEWER_MARK = SIM / ".sim_viewer"     # pid of the process whose viewer is the current one


def tip_from_flange() -> float:
    return float(os.environ.get("SIM_TIP", C.TIP_FROM_FLANGE))


# ---------------------------------------------------------------- enums and small types (pylibfranka API)
class RealtimeConfig(Enum):
    kEnforce = 0
    kIgnore = 1


class ControllerMode(Enum):
    JointImpedance = 0
    CartesianImpedance = 1


class RobotMode(Enum):
    Idle = 0
    Move = 1
    Reflex = 2

    def __str__(self):
        return f"RobotMode.{self.name}"


class Errors:
    def __str__(self):
        return "[]"


class Duration:
    def __init__(self, s):
        self._s = s

    def to_sec(self):
        return self._s


class JointPositions:
    def __init__(self, q):
        self.q = list(q)
        self.motion_finished = False


class CartesianPose:
    def __init__(self, O_T_EE):
        self.O_T_EE = list(O_T_EE)
        self.motion_finished = False


class RobotState:
    pass


def _flat(T):
    return np.asarray(T, float).reshape(-1, order="F").tolist()


def _T(flat):
    return np.asarray(flat, float).reshape(4, 4, order="F")


# ---------------------------------------------------------------- the world
def build():
    """The sim's model (FR3, CAD tool, board, hole stand). Returns (model, board, hole)."""
    board = Board.load(C.BOARD_YAML)
    hole = Hole.load(C.HOLE_YAML)
    return sim_model.build_model(board, hole, tip_from_flange()), board, hole


class World:
    def __init__(self):
        self.m, self.board, self.hole = build()
        # The FR3's own controllers compensate the joint friction; Menagerie's frictionloss (~1 Nm) would leave a
        # ~1.5 mm steady error that the real arm does not have. (Yash's torque-control sim keeps it.)
        self.m.dof_frictionloss[:7] = 0.0
        self.d = mujoco.MjData(self.m)
        self.flange = self.m.body("tool").id                              # body origin = flange face
        tool_bodies = {self.flange, self.m.body("pen").id}
        self.tool_geoms = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] in tool_bodies}
        self.NE_T_EE = np.eye(4)
        self.pen_tip, self.board_geom = self.m.geom("pen_tip").id, self.m.geom("board").id
        self.ink, self._down, self._ink_shown = [], False, -1     # ink on the board (as Pranav's draw.py)
        self.t = 0.0
        self.debug = os.environ.get("SIM_DEBUG") == "1"
        self.viewer = None
        self._wall0 = None
        self._start_pose()
        if os.environ.get("SIM_VIEW", "1") != "0" and os.environ.get("DISPLAY"):
            try:
                from mujoco import viewer as mj_viewer
                self.viewer = mj_viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
                self.viewer.cam.lookat[:] = self.hole.centre
                self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 1.3, 150, -25
                try:
                    VIEWER_MARK.write_text(str(os.getpid()))            # an older viewer still open closes now
                except OSError:
                    pass
            except Exception as exc:                                     # no OpenGL: run without a viewer
                print(f"sim: no viewer ({exc})", file=sys.stderr)

    def _start_pose(self):
        q = None
        if STATE_FILE.exists() and os.environ.get("SIM_RESET") != "1":
            try:
                q = json.loads(STATE_FILE.read_text())["q"]
            except Exception:
                q = None
        if q is not None:
            try:
                self.ink = [[np.asarray(p, float) for p in s] for s in json.loads(STATE_FILE.read_text()).get("ink", [])]
            except Exception:
                self.ink = []
        if q is None:                                                    # upright, tip 80 mm above the plate
            self.d.qpos[:7] = C.Q_ABOVE_BOARD
            p = self.hole.centre + self.hole.normal * (self.hole.thickness + 0.08)
            sim_model.ik(self.m, self.d, p, self.board.pen_down_rotation(), site="tcp")
        else:
            self.d.qpos[:7] = q
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def save(self):
        try:
            STATE_FILE.write_text(json.dumps({"q": self.d.qpos[:7].tolist(),
                                              "ink": [[p.tolist() for p in s] for s in self.ink]}))
        except OSError:
            pass

    # ---- kinematics
    def T_flange(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.flange].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.flange]
        return T

    def T_ee(self) -> np.ndarray:
        return self.T_flange() @ self.NE_T_EE

    def jacobian(self, point) -> np.ndarray:
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, np.asarray(point, float), self.flange)
        return np.vstack([jp[:, :7], jr[:, :7]])

    def mass(self) -> np.ndarray:
        M = np.zeros((self.m.nv, self.m.nv))
        if hasattr(self.d, "qM"):                                        # MuJoCo 3.x
            mujoco.mj_fullM(self.m, M, self.d.qM)
        else:                                                            # MuJoCo 4
            mujoco.mj_fullM(self.m, self.d, M)
        return M[:7, :7]

    def tool_force(self) -> np.ndarray:
        """Force the tool exerts on the world (base frame, N)."""
        F, f6 = np.zeros(3), np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self.tool_geoms or g2 in self.tool_geoms:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                f = c.frame.reshape(3, 3).T @ f6[:3]                     # on geom2 from geom1, world frame
                F += f if g1 in self.tool_geoms else -f
                if self.debug and np.linalg.norm(f) > 1.0 and int(round(self.t / C.DT)) % 100 == 0:
                    print(f"sim t={self.t:.2f}: {self.m.geom(g1).name} <-> {self.m.geom(g2).name} "
                          f"{np.linalg.norm(f):.1f} N", file=sys.stderr)
        return F

    # ---- ink: where the pen tip presses on the board (Pranav's draw.py), shown in the viewer
    def _ink(self):
        f6, push, touch = np.zeros(6), 0.0, None
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.pen_tip, self.board_geom}:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                push = max(push, f6[0])
                touch = c.pos - self.board.height(c.pos) * self.board.normal      # on the board's surface
        down = touch is not None and push > INK_MIN_N
        if down:
            if not self._down:
                self.ink.append([])
            if not self.ink[-1] or np.linalg.norm(touch - self.ink[-1][-1]) > INK_STEP:
                self.ink[-1].append(touch)
        self._down = down

    def _show_ink(self):
        n = sum(len(s) for s in self.ink)
        if n == self._ink_shown:
            return
        scn, lift = self.viewer.user_scn, self.board.normal * 0.0004
        with self.viewer.lock():
            scn.ngeom = 0
            for s in self.ink:
                for a, b in zip(s[:-1], s[1:]):
                    if scn.ngeom >= scn.maxgeom:
                        break
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                        np.array(INK_RGBA, np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0007, a + lift, b + lift)
                    scn.ngeom += 1
        self._ink_shown = n

    def state(self, q_d=None, O_T_EE_c=None) -> RobotState:
        s = RobotState()
        s.q = self.d.qpos[:7].tolist()
        s.dq = self.d.qvel[:7].tolist()
        s.q_d = list(q_d) if q_d is not None else s.q
        T = self.T_ee()
        s.O_T_EE = _flat(T)
        s.O_T_EE_c = _flat(O_T_EE_c if O_T_EE_c is not None else T)
        s.O_T_EE_d = s.O_T_EE_c
        s.F_T_EE = _flat(self.NE_T_EE)
        s.NE_T_EE = _flat(self.NE_T_EE)
        s.O_F_ext_hat_K = list(self.tool_force()) + [0.0, 0.0, 0.0]
        s.K_F_ext_hat_K = s.O_F_ext_hat_K
        s.tau_J = self.d.qfrc_actuator[:7].tolist()
        s.robot_mode = RobotMode.Idle
        s.current_errors = s.last_motion_errors = Errors()
        s.time = Duration(self.t)
        return s

    def step(self, tau):
        self.d.ctrl[:7] = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        mujoco.mj_step(self.m, self.d)
        self.t += C.DT
        if int(round(self.t / C.DT)) % 4 == 0:
            self._ink()
        if self.viewer is not None:
            if self._wall0 is None:
                self._wall0 = time.perf_counter() - self.t
            ahead = self.t - (time.perf_counter() - self._wall0)
            if ahead > 0:
                time.sleep(ahead)                                        # real time, so the viewer shows it right
            if int(round(self.t / C.DT)) % 16 == 0:
                if self.viewer.is_running():
                    self._show_ink()
                    self.viewer.sync()

    def close(self):
        """At the end of the robot process: keep the joints; the viewer stays open (the arm as it ended) until it is
        closed, the next sim job opens its own, or SIM_KEEP_VIEWER=0."""
        self.save()
        if self.viewer is not None and os.environ.get("SIM_KEEP_VIEWER", "1") != "0":
            me, end = str(os.getpid()), time.time() + 3600
            while self.viewer.is_running() and time.time() < end:
                try:
                    if VIEWER_MARK.read_text().strip() != me:
                        break
                except OSError:
                    break
                self.viewer.sync()
                time.sleep(0.05)
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None


# ---------------------------------------------------------------- control sessions
def _rot_err(R_d, R):
    E = R_d @ R.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


class _Control:
    def __init__(self, robot, kind):
        self.r, self.w, self.kind, self.finished = robot, robot.w, kind, False
        self.q_d = self.w.d.qpos[:7].copy()
        self.q_ns = self.q_d.copy()
        self.T_d = self.w.T_ee()
        self.tau_prev = self.w.d.qfrc_bias[:7].copy()
        self.v_prev = np.zeros(6)

    def readOnce(self):
        return self.w.state(self.q_d, self.T_d), Duration(C.DT)

    def writeOnce(self, cmd):
        if self.finished:
            raise RuntimeError("sim: writeOnce after motion_finished")
        w, d = self.w, self.w.d
        q, dq = d.qpos[:7].copy(), d.qvel[:7].copy()
        bias = d.qfrc_bias[:7].copy()
        if self.kind == "joint":
            q_new = np.asarray(cmd.q, float)
            dq_d = (q_new - self.q_d) / C.DT
            self.q_d = q_new
            w0 = 40.0
            tau = w.mass() @ (w0 ** 2 * (self.q_d - q) + 2 * w0 * (dq_d - dq)) + bias
        else:
            T_new = _T(cmd.O_T_EE)
            v_d = np.r_[(T_new[:3, 3] - self.T_d[:3, 3]) / C.DT, _rot_err(T_new[:3, :3], self.T_d[:3, :3]) / C.DT]
            self.T_d = T_new
            T = w.T_ee()
            J = w.jacobian(T[:3, 3])
            err = np.r_[self.T_d[:3, 3] - T[:3, 3], _rot_err(self.T_d[:3, :3], T[:3, :3])]
            R6 = np.kron(np.eye(2), T[:3, :3])                           # stiffness per axis of the EE frame
            K = np.asarray(self.r.K_cart, float)
            Kb, Db = R6 @ np.diag(K) @ R6.T, R6 @ np.diag(2 * np.sqrt(K)) @ R6.T
            a_d, self.v_prev = (v_d - self.v_prev) / C.DT, v_d
            Minv = np.linalg.inv(w.mass())
            Lam = np.linalg.inv(J @ Minv @ J.T + 1e-6 * np.eye(6))       # task-space inertia: feed forward a_d
            wrench = Kb @ err + Db @ (v_d - J @ dq) + Lam @ a_d
            N = np.eye(7) - J.T @ np.linalg.pinv(J).T
            tau = J.T @ wrench + N @ (10.0 * (self.q_ns - q) - 2 * np.sqrt(10.0) * dq) + bias
        rate = TAU_RATE_MAX * C.DT
        tau = self.tau_prev + np.clip(tau - self.tau_prev, -rate, rate)
        self.tau_prev = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        w.step(self.tau_prev)
        if cmd.motion_finished:
            self.finished = True
            self._hold()

    def _hold(self, seconds=0.3):
        """After the motion: hold the last joints a moment (the real arm brakes), keep the joints for the next job."""
        q_h = self.w.d.qpos[:7].copy()
        for _ in range(int(seconds / C.DT)):
            d = self.w.d
            tau = self.w.mass() @ (900.0 * (q_h - d.qpos[:7]) - 60.0 * d.qvel[:7]) + d.qfrc_bias[:7]
            self.w.step(tau)
        self.w.save()


class Robot:
    def __init__(self, ip, realtime_config=None):
        self.ip = ip
        self.w = World()
        self.K_cart = [3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0]
        self._lock = threading.Lock()
        import atexit
        atexit.register(self.w.close)

    def read_once(self):
        mujoco.mj_forward(self.w.m, self.w.d)
        return self.w.state()

    def set_collision_behavior(self, *a):
        pass

    def set_joint_impedance(self, K):
        pass

    def set_cartesian_impedance(self, K):
        self.K_cart = list(K)

    def set_EE(self, NE_T_EE):
        self.w.NE_T_EE = _T(NE_T_EE)

    def set_K(self, EE_T_K):
        pass

    def automatic_error_recovery(self):
        pass

    def stop(self):
        pass

    def start_joint_position_control(self, mode):
        return _Control(self, "joint")

    def start_cartesian_pose_control(self, mode):
        return _Control(self, "cartesian")


class Gripper:
    def __init__(self, ip):
        raise RuntimeError("sim: no Franka Hand on this robot")
