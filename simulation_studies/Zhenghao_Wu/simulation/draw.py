"""Draw an SVG through the hole in the physics sim, without touching the hole plate or its legs.

    python draw.py                          # viewer: watch it draw robot-face.svg (ink appears on the board)
    python draw.py --svg ../rcmdraw/svg/impl-heart.svg --size 120 --speed 2
    python draw.py --headless               # no window: prints the report, writes the result images and a video

The motion plan is the app's own (rcmdraw): SVG -> strokes in the 150 mm circle -> rcm_strokes_plan (insert upright
through the hole, per stroke lower / press / draw / lift, pull out). Every planned pose has the pen axis through the
hole centre. The sim tracks the plan with joint torques only, as the FCI would:
  - stiff pose tracking at the pen tip with the arm's mass matrix (like Franka's own Cartesian pose controller that
    the team's runner uses), so the tube stays centred in the hole (0.17 mm per side at the edge of the 150 mm circle);
  - force control along the pen axis, as the team's runner does (rcmdraw/robot/rcm_runner.py): while the plan
    presses, the target moves deeper or back along the axis until the measured push is the planned force (1 N);
  - gravity and Coriolis compensation, a weak posture hold in the null space;
  - joint friction and damping compensation for the planned joint velocities (the FR3 model has Coulomb friction
    of 0.25 to 1.1 Nm per joint: uncompensated, the pen lags and sticks and slips on the board).
It records the ink (where the tip touches the board) and every contact and force on the stand.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole
from sim_model import build_model, hole_contacts, hole_geoms, ik

sys.path.insert(0, str(C.REPO / "rcmdraw"))
warnings.filterwarnings("ignore", message="A NumPy version")
from rcmdraw.board import BoardGeometry                                       # noqa: E402
from rcmdraw.config import limits, load_setup                                 # noqa: E402
from rcmdraw.drawing import load_svg, svg_to_strokes                          # noqa: E402
from rcmdraw.layout import circle_centre_mm, fit_in_circle, plan_drawing      # noqa: E402
from rcmdraw.robot.rcm import Hole as AppHole, RcmGeometry                     # noqa: E402
from rcmdraw.robot.rcm_plans import RcmSettings                               # noqa: E402

# Controller: stiff pose tracking at the pen tip, scaled by the arm's inertia there, plus the plan's push force
# along the pen axis
W = 2 * np.pi * 15               # rad/s: bandwidth in all 6 directions
FORCE_GAIN = 0.004               # m/s per N: the target along the pen axis moves this fast per N of force error
FORCE_MAX_SHIFT = 0.003          # m: at most this far beyond the planned depth (or back from it)
K_NULL, D_NULL = 5.0, 1.0        # posture hold in the null space (Nm/rad, Nms/rad)
FRICTION_V = 0.01                # rad/s: joint friction compensation fades in over this speed
INK_STEP = 0.0007                # m between ink points
OUT = C.HERE / "out"


def _log(R):
    """Rotation matrix -> rotation vector."""
    q, w = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, R.ravel())
    mujoco.mju_quat2Vel(w, q, 1.0)
    return w


def make_plan(svg, size_mm):
    """The app's pipeline on the sim's board and hole: (plan, summary, strokes, BoardGeometry)."""
    setup = load_setup()
    board = BoardGeometry.from_calibration(C.BOARD_YAML)
    geom = RcmGeometry.build(board.frame_for("pen"), AppHole.from_yaml(C.HOLE_YAML, setup))
    drawing = load_svg(Path(svg).read_bytes())
    strokes = svg_to_strokes(drawing, fit_in_circle(drawing, circle_centre_mm(board, geom), size_mm))
    plan, summary, _ = plan_drawing(board, geom, limits(setup), strokes, RcmSettings())
    if summary.problems:
        raise SystemExit("The app's check refuses this drawing:\n  " + "\n  ".join(summary.problems))
    return plan, summary, strokes, board


def sample(plan, dt=C.DT):
    """Plan on the sim's time grid: tip position, rotation, push force, velocities and accelerations."""
    ts = np.arange(0.0, plan.duration + dt, dt)
    P, R, F = np.zeros((len(ts), 3)), np.zeros((len(ts), 3, 3)), np.zeros(len(ts))
    for k, t in enumerate(ts):
        P[k], R[k], F[k] = plan(t)
    V, A = np.gradient(P, dt, axis=0), np.gradient(np.gradient(P, dt, axis=0), dt, axis=0)
    W = np.zeros_like(P)
    W[1:-1] = [_log(R[k + 1] @ R[k - 1].T) / (2 * dt) for k in range(1, len(ts) - 1)]
    return ts, P, R, F, V, A, W, np.gradient(W, dt, axis=0)


class Run:
    """Physics + controller + monitors, one step at a time."""

    def __init__(self, m, d, board, hole, traj, q_null):
        self.m, self.d, self.board, self.hole = m, d, board, hole
        self.ts, self.P, self.R, self.F, self.V, self.A, self.W, self.Wd = traj
        self.k, self.q_null = 0, q_null
        self.tcp = m.site("tcp").id
        self.tube, self.disc = m.geom("tube").id, m.geom("tool_disc").id
        self.pen_tip, self.board_g = m.geom("pen_tip").id, m.geom("board").id
        self.wedges = [g for g in hole_geoms(m) if m.geom(g).name.startswith("plate")]
        self.stand = set(hole_geoms(m))
        self.jp, self.jr, self.M = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
        self.ink, self.down = [], False
        self.shift, self.push = 0.0, 0.0                      # force control: target shift along the axis, last push
        self.max_rcm = self.max_track = self.max_push = 0.0
        self.min_clear, self.stand_hits, self.stand_force = 1.0, [], 0.0

    @property
    def done(self):
        return self.k >= len(self.ts) - 1

    def step(self):
        m, d, k = self.m, self.d, self.k
        mujoco.mj_jacSite(m, d, self.jp, self.jr, self.tcp)
        J = np.vstack([self.jp[:, :7], self.jr[:, :7]])
        if hasattr(d, "qM"):                                  # MuJoCo up to 3.x (tested 3.6)
            mujoco.mj_fullM(m, self.M, d.qM)
        else:                                                 # newer: mj_fullM(m, d, dst), as franka_sim does
            mujoco.mj_fullM(m, d, self.M)
        Minv = np.linalg.inv(self.M[:7, :7])
        Lam = np.linalg.inv(J @ Minv @ J.T + 1e-6 * np.eye(6))
        p, Rm = d.site_xpos[self.tcp].copy(), d.site_xmat[self.tcp].reshape(3, 3)
        z = Rm[:, 2]                                          # pen axis, out of the tip
        v = J @ d.qvel[:7]
        if self.F[k] > 0:                                     # pressing: move the target until push = planned
            self.shift += C.DT * FORCE_GAIN * (self.F[k] - self.push)
        else:                                                 # in the air: back to the plan
            self.shift -= np.clip(self.shift, -C.DT * 0.02, C.DT * 0.02)
        self.shift = float(np.clip(self.shift, -FORCE_MAX_SHIFT, FORCE_MAX_SHIFT))
        e_p, e_r = self.P[k] + self.shift * z - p, _log(self.R[k] @ Rm.T)
        de_p, de_r = self.V[k] - v[:3], self.W[k] - v[3:]
        lat = np.eye(3) - np.outer(z, z)
        kp, kd = W ** 2, 2 * W
        F = Lam @ np.r_[self.A[k] + kp * e_p + kd * de_p, self.Wd[k] + kp * e_r + kd * de_r]
        Jbar = Minv @ J.T @ Lam
        null = np.eye(7) - J.T @ Jbar.T
        qd_des = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.r_[self.V[k], self.W[k]])
        fric = m.dof_frictionloss[:7] * np.tanh(qd_des / FRICTION_V) + m.dof_damping[:7] * d.qvel[:7]
        tau = (J.T @ F + null @ (K_NULL * (self.q_null - d.qpos[:7]) - D_NULL * d.qvel[:7]) + d.qfrc_bias[:7]
               + fric)
        d.ctrl[:7] = np.clip(tau, -C.TAU_MAX, C.TAU_MAX)
        mujoco.mj_step(m, d)
        self.k += 1
        self._monitor(lat @ e_p)

    def _monitor(self, e_lat):
        m, d = self.m, self.d
        p, z = d.site_xpos[self.tcp], d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
        self.max_rcm = max(self.max_rcm, self.hole.axis_distance(p, z))
        self.max_track = max(self.max_track, float(np.linalg.norm(e_lat)))
        f6, push, touch = np.zeros(6), 0.0, None
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.stand:
                mujoco.mj_contactForce(m, d, i, f6)
                self.stand_force = max(self.stand_force, abs(f6[0]))
                self.stand_hits.append((round(self.ts[self.k], 3), m.geom(c.geom1).name, m.geom(c.geom2).name))
            elif pair == {self.pen_tip, self.board_g}:
                mujoco.mj_contactForce(m, d, i, f6)
                push = max(push, f6[0])
                touch = c.pos - self.board.height(c.pos) * self.board.normal      # on the board's surface
        self.max_push, self.push = max(self.max_push, push), push
        if touch is not None and push > 0.05:                 # ink where the tip presses on the board
            if not self.down:
                self.ink.append([])
            if not self.ink[-1] or np.linalg.norm(touch - self.ink[-1][-1]) > INK_STEP:
                self.ink[-1].append(touch)
        self.down = touch is not None and push > 0.05
        if self.k % 20 == 0:                                  # tube / disc clearance to the plate, every 20 ms
            ft = np.zeros(6)
            self.min_clear = min([self.min_clear] + [mujoco.mj_geomDistance(m, d, g, w, 0.01, ft)
                                                      for g in (self.tube, self.disc) for w in self.wedges])

    def report(self, summary):
        n_ink = sum(len(s) for s in self.ink)
        lines = [
            f"drawing: {summary.strokes} strokes, {summary.length_mm:.0f} mm, plan {summary.duration_s:.1f} s, "
            f"max tilt {summary.max_tilt_deg:.1f} deg, inside a {summary.max_circle_mm:.0f} mm circle",
            f"stand (plate + legs): {len(self.stand_hits)} contact steps, max force {self.stand_force:.3f} N"
            + ("  -> NOT TOUCHED" if not self.stand_hits else f"  first {self.stand_hits[:3]}"),
            f"tube in the hole: closest {1000 * self.min_clear:.3f} mm to the edge; "
            f"pen axis at most {1000 * self.max_rcm:.3f} mm from the hole centre",
            f"tracking across the pen: at most {1000 * self.max_track:.3f} mm; push on the board up to {self.max_push:.1f} N",
            f"ink: {len(self.ink)} strokes, {n_ink} points",
        ]
        return "\n".join(lines)


def ink_geoms(scn, ink, start=0, rgba=(0.05, 0.1, 0.45, 1)):
    """Add the ink as thin capsules to an MjvScene (from segment `start`); returns how many it holds."""
    n = 0
    for s in ink:
        for a, b in zip(s[:-1], s[1:]):
            n += 1
            if n <= start or scn.ngeom >= scn.maxgeom:
                continue
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0007, a + [0, 0, 0.0004], b + [0, 0, 0.0004])
            scn.ngeom += 1
    return n


def setup(svg, size):
    plan, summary, strokes, app_board = make_plan(svg, size)
    board, hole = Board.load(C.BOARD_YAML), Hole.load(C.HOLE_YAML)
    m = build_model(board, hole)
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    m.vis.scale.contactwidth = 0.0
    d = mujoco.MjData(m)
    d.qpos[:7] = C.Q_ABOVE_BOARD
    print(f"sampling the plan ({plan.duration:.0f} s) ...", flush=True)
    traj = sample(plan)
    ik(m, d, traj[1][0], traj[2][0])                          # start on the plan: pen upright above the hole
    return m, d, Run(m, d, board, hole, traj, d.qpos[:7].copy()), summary, strokes, app_board, board, hole


def viewer(a):
    import mujoco.viewer
    m, d, run, summary, *_ = setup(a.svg, a.size)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [0.375, -0.40, 0.06], 0.8, 150, -50
        t0, last = time.monotonic(), 0
        while v.is_running() and not run.done:
            target = (time.monotonic() - t0) * a.speed
            while run.ts[run.k] < target and not run.done:
                run.step()
            with v.lock():
                v.user_scn.ngeom = 0
                ink_geoms(v.user_scn, run.ink)
            v.sync()
            if run.ts[run.k] - last >= 2.0:
                last = run.ts[run.k]
                print(f"t {last:5.1f} s  stand contacts {len(run.stand_hits)}  tube clearance "
                      f"{1000 * run.min_clear:.3f} mm  axis {1000 * run.max_rcm:.3f} mm from c", flush=True)
            time.sleep(0.01)
        print(run.report(summary))
        while v.is_running():                                 # keep the result on screen
            v.sync()
            time.sleep(0.05)


def headless(a):
    import cv2
    m, d, run, summary, strokes, app_board, board, hole = setup(a.svg, a.size)
    OUT.mkdir(exist_ok=True)
    name = Path(a.svg).stem
    r = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.375, -0.40, 0.06], 0.75, 150, -50
    video = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    frame_every = round(a.speed / 30 / C.DT)                  # plan seconds per video frame
    t_wall = time.monotonic()
    while not run.done:
        run.step()
        if run.k % frame_every == 0:
            r.update_scene(d, cam)
            ink_geoms(r.scene, run.ink)
            img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(img, f"t {run.ts[run.k]:5.1f} s   x{a.speed:g}   stand contacts: {len(run.stand_hits)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            video.write(img)
        if run.k % 10000 == 0:
            print(f"  t {run.ts[run.k]:5.1f} s of {run.ts[-1]:.1f} s", flush=True)
    video.release()
    print(f"simulated {run.ts[-1]:.1f} s in {time.monotonic() - t_wall:.0f} s")

    # 3D view of the result
    r.update_scene(d, cam)
    ink_geoms(r.scene, run.ink)
    cv2.imwrite(str(OUT / f"{name}_3d.png"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
    # Top view of the board: planned strokes (grey) and the ink (blue), in the UI frame
    ppm, pad = 4, 20
    cx, cy = circle_centre_mm(app_board, RcmGeometry.build(app_board.frame_for("pen"),
                                                           AppHole.from_yaml(C.HOLE_YAML, load_setup())))
    half = C.DRAW_CIRCLE_DEFAULT * 500 + pad
    img = np.full((int(2 * half * ppm), int(2 * half * ppm), 3), 255, np.uint8)
    px = lambda x, y: (int((x - cx + half) * ppm), int((y - cy + half) * ppm))
    cv2.circle(img, px(cx, cy), int(C.DRAW_CIRCLE_DEFAULT * 500 * ppm), (230, 190, 150), 2, cv2.LINE_AA)
    cv2.drawMarker(img, px(cx, cy), (60, 60, 200), cv2.MARKER_CROSS, 30, 2)
    for s in strokes:
        cv2.polylines(img, [np.array([px(*p) for p in s.points], np.int32)], False, (200, 200, 200), 9, cv2.LINE_AA)
    dev = []
    plan_pts = np.vstack([np.array(s.points, float) for s in strokes])
    for s in run.ink:
        xy = np.array([app_board.from_base(p)[:2] for p in s])
        cv2.polylines(img, [np.array([px(*p) for p in xy], np.int32)], False, (120, 40, 10), 3, cv2.LINE_AA)
        dev += [np.min(np.linalg.norm(_densify(strokes) - q, axis=1)) for q in xy]
    cv2.imwrite(str(OUT / f"{name}_top.png"), img)
    print(run.report(summary))
    if dev:
        print(f"ink vs plan: mean {np.mean(dev):.2f} mm, max {np.max(dev):.2f} mm from the planned strokes")
    print(f"wrote {OUT / (name + '_top.png')}, {OUT / (name + '_3d.png')}, {OUT / (name + '.mp4')}")


def _densify(strokes, step=0.25):
    """Planned strokes as points every `step` mm (UI frame)."""
    out = []
    for s in strokes:
        p = np.array(s.points, float)
        for a, b in zip(p[:-1], p[1:]):
            n = max(int(np.linalg.norm(b - a) / step), 1)
            out.append(a + np.linspace(0, 1, n + 1)[:, None] * (b - a))
    return np.vstack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--svg", default=str(C.REPO / "rcmdraw" / "svg" / "robot-face.svg"))
    p.add_argument("--size", type=float, default=C.DRAW_CIRCLE_DEFAULT * 1000, help="drawing circle (mm)")
    p.add_argument("--speed", type=float, default=4.0, help="times real time")
    p.add_argument("--headless", action="store_true", help="no window: report, images and a video in out/")
    a = p.parse_args()
    headless(a) if a.headless else viewer(a)


if __name__ == "__main__":
    main()
