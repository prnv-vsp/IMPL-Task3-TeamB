"""Find the hole with the flange camera, correct its calibrated position, insert the pen and draw a circle.

    python vision_circle.py                  # viewer; each photo (annotated) appears in the top-right corner
    python vision_circle.py --headless       # no window: report, annotated photos, images and a video in out/
    python vision_circle.py --no-vision      # the same with the calibration as it is (to compare: it misses)
    python vision_circle.py --hole-error 1.5 -1.0 1.0 --start 0 0.14 0.14

The sim's true hole is where calib/hole.yaml says. The robot is given a calibration that is off by `--hole-error`
(mm, default 1.5, -1.0, 1.0: 1.8 mm sideways, more than the 1 mm per side the Ø 19 tube has in the Ø 21 hole), as
after the stand was moved or measured badly. Sequence:

  1. start: the pen tip `--start` (m, default 14 cm towards +y and 14 cm up, 20 cm) from the believed hole, the pen
     pointing at it; the camera sees the whole stand
  2. photo 1: the rim of the hole (red ring) is found in the image, each rim pixel's ray is cut with the plate's top
     plane and a circle is fitted there -> the hole centre (vision.py)
  3. move upright above that estimate (tip 6 cm above c), photo 2 from straight above; the two views together also
     give the plate's height (triangulation). Repeat until the estimate changes by less than 0.05 mm (3 photos max)
  4. the app's plan (rcm_strokes_plan) with the hole at the estimate: insert, the circle around the point below the
     hole, pull out, tracked with joint torques by draw.py's controller and its monitors (stand contacts, clearance)

The report compares every estimate with the sim's true hole, which the robot never reads.
"""
import argparse
import dataclasses
import time

import cv2
import mujoco
import numpy as np

import config as C
import draw as D
import vision as V
from board import Board
from hole import Hole, rot_min
from photo_circle import OUT, circle_strokes
from sim_model import build_model, camera_intrinsics, hole_geoms, ik
from rcmdraw.board import BoardGeometry                                       # noqa: E402
from rcmdraw.config import limits, load_setup                                 # noqa: E402
from rcmdraw.layout import circle_centre_mm, plan_drawing                     # noqa: E402
from rcmdraw.robot.rcm import Hole as AppHole, RcmGeometry                     # noqa: E402
from rcmdraw.robot.rcm_plans import RcmSettings                               # noqa: E402

NAME = "vision_circle"
HOLD_S = 1.0                     # s still before each photo
MOVE_S = 3.0                     # s from the start to above the hole
FIX_S = 1.0                      # s for a correction move
ABOVE = 0.06                     # m: tip above c for the photos from above
CONVERGED = 5e-5                 # m: stop taking photos when the estimate moves less than this
MAX_PHOTOS = 3
OVERVIEW = dict(lookat=[0.36, -0.36, 0.26], distance=1.1, azimuth=150, elevation=-20)


def _exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Move:
    """Min-jerk move of the tip pose (p0, R0) -> (p1, R1) in T seconds, then `hold` seconds still (plan-like)."""

    def __init__(self, p0, R0, p1, R1, T, hold):
        self.p0, self.R0, self.p1, self.T = p0, R0, p1, T
        self.w = D._log(R1 @ R0.T)
        self.duration = T + hold

    def __call__(self, t):
        s = min(max(t / self.T, 0.0), 1.0) if self.T > 0 else 1.0
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        return self.p0 + s * (self.p1 - self.p0), _exp(s * self.w) @ self.R0, 0.0


class Session:
    def __init__(self, a):
        self.a = a
        self.board = Board.load(C.BOARD_YAML)
        self.true = Hole.load(C.HOLE_YAML)                                  # the sim's hole (truth)
        self.believed = Hole(self.true.centre + np.array(a.hole_error) / 1000, self.true.normal)
        self.m = build_model(self.board, self.true)
        self.m.vis.scale.contactwidth = 0.0
        self.d = mujoco.MjData(self.m)
        self.K = camera_intrinsics(self.m)
        self.R_up = self.board.pen_down_rotation()
        n = self.believed.normal
        self.rim_h = self.true.thickness + V.RIM_HEIGHT_OFFSET              # rim plane above c (plate CAD)
        self.r_rim = self.true.diameter / 2 + self.true.fillet + 0.001      # middle of the red ring

        # 1. start pose: tip at believed c + start, pen pointing at the believed c
        p0 = self.believed.centre + np.array(a.start)
        u = self.believed.centre - p0
        R0 = rot_min(self.R_up[:, 2], u / np.linalg.norm(u)) @ self.R_up
        self.d.qpos[:7] = C.Q_ABOVE_BOARD
        ik(self.m, self.d, p0, R0)
        lo, hi = self.m.jnt_range[:7].T
        if (np.linalg.norm(self.d.site_xpos[self.m.site("tcp").id] - p0) > 1e-4
                or not np.all((lo <= self.d.qpos[:7]) & (self.d.qpos[:7] <= hi))):
            raise SystemExit(f"The start pose {a.start} from the hole is out of reach.")
        print(f"start: tip {1000 * np.linalg.norm(a.start):.0f} mm from the hole, pen tilted "
              f"{np.degrees(np.arccos(-u @ n / np.linalg.norm(u))):.0f} deg, pointing at it", flush=True)
        self.run = D.Run(self.m, self.d, self.board, self.true, D.sample(Move(p0, R0, p0, R0, 0, HOLD_S)),
                         self.d.qpos[:7].copy())
        self.estimate = self.believed.centre.copy()                         # what the robot thinks
        self.views, self.photos, self.log = [], [], []
        self.stage = "hold, photo 1" if not a.no_vision else "hold"
        self.plan = self.summary = None
        self.plan_from = None                                              # sample index where the drawing plan starts
        self.pre_insert_axis = None
        self.finished = False
        self.cam_geoms = [self.m.geom(g).id for g in ("camera_body", "camera_lens")]
        self.stand_geoms = hole_geoms(self.m)
        self.cam_clear = 1.0

    @property
    def t(self):
        return self.run.ts[self.run.k]

    # ---- trajectory -------------------------------------------------------------------------------------------
    def append(self, plan):
        ts, *rest = D.sample(plan)
        r = self.run
        t0 = r.ts[-1]
        r.ts = np.concatenate([r.ts, ts[1:] + t0])
        for name, x in zip(("P", "R", "F", "V", "A", "W", "Wd"), rest):
            setattr(r, name, np.concatenate([getattr(r, name), x[1:]]))

    def pose_now(self):
        """The commanded pose at the end of what is planned so far."""
        return self.run.P[-1].copy(), self.run.R[-1].copy()

    def move_above(self, T):
        p, R = self.pose_now()
        self.append(Move(p, R, self.estimate + ABOVE * self.believed.normal, self.R_up, T, HOLD_S))

    # ---- vision -----------------------------------------------------------------------------------------------
    def camera_pose(self):
        sid = self.m.site("camera_optical").id
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.d.site_xmat[sid].reshape(3, 3), self.d.site_xpos[sid]
        return T

    def take_photo(self, renderer):
        renderer.update_scene(self.d, camera="flange_cam")
        img = renderer.render().copy()
        T = self.camera_pose()
        n = self.believed.normal
        plane = self.estimate + self.rim_h * n
        fit = V.locate_rim(img, self.K, T, plane, n, self.r_rim)
        i = len(self.photos) + 1
        true_rim = self.true.centre + self.rim_h * n
        if fit is None:
            line = f"photo {i} (t {self.t:.1f} s): no rim found"
            new = self.estimate
        else:
            self.views.append(V.View(fit.uv, self.K, T))
            new, dh, _ = V.estimate_centre(self.views, self.believed.centre, n, self.rim_h)
            dist = np.linalg.norm(T[:3, 3] - fit.centre)
            line = (f"photo {i} (t {self.t:.1f} s): camera {1000 * dist:.0f} mm from the rim, view "
                    f"{np.degrees(np.arccos(abs(T[:3, 2] @ n))):.0f} deg off vertical, {fit.pixels} rim pixels, "
                    f"r {1000 * fit.radius:.2f} mm (CAD {1000 * self.r_rim:.2f}), rms {1000 * fit.rms:.3f} mm"
                    f"\n    estimate {self._err(new)}"
                    + (f", plate height {1000 * dh:+.2f} mm vs calibration" if len(self.views) >= 2 else ""))
        ann = V.annotate(img, fit, self.K, T, n, self.believed.centre + self.rim_h * n, true_rim,
                         f"photo {i}: estimate {1000 * np.linalg.norm(new - self.true.centre):.3f} mm from true")
        cv2.imwrite(str(OUT / f"{NAME}_photo{i}.png"), ann)
        self.photos.append(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
        self.log.append(line)
        print(line, flush=True)
        change = np.linalg.norm(new - self.estimate)
        self.estimate = new
        return fit is not None, change

    def _err(self, c):
        e = 1000 * (c - self.true.centre)
        return f"({e[0]:+.3f}, {e[1]:+.3f}, {e[2]:+.3f}) mm from the true centre, {np.linalg.norm(e):.3f} mm"

    # ---- sequence ---------------------------------------------------------------------------------------------
    def next_segment(self, renderer):
        """Called when the planned trajectory runs out: photo / next move / the drawing / finished."""
        if self.plan is not None:
            self.finished = True
            return
        if self.a.no_vision:
            if len(self.views) == 0 and self.stage == "hold":
                self.stage = "move above (calibration)"
                self.views.append(None)
                self.move_above(MOVE_S)
                return
            return self.start_drawing()
        ok, change = self.take_photo(renderer)
        if not ok and len(self.photos) == 1:
            raise SystemExit("photo 1: the hole's rim is not in the image")
        if len(self.photos) == 1:
            self.stage = "move above the estimate, photo 2"
            self.move_above(MOVE_S)
        elif change > CONVERGED and len(self.photos) < MAX_PHOTOS:
            self.stage = f"correction {1000 * change:.2f} mm, photo {len(self.photos) + 1}"
            self.move_above(FIX_S)
        else:
            self.start_drawing()

    def start_drawing(self):
        r = self.run
        tcp = self.m.site("tcp").id
        p, z = self.d.site_xpos[tcp], self.d.site_xmat[tcp].reshape(3, 3)[:, 2]
        self.pre_insert_axis = self.true.axis_distance(p, z)
        self.pre_insert_axis_est = Hole(self.estimate, self.believed.normal).axis_distance(p, z)
        setup = load_setup()
        app_board = BoardGeometry.from_calibration(C.BOARD_YAML)
        app_hole = dataclasses.replace(AppHole.from_yaml(C.HOLE_YAML, setup), centre=self.estimate.copy(),
                                       normal=self.believed.normal.copy())
        geom = RcmGeometry.build(app_board.frame_for("pen"), app_hole)
        self.app_board = app_board
        self.centre_mm = circle_centre_mm(app_board, geom)
        self.strokes = circle_strokes(self.centre_mm, self.a.diameter)
        start_pos, R_start = self.pose_now()
        self.plan, self.summary, _ = plan_drawing(app_board, geom, limits(setup), self.strokes, RcmSettings(),
                                                  start_pos, R_start)
        if self.summary.problems:
            raise SystemExit("The app's check refuses this circle:\n  " + "\n  ".join(self.summary.problems))
        self.plan_from = len(r.ts) - 1
        print(f"t {self.t:.1f} s: hole at the {'estimate' if not self.a.no_vision else 'calibration'}, pen axis "
              f"{1000 * self.pre_insert_axis:.3f} mm from the true centre; sampling the app's plan "
              f"({self.plan.duration:.0f} s) ...", flush=True)
        self.append(self.plan)
        r.max_rcm = r.max_track = 0.0                     # from here on: the insertion and the drawing
        self.plan_t0 = r.ts[self.plan_from]
        self.stage = "insert + draw"

    def phase(self):
        if self.plan is None:
            return self.stage
        t = self.t - self.plan_t0
        if self.plan.stroke_at(t) >= 0:
            self.drew = True
            return "drawing the circle"
        return "pull out" if getattr(self, "drew", False) else "approach + insert"

    def step(self, renderer):
        if self.run.done:
            self.next_segment(renderer)
            if self.finished:
                return
        self.run.step()
        if self.run.k % 100 == 0:
            ft = np.zeros(6)
            self.cam_clear = min([self.cam_clear] + [mujoco.mj_geomDistance(self.m, self.d, c, g, 0.05, ft)
                                                     for c in self.cam_geoms for g in self.stand_geoms])

    # ---- results ----------------------------------------------------------------------------------------------
    def ink_circle(self):
        """Circle fitted to the ink (board mm) -> centre, diameter, and the true point below the hole (board mm)."""
        pts = [self.app_board.from_base(p)[:2] for s in self.run.ink for p in s]
        if len(pts) < 10:
            return None
        P = np.array(pts)
        A = np.c_[P, np.ones(len(P))]
        a, b, c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        centre = np.array([a / 2, b / 2])
        true_geom = RcmGeometry.build(self.app_board.frame_for("pen"), dataclasses.replace(
            AppHole.from_yaml(C.HOLE_YAML, load_setup()), centre=self.true.centre.copy()))
        return centre, 2 * np.sqrt(c + centre @ centre), np.array(circle_centre_mm(self.app_board, true_geom))

    def report(self):
        r = self.run
        lines = ["", f"=== {NAME} ({'NO vision: the calibration as it is' if self.a.no_vision else 'vision'}) ===",
                 f"calibration error put in: {self._err(self.believed.centre)}"]
        lines += self.log
        if self.pre_insert_axis is not None:
            lines.append(f"before inserting: pen axis {1000 * self.pre_insert_axis:.3f} mm from the true hole centre "
                         f"(the tube has {1000 * (self.true.diameter - C.TUBE_DIAMETER) / 2:.1f} mm per side)")
        if self.summary is not None:
            lines.append(r.report(self.summary))
        ic = self.ink_circle()
        if ic is not None:
            centre, dia, true_c = ic
            lines.append(f"ink circle: diameter {dia:.2f} mm (asked {self.a.diameter:g}), centre "
                         f"{np.linalg.norm(centre - true_c):.2f} mm from the point below the true hole")
        cam = "more than 50 mm" if self.cam_clear >= 0.05 else f"{1000 * self.cam_clear:.1f} mm"
        lines.append(f"camera to the stand: closest {cam}")
        return "\n".join(lines)


def headless(a):
    OUT.mkdir(exist_ok=True)
    s = Session(a)
    m, d, run = s.m, s.d, s.run
    big = mujoco.Renderer(m, 720, 1280)
    cam_r = mujoco.Renderer(m, C.CAMERA_RES[1], C.CAMERA_RES[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (OVERVIEW["lookat"], OVERVIEW["distance"],
                                                               OVERVIEW["azimuth"], OVERVIEW["elevation"])
    video = cv2.VideoWriter(str(OUT / f"{NAME}{'_novision' if a.no_vision else ''}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    frame_every = max(1, round(a.speed / 30 / C.DT))
    n_photos, flash, t_wall, k = 0, 0, time.monotonic(), 0
    while not s.finished:
        s.step(cam_r)
        if s.finished:
            break
        k += 1
        if len(s.photos) > n_photos:
            n_photos, flash = len(s.photos), 6
        if k % frame_every == 0:
            big.update_scene(d, cam)
            D.ink_geoms(big.scene, run.ink)
            img = cv2.cvtColor(big.render(), cv2.COLOR_RGB2BGR)
            if s.photos:                                   # the last photo with the vision result, top right
                ph = cv2.resize(cv2.cvtColor(s.photos[-1], cv2.COLOR_RGB2BGR), (448, 252))
                img[20:272, 1280 - 468:1280 - 20] = ph
                cv2.rectangle(img, (1280 - 469, 19), (1280 - 19, 273), (255, 255, 255), 2)
            if flash > 0:
                img = cv2.addWeighted(img, 0.4, np.full_like(img, 255), 0.6, 0)
                flash -= 1
            cv2.putText(img, f"t {s.t:5.1f} s  x{a.speed:g}   {s.phase()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"stand contacts: {len(run.stand_hits)}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2, cv2.LINE_AA)
            video.write(img)
        if k % 10000 == 0:
            print(f"  t {s.t:5.1f} s  ({s.phase()})", flush=True)
    video.release()
    print(f"simulated {s.t:.1f} s in {time.monotonic() - t_wall:.0f} s")
    big.update_scene(d, cam)
    D.ink_geoms(big.scene, run.ink)
    cv2.imwrite(str(OUT / f"{NAME}{'_novision' if a.no_vision else ''}_3d.png"),
                cv2.cvtColor(big.render(), cv2.COLOR_RGB2BGR))
    print(s.report())


def viewer(a):
    import mujoco.viewer
    OUT.mkdir(exist_ok=True)
    s = Session(a)
    m, d, run = s.m, s.d, s.run
    cam_r = mujoco.Renderer(m, C.CAMERA_RES[1], C.CAMERA_RES[0])   # photos only (see photo_circle.viewer)
    print("viewer: press ] to look through the flange camera, [ or Esc to go back", flush=True)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:], v.cam.distance = OVERVIEW["lookat"], OVERVIEW["distance"]
        v.cam.azimuth, v.cam.elevation = OVERVIEW["azimuth"], OVERVIEW["elevation"]
        t0 = last = time.monotonic()
        last_text, n_shown, shown = 0.0, 0, None
        while v.is_running() and not s.finished:
            now = time.monotonic()
            if a.quit_after and now - t0 > a.quit_after:
                break
            target, last = s.t + min(now - last, 0.1) * a.speed, now
            while s.t < target and not s.finished and time.monotonic() - now < 0.06:
                s.step(cam_r)
            with v.lock():
                v.user_scn.ngeom = 0
                D.ink_geoms(v.user_scn, run.ink)
            if len(s.photos) > n_shown:
                n_shown, shown = len(s.photos), cv2.resize(s.photos[-1], (448, 252))
            vp = v.viewport
            if shown is not None and vp is not None and vp.width > 470:
                v.set_images((mujoco.MjrRect(vp.width - 458, vp.height - 262, 448, 252), shown))
            if now - last_text > 0.25:
                last_text = now
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             "time\nphase\nstand contacts", f"{s.t:5.1f} s\n{s.phase()}\n{len(run.stand_hits)}"))
            v.sync()
            time.sleep(0.005)
        wall = time.monotonic() - t0
        print(f"viewer: {s.t:.1f} s simulated in {wall:.1f} s = x{s.t / wall:.2f}")
        print(s.report())
        while v.is_running() and not a.quit_after:
            v.sync()
            time.sleep(0.05)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hole-error", type=float, nargs=3, default=(1.5, -1.0, 1.0), metavar=("X", "Y", "Z"),
                   help="calibration error put in: believed - true hole centre (mm, base frame)")
    p.add_argument("--start", type=float, nargs=3, default=(0.0, 0.14, 0.14), metavar=("X", "Y", "Z"),
                   help="start: pen tip relative to the believed hole centre (m, base frame)")
    p.add_argument("--diameter", type=float, default=100.0, help="circle diameter (mm)")
    p.add_argument("--no-vision", action="store_true", help="no photos: use the calibration as it is")
    p.add_argument("--speed", type=float, default=None, help="times real time (default 1 viewer, 2 headless video)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--quit-after", type=float, default=0.0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.speed is None:
        a.speed = 2.0 if a.headless else 1.0
    headless(a) if a.headless else viewer(a)


if __name__ == "__main__":
    main()
