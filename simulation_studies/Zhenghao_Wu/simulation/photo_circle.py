"""Photo above the hole with the flange camera, then insert the pen and draw a circle (physics sim).

    python photo_circle.py                         # viewer (real time); the photo appears in the top-right corner,
                                                   # key ] looks through the flange camera live, [ or Esc back
    python photo_circle.py --headless              # no window: report, photo, result images and a video in out/
                                                   # (the video has the live flange-camera image top right)
    python photo_circle.py --diameter 100 --above 0.10 --speed 1.5

Sequence:
  1. start: pen upright, tip `--above` (default 10 cm) straight above the hole centre c
  2. hold still, then take a photo with the flange camera (D435 colour, 1280 x 720) -> out/photo_circle_photo.png;
     the board's ArUco markers are found in it and placed in the base frame with the camera pose, as the app's
     board calibration does (rcmdraw.calibration.marker_centres_camera), and compared with calib/board.yaml
  3. the app's plan from that pose (rcmdraw rcm_strokes_plan): down to the plate, insert through the hole, draw the
     circle around the point below the hole, pull out. Tracked with joint torques by draw.py's controller, with its
     monitors (contacts with the stand, tube clearance in the hole, ink).
"""
import argparse
import time

import cv2
import mujoco
import numpy as np

import config as C
import draw as D                                      # controller, plan sampling, ink (also puts rcmdraw on the path)
from board import Board
from hole import Hole
from sim_model import build_model, camera_intrinsics, hole_geoms, ik
from rcmdraw.board import BoardGeometry                                       # noqa: E402
from rcmdraw.calibration import marker_centres_camera                         # noqa: E402
from rcmdraw.config import limits, load_setup                                 # noqa: E402
from rcmdraw.drawing.strokes import Stroke                                    # noqa: E402
from rcmdraw.layout import circle_centre_mm, plan_drawing                     # noqa: E402
from rcmdraw.robot.rcm import Hole as AppHole, RcmGeometry                     # noqa: E402
from rcmdraw.robot.rcm_plans import RcmSettings                               # noqa: E402

HOLD_S = 1.5                     # s still at the start pose
PHOTO_AT = 1.0                   # s: the photo, once the arm has settled
OUT = C.HERE / "out"
NAME = "photo_circle"
OVERVIEW = dict(lookat=[0.35, -0.33, 0.28], distance=1.35, azimuth=150, elevation=-22)   # arm, camera and stand


def circle_strokes(centre_mm, diameter_mm, n=240):
    """One closed stroke: a circle in board mm (UI frame), starting on its +x side."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    r = diameter_mm / 2
    return [Stroke(points=[(centre_mm[0] + r * np.cos(a), centre_mm[1] + r * np.sin(a)) for a in t],
                   source="circle")]


def make_plan(diameter_mm, start_pos, R_start):
    setup = load_setup()
    app_board = BoardGeometry.from_calibration(C.BOARD_YAML)
    geom = RcmGeometry.build(app_board.frame_for("pen"), AppHole.from_yaml(C.HOLE_YAML, setup))
    centre = circle_centre_mm(app_board, geom)
    strokes = circle_strokes(centre, diameter_mm)
    plan, summary, _ = plan_drawing(app_board, geom, limits(setup), strokes, RcmSettings(), start_pos, R_start)
    if summary.problems:
        raise SystemExit("The app's check refuses this circle:\n  " + "\n  ".join(summary.problems))
    return plan, summary, strokes, app_board, centre


def with_hold(traj, hold_s):
    """Prepend hold_s seconds standing still at the plan's first pose."""
    ts, P, R, F, V, A, W, Wd = traj
    n = round(hold_s / C.DT)
    rep = lambda x: np.concatenate([np.repeat(x[:1], n, axis=0), x])
    zero = lambda x: np.concatenate([np.zeros((n,) + x.shape[1:]), x])
    return (np.concatenate([np.arange(n) * C.DT, ts + n * C.DT]), rep(P), rep(R), zero(F), zero(V), zero(A),
            zero(W), zero(Wd))


class Session:
    """Model, plan and controller for the whole sequence."""

    def __init__(self, diameter_mm, above):
        self.board, self.hole = Board.load(C.BOARD_YAML), Hole.load(C.HOLE_YAML)
        self.m = build_model(self.board, self.hole)
        self.m.vis.scale.contactwidth = 0.0
        self.d = mujoco.MjData(self.m)
        start = self.hole.centre + above * self.hole.normal            # tip straight above c
        R_up = self.board.pen_down_rotation()                          # pen upright, pointing into the board
        self.diameter_mm = diameter_mm
        self.plan, self.summary, self.strokes, self.app_board, self.centre_mm = make_plan(diameter_mm, start, R_up)
        print(f"sampling the plan ({self.plan.duration:.0f} s) ...", flush=True)
        traj = with_hold(D.sample(self.plan), HOLD_S)
        self.d.qpos[:7] = C.Q_ABOVE_BOARD
        ik(self.m, self.d, traj[1][0], traj[2][0])
        lo, hi = self.m.jnt_range[:7].T
        tcp = self.m.site("tcp").id
        if np.linalg.norm(self.d.site_xpos[tcp] - start) > 1e-4 or not np.all((lo <= self.d.qpos[:7]) & (self.d.qpos[:7] <= hi)):
            raise SystemExit(f"The start pose {above * 100:.0f} cm above the hole is out of reach.")
        self.run = D.Run(self.m, self.d, self.board, self.hole, traj, self.d.qpos[:7].copy())
        self.K = camera_intrinsics(self.m)
        self.photo, self.photo_report = None, ""
        self.seen_stroke = False
        # The camera is visual only (it does not collide), so watch its distance to the stand instead
        self.cam_geoms = [self.m.geom(g).id for g in ("camera_body", "camera_lens")]
        self.stand_geoms = hole_geoms(self.m)
        self.cam_clear = 1.0

    @property
    def t(self):
        return self.run.ts[self.run.k]

    def phase(self):
        t = self.t
        if t < PHOTO_AT:
            return "hold still"
        if t < HOLD_S:
            return "PHOTO"
        if self.plan.stroke_at(t - HOLD_S) >= 0:
            self.seen_stroke = True
            return "drawing the circle"
        return "pull out" if self.seen_stroke else "approach + insert"

    def take_photo(self, renderer):
        """Render the flange camera, find the board markers, compare them with the board calibration."""
        renderer.update_scene(self.d, camera="flange_cam")
        self.photo = renderer.render().copy()
        sid = self.m.site("camera_optical").id
        R, p = self.d.site_xmat[sid].reshape(3, 3), self.d.site_xpos[sid]
        found = marker_centres_camera(self.photo, self.K, None, C.ARUCO_SIZE)
        lines = [f"photo at t = {self.t:.2f} s: camera {1000 * (p[2] - self.hole.centre[2]):.0f} mm above the hole "
                 f"centre, {len(found)} of 4 markers found"]
        for i in sorted(found):
            err = np.linalg.norm(p + R @ found[i] - self.board.corners[i])
            lines.append(f"  marker {i}: {1000 * err:.2f} mm from calib/board.yaml")
        self.photo_report = "\n".join(lines)
        OUT.mkdir(exist_ok=True)
        cv2.imwrite(str(OUT / f"{NAME}_photo.png"), cv2.cvtColor(self.photo, cv2.COLOR_RGB2BGR))
        print(self.photo_report, flush=True)
        print(f"wrote {OUT / (NAME + '_photo.png')}", flush=True)

    def step(self, renderer):
        if self.photo is None and self.t >= PHOTO_AT:
            self.take_photo(renderer)
        self.run.step()
        if self.run.k % 100 == 0:                         # camera <-> stand, every 100 ms
            ft = np.zeros(6)
            self.cam_clear = min([self.cam_clear] + [mujoco.mj_geomDistance(self.m, self.d, c, g, 0.05, ft)
                                                     for c in self.cam_geoms for g in self.stand_geoms])

    def report(self):
        cam = ("more than 50 mm" if self.cam_clear >= 0.05 else f"{1000 * self.cam_clear:.1f} mm")
        return self.run.report(self.summary) + f"\ncamera to the stand: closest {cam}"


def headless(a):
    s = Session(a.diameter, a.above)
    m, d, run = s.m, s.d, s.run
    OUT.mkdir(exist_ok=True)
    big = mujoco.Renderer(m, 720, 1280)
    cam_r = mujoco.Renderer(m, C.CAMERA_RES[1], C.CAMERA_RES[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (OVERVIEW["lookat"], OVERVIEW["distance"],
                                                               OVERVIEW["azimuth"], OVERVIEW["elevation"])
    video = cv2.VideoWriter(str(OUT / f"{NAME}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    frame_every = max(1, round(a.speed / 30 / C.DT))
    flash = 0
    t_wall = time.monotonic()
    while not run.done:
        had_photo = s.photo is not None
        s.step(cam_r)
        if s.photo is not None and not had_photo:
            flash = 6                                     # frames of white flash
        if run.k % frame_every == 0:
            big.update_scene(d, cam)
            D.ink_geoms(big.scene, run.ink)
            img = cv2.cvtColor(big.render(), cv2.COLOR_RGB2BGR)
            cam_r.update_scene(d, camera="flange_cam")    # live flange camera, top right
            live = cv2.resize(cv2.cvtColor(cam_r.render(), cv2.COLOR_RGB2BGR), (384, 216))
            img[20:236, 1280 - 404:1280 - 20] = live
            cv2.rectangle(img, (1280 - 405, 19), (1280 - 19, 237), (255, 255, 255), 2)
            cv2.putText(img, "flange camera (live)", (1280 - 400, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if flash > 0:
                img = cv2.addWeighted(img, 0.4, np.full_like(img, 255), 0.6, 0)
                flash -= 1
            cv2.putText(img, f"t {s.t:5.1f} s  x{a.speed:g}   {s.phase()}   stand contacts: {len(run.stand_hits)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            video.write(img)
        if run.k % 10000 == 0:
            print(f"  t {s.t:5.1f} s of {run.ts[-1]:.1f} s  ({s.phase()})", flush=True)
    video.release()
    print(f"simulated {run.ts[-1]:.1f} s in {time.monotonic() - t_wall:.0f} s")

    big.update_scene(d, cam)
    D.ink_geoms(big.scene, run.ink)
    cv2.imwrite(str(OUT / f"{NAME}_3d.png"), cv2.cvtColor(big.render(), cv2.COLOR_RGB2BGR))
    top_view(s)
    print(s.report())
    print(s.photo_report)
    print(f"wrote {OUT / (NAME + '_photo.png')}, {NAME}_3d.png, {NAME}_top.png, {NAME}.mp4 in {OUT}")


def top_view(s):
    """Board seen from above: the planned circle (grey) and the ink (blue), with the deviation."""
    ppm, pad = 4, 20
    cx, cy = s.centre_mm
    half = s.diameter_mm / 2 + pad
    img = np.full((int(2 * half * ppm), int(2 * half * ppm), 3), 255, np.uint8)
    px = lambda x, y: (int((x - cx + half) * ppm), int((y - cy + half) * ppm))
    cv2.polylines(img, [np.array([px(*p) for p in s.strokes[0].points], np.int32)], False, (200, 200, 200), 9,
                  cv2.LINE_AA)
    cv2.drawMarker(img, px(cx, cy), (60, 60, 200), cv2.MARKER_CROSS, 30, 2)
    dense, dev = D._densify(s.strokes), []
    for stroke in s.run.ink:
        xy = np.array([s.app_board.from_base(p)[:2] for p in stroke])
        cv2.polylines(img, [np.array([px(*p) for p in xy], np.int32)], False, (120, 40, 10), 3, cv2.LINE_AA)
        dev += [np.min(np.linalg.norm(dense - q, axis=1)) for q in xy]
    cv2.imwrite(str(OUT / f"{NAME}_top.png"), img)
    if dev:
        print(f"ink vs planned circle: mean {np.mean(dev):.2f} mm, max {np.max(dev):.2f} mm")


def viewer(a):
    import mujoco.viewer
    s = Session(a.diameter, a.above)
    m, d, run = s.m, s.d, s.run
    # Only the photo is rendered off screen: next to the viewer's own window an offscreen render costs ~0.6 s
    # (two OpenGL contexts in two threads), so a live corner image would stall the sim. To look through the camera
    # live, switch the viewer's camera to flange_cam (key ], back with [ or Esc).
    cam_r = mujoco.Renderer(m, C.CAMERA_RES[1], C.CAMERA_RES[0])
    shown = None                                                         # photo in the corner, once taken
    print("viewer: press ] to look through the flange camera, [ or Esc to go back", flush=True)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:], v.cam.distance = OVERVIEW["lookat"], OVERVIEW["distance"]
        v.cam.azimuth, v.cam.elevation = OVERVIEW["azimuth"], OVERVIEW["elevation"]
        t0 = last = time.monotonic()
        flash_until, last_text = 0.0, 0.0
        while v.is_running() and not run.done:
            now = time.monotonic()
            if a.quit_after and now - t0 > a.quit_after:
                break
            # advance by the wall time since the last frame x speed, but stop after 60 ms of computing so the window
            # keeps refreshing: if the PC is too slow it runs in slow motion instead of freezing
            target, last = s.t + min(now - last, 0.1) * a.speed, now
            while s.t < target and not run.done and time.monotonic() - now < 0.06:
                had_photo = s.photo is not None
                s.step(cam_r)
                if s.photo is not None and not had_photo:
                    flash_until = time.monotonic() + 0.4
            with v.lock():
                v.user_scn.ngeom = 0
                D.ink_geoms(v.user_scn, run.ink)
            if s.photo is not None:                         # the photo top right, after a short white flash
                img = np.full((216, 384, 3), 255, np.uint8) if time.monotonic() < flash_until else None
                if img is None:
                    if shown is None:
                        shown = cv2.resize(s.photo, (384, 216))
                    img = shown
                vp = v.viewport
                if vp is not None and vp.width > 400:
                    v.set_images((mujoco.MjrRect(vp.width - 394, vp.height - 226, 384, 216), img))
            if now - last_text > 0.25:                      # set_texts waits for the viewer's lock: 4 Hz is enough
                last_text = now
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             "time\nphase\nstand contacts", f"{s.t:5.1f} s\n{s.phase()}\n{len(run.stand_hits)}"))
            v.sync()
            time.sleep(0.005)
        wall = time.monotonic() - t0
        print(f"viewer: {s.t:.1f} s simulated in {wall:.1f} s = x{s.t / wall:.2f} (asked x{a.speed:g})")
        print(s.report())
        while v.is_running() and not a.quit_after:          # keep the result on screen
            v.sync()
            time.sleep(0.05)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diameter", type=float, default=100.0, help="circle diameter (mm)")
    p.add_argument("--above", type=float, default=0.10, help="start: pen tip this far above the hole centre (m)")
    p.add_argument("--speed", type=float, default=None,
                   help="times real time (default: 1 in the viewer, which manages about 1.5 on a 4-core laptop; "
                        "2 for the --headless video)")
    p.add_argument("--headless", action="store_true", help="no window: report, photo, images and a video in out/")
    p.add_argument("--quit-after", type=float, default=0.0, help=argparse.SUPPRESS)   # viewer self-test
    a = p.parse_args()
    if a.speed is None:
        a.speed = 2.0 if a.headless else 1.0
    headless(a) if a.headless else viewer(a)


if __name__ == "__main__":
    main()
