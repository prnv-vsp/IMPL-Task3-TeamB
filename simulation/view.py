"""Look at the TASK3 model: FR3 + CAD tool + pen through the CAD hole plate, above the board (posed by IK).

    python view.py [--calib calib/board.yaml] [--hole calib/hole.yaml] [--no-hole] [--tip-from-flange 0.35]

    ENTER  pen tip on the board  <->  lifted 10 mm along the pen axis
    SPACE  start/stop the maximum-circle RCM plan (--max-circle), or next sampled tip point otherwise
    --max-circle uses the shared robot planner to generate the largest circle that preserves tube clearance
    Every pose keeps the pen axis through the hole centre. Close the window to quit.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import config as C
from board import Board
from hole import Hole, rcm_pose
from sim_model import build_model, hole_clearance, hole_contacts, ik, rcmdraw_geometry


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default=str(C.BOARD_YAML))
    p.add_argument("--hole", default=str(C.HOLE_YAML))
    p.add_argument("--no-hole", action="store_true", help="without the plate: pen straight down, 6 cm lift")
    p.add_argument("--tip-from-flange", type=float, default=C.TIP_FROM_FLANGE, help="flange face -> pen tip (m)")
    p.add_argument("--max-circle", action="store_true",
                   help="build and play the shared maximum-safe-circle robot plan")
    a = p.parse_args()
    board = Board.load(a.calib)
    hole = None if a.no_hole else Hole.load(a.hole)
    if a.max_circle and hole is None:
        p.error("--max-circle requires the hole plate; omit --no-hole")
    circle_diameter = C.DRAW_CIRCLE_DEFAULT
    if a.max_circle:
        app_board, geom = rcmdraw_geometry(board, hole)
        from rcmdraw.layout import maximum_safe_circle_stroke
        from rcmdraw.robot.rcm import Limits
        from rcmdraw.robot.rcm_plans import RcmSettings, rcm_strokes_plan

        limits = Limits(circle_diameter=C.DRAW_CIRCLE_MAX, shaft_diameter=C.TUBE_DIAMETER,
                        min_clearance=C.MIN_CLEARANCE)
        circle_stroke, circle_diameter = maximum_safe_circle_stroke(app_board, geom, limits)
    m = build_model(board, hole, a.tip_from_flange, circle_diameter)
    d = mujoco.MjData(m)
    d.qpos[:7] = C.Q_ABOVE_BOARD
    tcp = m.site("tcp").id

    if hole is None:
        points, lift = [board.centre()], 0.06
    else:
        u, v = board.to_board(hole.centre - board.height(hole.centre) * board.normal)[:2]
        r = circle_diameter / 2
        points = [board.to_base(u, v)] + [board.to_base(u + r * np.cos(t), v + r * np.sin(t))
                                          for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        lift = C.LIFT
        if a.max_circle:
            print(f"maximum safe circle: {1000 * circle_diameter:.1f} mm diameter "
                  f"(minimum tube clearance {1000 * C.MIN_CLEARANCE:.1f} mm); press SPACE to run it", flush=True)
    st = {"i": 0, "up": True, "playing": False, "play_started": None, "play_elapsed": 0.0}

    def pose():
        q = points[st["i"]]
        if hole is None:
            ik(m, d, q + lift * st["up"] * board.normal, board.pen_down_rotation())
        else:
            ik(m, d, *rcm_pose(hole, q, lift * st["up"], board.pen_down_rotation()))
        lo, hi = m.jnt_range[:7].T
        bad = [i + 1 for i in range(7) if not lo[i] <= d.qpos[i] <= hi[i]]
        z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
        msg = (f"point {st['i']}: pen tip {1000 * board.height(d.site_xpos[tcp]):5.1f} mm above the board, "
               f"tilt {np.degrees(np.arccos(-z @ board.normal)):4.1f} deg")
        if hole is not None:
            cl, who = hole_clearance(m, d)
            msg += (f", axis {1000 * hole.axis_distance(d.site_xpos[tcp], z):.2f} mm from c, "
                    f"clearance to plate {1000 * cl:.2f} mm ({who})")
            if hole_contacts(m, d):
                msg += f"  CONTACT {hole_contacts(m, d)}"
        print(msg + (f"  (joint limit exceeded: q{bad})" if bad else ""), flush=True)

    def key(k):
        if k == 257:                                      # enter
            if st["playing"]:
                return
            st["up"] = not st["up"]
        elif k == 32:                                     # space
            if a.max_circle:
                if st["playing"]:
                    st["play_elapsed"] += time.monotonic() - st["play_started"]
                    st["playing"] = False
                    st["play_started"] = None
                else:
                    if st["play_elapsed"] >= circle_plan.duration:
                        st["play_elapsed"] = 0.0
                    st["playing"] = True
                    st["play_started"] = time.monotonic()
                print("maximum-circle plan started" if st["playing"] else "maximum-circle plan paused",
                      flush=True)
                return
            st["i"] = (st["i"] + 1) % len(points)
        else:
            return
        pose()

    pose()
    if a.max_circle:
        mujoco.mj_forward(m, d)
        start_pos = d.site_xpos[tcp].copy()
        start_rotation = d.site_xmat[tcp].reshape(3, 3).copy()
        circle_plan = rcm_strokes_plan(geom, app_board, [circle_stroke], start_pos, start_rotation,
                                       RcmSettings())
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.lookat[:] = hole.centre - [0, 0, 0.05] if hole is not None else d.site_xpos[tcp]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.0, 135, -20
        while v.is_running():
            if st["playing"]:
                elapsed = st["play_elapsed"] + time.monotonic() - st["play_started"]
                p_tip, rotation, _ = circle_plan(min(elapsed, circle_plan.duration))
                ik(m, d, p_tip, rotation)
                if elapsed >= circle_plan.duration:
                    st["playing"] = False
                    st["play_started"] = None
                    st["play_elapsed"] = circle_plan.duration
                    print("maximum-circle plan finished", flush=True)
            v.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
