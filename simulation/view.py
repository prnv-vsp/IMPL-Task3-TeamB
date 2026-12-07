"""Look at the TASK3 model: FR3 + rod + pen through the hole plate, above the board (kinematic: posed by IK).

    python view.py [--calib calib/board.yaml] [--hole calib/hole.yaml] [--no-hole]
                   [--rod-length 0.191] [--rod-diameter 0.012]

    ENTER  pen tip on the board  <->  lifted 10 mm along the pen axis
    SPACE  next tip point: below the hole, then 8 points on the max drawing circle (200 mm)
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
from sim_model import build_model, hole_clearance, hole_contacts, ik


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default=str(C.BOARD_YAML))
    p.add_argument("--hole", default=str(C.HOLE_YAML))
    p.add_argument("--no-hole", action="store_true", help="without the plate: pen straight down, 6 cm lift")
    p.add_argument("--rod-length", type=float, default=C.ROD_LENGTH, help="m")
    p.add_argument("--rod-diameter", type=float, default=C.ROD_DIAMETER, help="m")
    a = p.parse_args()
    board = Board.load(a.calib)
    hole = None if a.no_hole else Hole.load(a.hole)
    m = build_model(board, hole, a.rod_length, a.rod_diameter)
    d = mujoco.MjData(m)
    d.qpos[:7] = C.Q_ABOVE_BOARD
    tcp = m.site("tcp").id

    if hole is None:
        points, lift = [board.centre()], 0.06
    else:
        u, v = board.to_board(hole.centre - board.height(hole.centre) * board.normal)[:2]
        r = C.DRAW_CIRCLE_MAX / 2
        points = [board.to_base(u, v)] + [board.to_base(u + r * np.cos(t), v + r * np.sin(t))
                                          for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        lift = C.LIFT
    st = {"i": 0, "up": True}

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
                    f"clearance to plate {1000 * cl:.1f} mm ({who})")
            if hole_contacts(m, d):
                msg += f"  CONTACT {hole_contacts(m, d)}"
        print(msg + (f"  (joint limit exceeded: q{bad})" if bad else ""), flush=True)

    def key(k):
        if k == 257:                                      # enter
            st["up"] = not st["up"]
        elif k == 32:                                     # space
            st["i"] = (st["i"] + 1) % len(points)
        else:
            return
        pose()

    pose()
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.lookat[:] = hole.centre - [0, 0, 0.05] if hole is not None else d.site_xpos[tcp]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.0, 135, -20
        while v.is_running():
            v.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
