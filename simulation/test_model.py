"""Headless check of the model (no window): python test_model.py  -> ALL PASSED"""
import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole, rcm_pose
from sim_model import build_model, hole_clearance, hole_contacts, ik

board = Board.load(C.BOARD_YAML)
hole = Hole.load(C.HOLE_YAML)
R_down = board.pen_down_rotation()

# --- Without the plate: tool length, reach straight down
m = build_model(board)
d = mujoco.MjData(m)
d.qpos[:7] = C.Q_ABOVE_BOARD
tcp = m.site("tcp").id
lo, hi = m.jnt_range[:7].T

mujoco.mj_forward(m, d)
assert abs(np.linalg.norm(d.site_xpos[tcp] - d.xpos[m.body("rod").id]) - C.TIP_FROM_FLANGE) < 1e-9, "tip distance"
for h in (0.06, 0.0):
    ik(m, d, board.centre() + h * board.normal, R_down)
    assert abs(board.height(d.site_xpos[tcp]) - h) < 1e-4, f"IK did not reach {h} m above the board"
    assert np.all((lo <= d.qpos[:7]) & (d.qpos[:7] <= hi)), f"joint limit at {h} m: {d.qpos[:7]}"
for _ in range(100):                                      # zero torque for 0.1 s does not blow up
    mujoco.mj_step(m, d)
assert np.all(np.isfinite(d.qpos)), "simulation diverged"

# --- With the plate
assert abs(board.height(hole.centre) - C.HOLE_HEIGHT) < 1e-9, "hole centre height"
m = build_model(board, hole)
d = mujoco.MjData(m)
tcp = m.site("tcp").id                                    # ids differ from the model without the plate
d.qpos[:7] = C.Q_ABOVE_BOARD
mujoco.mj_forward(m, d)
assert np.allclose(d.site_xpos[m.site("hole").id], hole.centre), "hole site"
u, v = board.to_board(hole.centre)[:2]
below = board.to_base(u, v)
r = C.DRAW_CIRCLE_MAX / 2
points = [below] + [board.to_base(u + r * np.cos(t), v + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
worst = 1.0
for q in points:                                          # below the hole, then the edge of the max circle
    for lift in (0.0, C.LIFT):
        p, R = rcm_pose(hole, q, lift, R_down)
        ik(m, d, p, R)
        z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
        tilt = np.arccos(-z @ board.normal)
        where = f"tip {np.round(board.to_board(q)[:2] - [u, v], 3)} lift {lift}"
        assert np.linalg.norm(d.site_xpos[tcp] - p) < 1e-4, f"IK did not reach {where}"
        assert np.all((lo <= d.qpos[:7]) & (d.qpos[:7] <= hi)), f"joint limit at {where}: {d.qpos[:7]}"
        assert hole.axis_distance(d.site_xpos[tcp], z) < 1e-4, f"pen axis misses the hole centre at {where}"
        assert hole.room(tilt, C.ROD_DIAMETER) > 0, f"rod jams in the hole at {where}"
        assert not hole_contacts(m, d), f"touches the plate at {where}: {hole_contacts(m, d)}"
        cl, who = hole_clearance(m, d)
        assert cl > 0.001, f"{who} only {1000 * cl:.1f} mm from the plate at {where}"
        worst = min(worst, cl)

# The hole is a real hole: pen vertical but 6 mm off the centre -> the rod hits the hole edge
ik(m, d, below + 0.006 * board.R[:, 0], R_down)
assert any("rod" in pair and any(g.startswith("plate") for g in pair) for pair in hole_contacts(m, d)), \
    f"no rod-plate contact with the pen off-centre: {hole_contacts(m, d)}"

# Physics: hold the lifted pose below the hole (gravity compensation + joint PD) for 0.5 s
ik(m, d, *rcm_pose(hole, below, C.LIFT, R_down))
q0 = d.qpos[:7].copy()
d.qvel[:] = 0
for _ in range(500):
    d.ctrl[:7] = np.clip(d.qfrc_bias[:7] + 400 * (q0 - d.qpos[:7]) - 20 * d.qvel[:7], -C.TAU_MAX, C.TAU_MAX)
    mujoco.mj_step(m, d)
z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
assert np.all(np.isfinite(d.qpos)), "simulation diverged"
assert hole.axis_distance(d.site_xpos[tcp], z) < 1e-3, "pen drifted off the hole centre while holding"

print(f"model: {m.nbody} bodies, {m.nq} joints, {m.nu} torque motors, flange->tip {1000 * C.TIP_FROM_FLANGE:.0f} mm")
print(f"hole: centre {1000 * C.HOLE_HEIGHT:.0f} mm above the board, {1000 * hole.diameter:.0f} mm, "
      f"rod {1000 * C.ROD_DIAMETER:.0f} mm: room in the hole at the max tilt "
      f"{1000 * hole.room(np.arctan(r / C.HOLE_HEIGHT), C.ROD_DIAMETER):.1f} mm, "
      f"closest robot/tool part to the plate {1000 * worst:.1f} mm")
print("ALL PASSED")
