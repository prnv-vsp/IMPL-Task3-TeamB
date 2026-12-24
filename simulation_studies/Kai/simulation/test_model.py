"""Headless check of the model (no window): python test_model.py  -> ALL PASSED"""
import sys

import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole, rcm_pose
from sim_model import build_model, hole_clearance, hole_contacts, hole_geoms, ik, max_circle_diameter, rcmdraw_geometry
from physics import PhysicsMetrics, TorqueFollower
from physics_check import has_safety_violation
from free_space import FreeSpaceCirclePlan, RcmCirclePlan

sys.path.insert(0, str(C.REPO / "rcmdraw"))
from rcmdraw.robot.rcm import hole_clearance as planned_clearance  # noqa: E402  the app's funnel formula

board = Board.load(C.BOARD_YAML)
hole = Hole.load(C.HOLE_YAML)
R_down = board.pen_down_rotation()

# A completed dynamics run is still unsafe if it contacts the plate or misses the planned clearance.
assert not has_safety_violation(
    PhysicsMetrics(plate_contacts=set(), min_plate_clearance=C.MIN_CLEARANCE)
), "safe clearance was classified as a violation"
assert has_safety_violation(
    PhysicsMetrics(plate_contacts={("tube", "plate0")}, min_plate_clearance=C.MIN_CLEARANCE)
), "plate contact was not classified as a violation"
assert has_safety_violation(
    PhysicsMetrics(plate_contacts=set(), min_plate_clearance=C.MIN_CLEARANCE - 1e-4)
), "below-minimum clearance was not classified as a violation"

# --- Without the plate: tool length, reach straight down
m = build_model(board)
d = mujoco.MjData(m)
d.qpos[:7] = C.Q_ABOVE_BOARD
tcp = m.site("tcp").id
lo, hi = m.jnt_range[:7].T

mujoco.mj_forward(m, d)
assert abs(np.linalg.norm(d.site_xpos[tcp] - d.xpos[m.body("tool").id]) - C.TIP_FROM_FLANGE) < 1e-9, "tip distance"
for h in (0.06, 0.0):
    ik(m, d, board.centre() + h * board.normal, R_down)
    assert abs(board.height(d.site_xpos[tcp]) - h) < 1e-4, f"IK did not reach {h} m above the board"
    assert np.all((lo <= d.qpos[:7]) & (d.qpos[:7] <= hi)), f"joint limit at {h} m: {d.qpos[:7]}"
for _ in range(100):                                      # zero torque for 0.1 s does not blow up
    mujoco.mj_step(m, d)
assert np.all(np.isfinite(d.qpos)), "simulation diverged"

# --- With the plate
assert abs(board.height(hole.centre) - C.HOLE_HEIGHT) < 1e-9, "hole centre height"
free_space_model = build_model(board, hole, include_environment=False)
free_space_geom_names = {free_space_model.geom(i).name for i in range(free_space_model.ngeom)}
assert not ({"board", "board_surface", "table", "stand_mesh", "rim", "hole"} & free_space_geom_names), \
    f"free-space model still contains environment visuals: {free_space_geom_names}"
assert not any(name and name.startswith(("plate", "stand")) for name in free_space_geom_names), \
    "free-space model still contains hole plate collision geometry"
m = build_model(board, hole)
d = mujoco.MjData(m)
tcp = m.site("tcp").id                                    # ids differ from the model without the plate
disc, plate = m.geom("tool_disc").id, hole_geoms(m)
d.qpos[:7] = C.Q_ABOVE_BOARD
mujoco.mj_forward(m, d)
assert np.allclose(d.site_xpos[m.site("hole").id], hole.centre), "hole site"
u, v = board.to_board(hole.centre)[:2]
below = board.to_base(u, v)
r = C.DRAW_CIRCLE_DEFAULT / 2
points = [below] + [board.to_base(u + r * np.cos(t), v + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
ft, worst, disc_min = np.zeros(6), 1.0, 1.0
for q in points:                                          # below the hole, then the default drawing circle
    for lift in (0.0, C.LIFT):
        p, R = rcm_pose(hole, q, lift, R_down)
        ik(m, d, p, R)
        z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
        tilt = np.arccos(-z @ board.normal)
        where = f"tip {np.round(board.to_board(q)[:2] - [u, v], 3)} lift {lift}"
        assert np.linalg.norm(d.site_xpos[tcp] - p) < 1e-5, f"IK did not reach {where}"
        assert np.all((lo <= d.qpos[:7]) & (d.qpos[:7] <= hi)), f"joint limit at {where}: {d.qpos[:7]}"
        assert hole.axis_distance(d.site_xpos[tcp], z) < 1e-5, f"pen axis misses the hole centre at {where}"
        assert not hole_contacts(m, d), f"touches the plate at {where}: {hole_contacts(m, d)}"
        cl, who = hole_clearance(m, d)
        plan = planned_clearance(tilt, hole.diameter, hole.thickness, C.TUBE_DIAMETER, hole.fillet)
        assert who == "tube" and cl > C.MIN_CLEARANCE, f"{who} only {1000 * cl:.2f} mm from the plate at {where}"
        assert abs(cl - plan) < 3e-5, f"tube clearance {1000 * cl:.3f} mm, the app plans {1000 * plan:.3f} mm"
        dd = min(mujoco.mj_geomDistance(m, d, disc, g, 0.2, ft) for g in plate)
        assert dd > C.FLANGE_ABOVE_PLATE, f"flange disc only {1000 * dd:.0f} mm from the plate at {where}"
        worst, disc_min = min(worst, cl), min(disc_min, dd)

# The viewer's maximum-circle option must stay within the configured tube clearance around its perimeter.
max_diameter = max_circle_diameter(board, hole)
assert C.DRAW_CIRCLE_DEFAULT < max_diameter <= C.DRAW_CIRCLE_MAX, \
    f"unexpected maximum safe circle diameter: {1000 * max_diameter:.1f} mm"
for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
    q = board.to_base(u + max_diameter / 2 * np.cos(t), v + max_diameter / 2 * np.sin(t))
    ik(m, d, *rcm_pose(hole, q, 0.0, R_down))
    cl, who = hole_clearance(m, d)
    assert who == "tube" and cl >= C.MIN_CLEARANCE - 1e-5, \
        f"maximum circle clearance is only {1000 * cl:.2f} mm at {np.degrees(t):.0f} deg"
    assert not hole_contacts(m, d), f"maximum circle touches the plate at {np.degrees(t):.0f} deg"

# The hole is a real hole: pen upright but 1.5 mm off the centre -> the tube hits the hole edge (1 mm per side)
ik(m, d, below + 0.0015 * board.R[:, 0], R_down)
assert any("tube" in pair and any(g.startswith("plate") for g in pair) for pair in hole_contacts(m, d)), \
    f"no tube-plate contact with the pen off-centre: {hole_contacts(m, d)}"

# Physics: hold the lifted pose below the hole (gravity compensation + joint PD) for 0.5 s
ik(m, d, *rcm_pose(hole, below, C.LIFT, R_down))
q0 = d.qpos[:7].copy()
d.qvel[:] = 0
for _ in range(500):
    d.ctrl[:7] = np.clip(d.qfrc_bias[:7] + 400 * (q0 - d.qpos[:7]) - 20 * d.qvel[:7], -C.TAU_MAX, C.TAU_MAX)
    mujoco.mj_step(m, d)
z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
assert np.all(np.isfinite(d.qpos)), "simulation diverged"
assert hole.axis_distance(d.site_xpos[tcp], z) < 5e-4, "pen drifted off the hole centre while holding"
assert not hole_contacts(m, d), f"touches the plate while holding: {hole_contacts(m, d)}"

# Follow a short, retracted circle through the hole with MuJoCo dynamics and torque control.
app_board, geom = rcmdraw_geometry(board, hole)
from rcmdraw.drawing.strokes import Stroke  # noqa: E402

cx, cy = app_board.from_drawing(*geom.centre_uv)
angles = np.linspace(0.0, 2 * np.pi, 17)
short_circle = Stroke([(cx + 5.0 * np.cos(t), cy - 5.0 * np.sin(t)) for t in angles],
                      source="physics-test-circle")
free_space_plan = FreeSpaceCirclePlan(board, app_board, short_circle, speed=0.01, height=C.LIFT)
free_start, free_start_rotation, _ = free_space_plan(0.0)
free_midpoint, free_midpoint_rotation, _ = free_space_plan(free_space_plan.duration / 2)
assert abs(board.height(free_start) - C.LIFT) < 1e-9, "free-space circle is not at its fixed height"
assert np.allclose(free_start_rotation, free_midpoint_rotation), "free-space circle changes tool orientation"
assert np.linalg.norm(board.to_board(free_start)[:2] - board.to_board(free_midpoint)[:2]) > 0.009, \
    "free-space plan does not traverse its circle"
assert free_space_plan.stroke_at(0.0) == 0, "free-space circle is not marked as a drawing stroke"
rcm_circle_plan = RcmCirclePlan(geom, app_board, short_circle, speed=0.01, lift=C.LIFT)
rcm_start, rcm_start_rotation, _ = rcm_circle_plan(0.0)
assert abs(hole.axis_distance(rcm_start, rcm_start_rotation[:, 2])) < 1e-9, \
    "RCM circle plan does not pass through the calibrated hole centre"
rcm_midpoint, rcm_midpoint_rotation, _ = rcm_circle_plan(rcm_circle_plan.duration / 2)
assert abs(hole.axis_distance(rcm_midpoint, rcm_midpoint_rotation[:, 2])) < 1e-9, \
    "RCM circle plan does not preserve the calibrated RCM"
assert np.linalg.norm(rcm_start_rotation - rcm_midpoint_rotation) > 1e-3, \
    "RCM circle plan did not tilt the pen along the circle"
free_space_data = mujoco.MjData(free_space_model)
free_space_data.qpos[:7] = C.Q_ABOVE_BOARD
p_start, R_start, _ = free_space_plan(0.0)
ik(free_space_model, free_space_data, p_start, R_start)
follower = TorqueFollower(free_space_model, free_space_data, free_space_plan, None, board.normal,
                          drawing_lift=C.LIFT)
while not follower.done and np.all(np.isfinite(free_space_data.qpos)):
    follower.step()
print(f"free-space physics test: duration={free_space_plan.duration:.1f}s, "
      f"error={1000*follower.metrics.max_position_error:.1f}mm, "
      f"orientation={np.degrees(follower.metrics.max_orientation_error):.2f}deg, "
      f"trajectory slowdowns={follower.metrics.trajectory_slowdown_steps}, "
      f"minimum plan rate={100*follower.metrics.min_trajectory_rate:.1f}%, "
      f"torque={100*follower.metrics.max_torque_fraction:.1f}% clipped/"
      f"{100*follower.metrics.max_requested_torque_fraction:.1f}% requested, "
      f"rate limiting={100*follower.metrics.max_torque_rate_fraction:.1f}% of limit", flush=True)
assert np.all(np.isfinite(free_space_data.qpos)), "free-space torque-controlled trajectory diverged"
assert follower.metrics.max_torque_rate_fraction > 0, "torque-rate diagnostics were not updated"
assert follower.metrics.max_position_error < 0.01, \
    f"tip tracking error reached {1000 * follower.metrics.max_position_error:.1f} mm"
assert follower.metrics.max_rcm_error == 0.0, "free-space circle unexpectedly enabled RCM tracking"
assert not follower.metrics.plate_contacts, f"free-space model recorded contacts: {follower.metrics.plate_contacts}"

print(f"model: {m.nbody} bodies, {m.nq} joints, {m.nu} torque motors, flange->tip {1000 * C.TIP_FROM_FLANGE:.0f} mm, "
      f"tube Ø{1000 * C.TUBE_DIAMETER:.0f} to {1000 * C.TUBE_END:.1f} mm")
print(f"maximum safe drawing circle: {1000 * max_diameter:.1f} mm")
print(f"hole: Ø{1000 * hole.diameter:.0f} funnel (R{1000 * hole.fillet:.0f}, {1000 * hole.thickness:.0f} mm plate), "
      f"centre {1000 * C.HOLE_HEIGHT:.0f} mm above the board; {1000 * C.DRAW_CIRCLE_DEFAULT:.0f} mm circle: "
      f"tube clearance >= {1000 * worst:.2f} mm per side (as planned by the app), "
      f"flange disc >= {1000 * disc_min:.0f} mm from the plate")
print(f"Free-space Cartesian impedance tracking: {free_space_plan.duration:.1f} s, max tip error "
      f"{1000 * follower.metrics.max_position_error:.2f} mm, max orientation error "
      f"{np.degrees(follower.metrics.max_orientation_error):.2f} deg, max tip speed "
      f"{1000 * follower.metrics.max_actual_tip_speed:.1f} mm/s (reference "
      f"{1000 * follower.metrics.max_reference_tip_speed:.1f} mm/s), maximum torque use "
      f"{100 * follower.metrics.max_torque_fraction:.1f}%")
print("ALL PASSED")
