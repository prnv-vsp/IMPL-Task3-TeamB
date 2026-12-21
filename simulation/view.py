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
from free_space import RcmCirclePlan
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
    p.add_argument("--free-space", action="store_true",
                   help="test a fixed-orientation planar circle without board, hole plate or RCM control")
    p.add_argument("--rcm-only", action="store_true",
                   help="keep RCM trajectory/control but hide and remove board and hole plate")
    p.add_argument("--circle-only", action="store_true",
                   help="run only the RCM circle with board and hole plate collision geometry enabled")
    p.add_argument("--physics", action="store_true",
                   help="track the maximum-circle plan using MuJoCo dynamics and joint torque control")
    p.add_argument("--speed-scale", type=float, default=1.0,
                   help="scale all phase speeds in physics mode (0.05 to 10.0, default: 1.0)")
    p.add_argument("--hole-scale", type=float, default=1.0,
                   help="additional scale for motion through the hole")
    p.add_argument("--move-scale", type=float, default=1.0,
                   help="additional scale for insertion, lifting and travel to/from the circle")
    p.add_argument("--draw-scale", type=float, default=1.0,
                   help="additional scale for drawing around the circle")
    p.add_argument("--pause-at", type=float,
                   help="in physics mode, pause at this plan time in seconds without changing the target pose")
    p.add_argument("--contact", action="store_true",
                   help="in physics mode, command the pen onto the board (default: 5 mm dry-run hover)")
    a = p.parse_args()
    board = Board.load(a.calib)
    hole = None if a.no_hole else Hole.load(a.hole)
    if a.max_circle and hole is None:
        p.error("--max-circle requires the hole plate; omit --no-hole")
    if a.physics and not a.max_circle:
        p.error("--physics requires --max-circle")
    if a.circle_only and not a.physics:
        p.error("--circle-only requires --physics")
    if a.contact and not a.physics:
        p.error("--contact requires --physics")
    if a.contact and (a.free_space or a.rcm_only or a.circle_only):
        p.error("--contact cannot be used with isolated circle modes")
    if a.pause_at is not None and (
        not a.physics or not a.max_circle or a.pause_at < 0
    ):
        p.error("--pause-at requires --max-circle --physics and a non-negative time")
    if sum((a.free_space, a.rcm_only, a.circle_only)) > 1:
        p.error("--free-space, --rcm-only, and --circle-only are mutually exclusive")
    if (a.free_space or a.rcm_only or a.circle_only) and not a.max_circle:
        p.error("--free-space, --rcm-only, and --circle-only require --max-circle")
    if any(not 0.05 <= scale <= 10.0 for scale in
           (a.speed_scale, a.hole_scale, a.move_scale, a.draw_scale)):
        p.error("speed scales must be between 0.05 and 10.0")
    circle_diameter = C.DRAW_CIRCLE_DEFAULT
    if a.max_circle:
        app_board, geom = rcmdraw_geometry(board, hole)
        from rcmdraw.layout import maximum_safe_circle_stroke
        from rcmdraw.robot.rcm import Limits
        from rcmdraw.robot.rcm_plans import RcmSettings, rcm_strokes_plan

        limits = Limits(circle_diameter=C.DRAW_CIRCLE_MAX, shaft_diameter=C.TUBE_DIAMETER,
                        min_clearance=C.MIN_CLEARANCE)
        circle_stroke, circle_diameter = maximum_safe_circle_stroke(app_board, geom, limits)
    m = build_model(board, hole, a.tip_from_flange, circle_diameter,
                    include_environment=not (a.free_space or a.rcm_only))
    d = mujoco.MjData(m)
    d.qpos[:7] = C.Q_ABOVE_BOARD
    tcp = m.site("tcp").id

    if hole is None:
        points, lift = [board.centre()], 0.06
    elif a.free_space:
        points = [board.to_base(*app_board.to_drawing(*point), 0.0)
                  for point in circle_stroke.points]
        lift = C.LIFT
    else:
        u, v = board.to_board(hole.centre - board.height(hole.centre) * board.normal)[:2]
        r = circle_diameter / 2
        points = [board.to_base(u, v)] + [board.to_base(u + r * np.cos(t), v + r * np.sin(t))
                                          for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        lift = C.LIFT
        if a.max_circle:
            print(f"maximum circle: {1000 * circle_diameter:.1f} mm diameter "
                  f"(planned for the configured hole); "
                  f"{'free space: board and hole plate hidden' if a.free_space else 'press SPACE to run it'}",
                  flush=True)
    st = {"i": 0, "up": True, "playing": False, "play_started": None, "play_elapsed": 0.0}
    follower = None

    def pose():
        q = points[st["i"]]
        if hole is None:
            ik(m, d, q + lift * st["up"] * board.normal, board.pen_down_rotation())
        elif a.free_space:
            u, v = board.to_board(q)[:2]
            ik(m, d, board.to_base(u, v, C.LIFT), board.pen_down_rotation())
        else:
            ik(m, d, *rcm_pose(hole, q, lift * st["up"], board.pen_down_rotation()))
        lo, hi = m.jnt_range[:7].T
        bad = [i + 1 for i in range(7) if not lo[i] <= d.qpos[i] <= hi[i]]
        z = d.site_xmat[tcp].reshape(3, 3)[:, 2]
        msg = (f"point {st['i']}: pen tip {1000 * board.height(d.site_xpos[tcp]):5.1f} mm above the board, "
               f"tilt {np.degrees(np.arccos(-z @ board.normal)):4.1f} deg")
        if hole is not None:
            msg += f", axis {1000 * hole.axis_distance(d.site_xpos[tcp], z):.2f} mm from c"
            if not a.free_space:
                cl, who = hole_clearance(m, d)
                msg += f", clearance to plate {1000 * cl:.2f} mm ({who})"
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
                if a.physics and follower.done:
                    print("maximum-circle physics run is complete; restart the viewer to run it again", flush=True)
                    return
                if st["playing"]:
                    if not a.physics:
                        st["play_elapsed"] += time.monotonic() - st["play_started"]
                    else:
                        follower.pause()
                    st["playing"] = False
                    st["play_started"] = None
                else:
                    if not a.physics and st["play_elapsed"] >= circle_plan.duration:
                        st["play_elapsed"] = 0.0
                    st["playing"] = True
                    st["play_started"] = time.monotonic()
                mode = "physics torque-control run" if a.physics else "maximum-circle plan"
                print(f"{mode} {'started' if st['playing'] else 'paused'}", flush=True)
                return
            st["i"] = (st["i"] + 1) % len(points)
        else:
            return
        pose()

    def update_tracking_markers(viewer):
        if follower is None:
            return

        scene = viewer.user_scn
        scene.ngeom = 0
        target = follower.hold_pose[0]
        mujoco.mj_forward(m, d)
        actual = d.site_xpos[tcp].copy()
        rotation = d.site_xmat[tcp].reshape(3, 3)

        def sphere(position, radius, rgba):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([radius, 0.0, 0.0]), position, np.eye(3).ravel(),
                np.asarray(rgba, dtype=np.float32),
            )
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1

        def line(start, end, width, rgba):
            geom = scene.geoms[scene.ngeom]
            color = np.asarray(rgba, dtype=np.float32)
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_LINE,
                np.zeros(3), start, np.eye(3).ravel(), color,
            )
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end,
            )
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1

        sphere(target, 0.006, [0.0, 0.8, 1.0, 1.0])
        sphere(actual, 0.006, [1.0, 0.85, 0.0, 1.0])
        line(actual, target, 3.0, [0.75, 0.75, 0.75, 1.0])

        tip_error = float(np.linalg.norm(target - actual))
        rcm_error = 0.0
        plate_contacts = []
        plate_geom_ids = set(follower.plate_geom_ids)
        for contact in d.contact[:d.ncon]:
            if contact.geom1 in plate_geom_ids or contact.geom2 in plate_geom_ids:
                pair = (m.geom(contact.geom1).name, m.geom(contact.geom2).name)
                plate_contacts.append(pair)
                normal = contact.frame[:3]
                sphere(contact.pos, 0.008, [1.0, 0.0, 0.0, 1.0])
                line(contact.pos - 0.015 * normal, contact.pos + 0.015 * normal,
                     8.0, [1.0, 0.0, 0.0, 1.0])

        if follower.hole is not None:
            axis = rotation[:, 2]
            to_hole = follower.hole.centre - actual
            axis_foot = actual + float(to_hole @ axis) * axis
            rcm_error = float(np.linalg.norm(follower.hole.centre - axis_foot))
            sphere(follower.hole.centre, 0.007, [0.1, 1.0, 0.2, 1.0])
            sphere(axis_foot, 0.005, [1.0, 0.45, 0.0, 1.0])
            line(actual, axis_foot, 2.0, [0.2, 0.65, 1.0, 1.0])
            line(axis_foot, follower.hole.centre, 4.0, [1.0, 0.0, 0.8, 1.0])

        rcm_text = f"{1000 * rcm_error:.3f} mm (max {1000 * follower.metrics.max_rcm_error:.3f} mm)"
        contact_text = (
            "Hole-plate contact: " + ", ".join(f"{a}-{b}" for a, b in sorted(set(plate_contacts)))
            if plate_contacts else "Hole-plate contact: none"
        )
        viewer.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
             "COLLISION WARNING" if plate_contacts else "Live tracking errors",
             f"Tip target error: {1000 * tip_error:.2f} mm "
             f"(max {1000 * follower.metrics.max_position_error:.2f} mm)\n"
             f"RCM axis miss: {rcm_text}\n"
             f"Plan time: {follower.time:.3f} s\n"
             f"{contact_text}"),
        ])

    if not a.physics:
        pose()
    if a.max_circle:
        mujoco.mj_forward(m, d)
        start_pos = d.site_xpos[tcp].copy()
        start_rotation = d.site_xmat[tcp].reshape(3, 3).copy()
        if a.physics:
            from physics import TorqueFollower

            scale = a.speed_scale
            settings = RcmSettings(
                speed=0.030 * scale * a.draw_scale,
                travel=0.060 * scale * a.move_scale,
                hole_speed=0.020 * scale * a.hole_scale,
                insert_speed=0.080 * scale * a.move_scale,
                vertical=0.015 * scale * a.move_scale,
                approach_speed=0.005 * scale * a.move_scale,
                hover=0.0 if a.contact else 0.005,
            )
            if a.free_space:
                from free_space import FreeSpaceCirclePlan

                circle_plan = FreeSpaceCirclePlan(
                    board, app_board, circle_stroke,
                    speed=settings.speed, height=settings.hover,
                )
                active_hole = None
            elif a.rcm_only or a.circle_only:
                circle_plan = RcmCirclePlan(
                    geom, app_board, circle_stroke,
                    speed=settings.speed, lift=settings.hover,
                )
                active_hole = hole
            else:
                circle_plan = rcm_strokes_plan(geom, app_board, [circle_stroke], rs=settings)
                active_hole = hole
            mujoco.mj_resetData(m, d)
            d.qpos[:7] = C.Q_ABOVE_BOARD
            p_start, R_start, _ = circle_plan(0.0)
            ik(m, d, p_start, R_start)
            mujoco.mj_forward(m, d)
            print("Preparing MuJoCo Cartesian-impedance torque simulation; "
                  "this is not the FR3's libfranka controller.", flush=True)
            drawing_lift = settings.hover if settings.hover > 0 else -settings.depth
            follower = TorqueFollower(m, d, circle_plan, active_hole, board.normal,
                                      drawing_lift=drawing_lift,
                                      adaptive_speed=not (a.rcm_only or a.circle_only))
            if a.pause_at is not None and a.pause_at > circle_plan.duration:
                p.error(f"--pause-at must not exceed plan duration ({circle_plan.duration:.3f} s)")
            mode = "board contact" if a.contact else "5 mm dry-run hover"
            print(f"Controller ready: {circle_plan.duration:.1f} s plan ({mode}; "
                  f"hole {scale * a.hole_scale:.2f}x, moves {scale * a.move_scale:.2f}x, "
                  f"drawing {scale * a.draw_scale:.2f}x); "
                  f"press SPACE to start.", flush=True)
        else:
            circle_plan = rcm_strokes_plan(geom, app_board, [circle_stroke], start_pos, start_rotation,
                                           RcmSettings())
    last_wall, accumulator = time.monotonic(), 0.0
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.lookat[:] = hole.centre - [0, 0, 0.05] if hole is not None else d.site_xpos[tcp]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.0, 135, -20
        while v.is_running():
            now = time.monotonic()
            if a.physics:
                if st["playing"]:
                    accumulator += now - last_wall
                    steps = 0
                    while accumulator >= m.opt.timestep and steps < 100:
                        follower.step()
                        accumulator -= m.opt.timestep
                        steps += 1
                        if a.pause_at is not None and follower.time >= a.pause_at:
                            st["playing"] = False
                            accumulator = 0.0
                            mujoco.mj_forward(m, d)
                            print(
                                f"Paused at plan time {follower.time:.3f} s; "
                                f"current tip error {1000 * np.linalg.norm(d.site_xpos[tcp] - follower.hold_pose[0]):.2f} mm.",
                                flush=True,
                            )
                            break
                else:
                    accumulator = 0.0
                update_tracking_markers(v)
                if follower.done and st["playing"]:
                    st["playing"] = False
                    rcm_error = ("n/a" if a.free_space
                                 else f"{1000 * follower.metrics.max_rcm_error:.2f} mm")
                    plate_clearance = ("n/a" if a.free_space
                                       else f"{1000 * follower.metrics.min_plate_clearance:.2f} mm")
                    print(
                        f"physics run finished: max tip error {1000 * follower.metrics.max_position_error:.2f} mm, "
                        f"max RCM-axis error {rcm_error}, "
                        f"min plate clearance {plate_clearance}, "
                        f"max tip speed {1000 * follower.metrics.max_actual_tip_speed:.1f} mm/s "
                        f"(reference {1000 * follower.metrics.max_reference_tip_speed:.1f} mm/s), "
                        f"max drawing speed {1000 * follower.metrics.max_actual_stroke_speed:.1f} mm/s "
                        f"(reference {1000 * follower.metrics.max_reference_stroke_speed:.1f} mm/s), "
                        f"max torque use {100 * follower.metrics.max_torque_fraction:.1f}%, "
                        f"plate contact steps {follower.metrics.plate_contact_steps}, "
                        f"unique pairs {len(follower.metrics.plate_contacts)}, "
                        f"max penetration {1000 * follower.metrics.max_plate_penetration:.3f} mm",
                        flush=True,
                    )
            elif st["playing"]:
                elapsed = st["play_elapsed"] + time.monotonic() - st["play_started"]
                p_tip, rotation, _ = circle_plan(min(elapsed, circle_plan.duration))
                ik(m, d, p_tip, rotation)
                if elapsed >= circle_plan.duration:
                    st["playing"] = False
                    st["play_started"] = None
                    st["play_elapsed"] = circle_plan.duration
                    print("maximum-circle plan finished", flush=True)
            v.sync()
            last_wall = now
            time.sleep(0.002 if a.physics else 0.02)


if __name__ == "__main__":
    main()
