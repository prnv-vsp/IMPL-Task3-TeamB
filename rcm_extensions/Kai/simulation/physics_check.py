"""Run full maximum-circle MuJoCo dynamics checks at one or more speed scales."""
import argparse
import sys

import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole
from physics import TorqueFollower
from free_space import FreeSpaceCirclePlan, RcmCirclePlan
from sim_model import build_model, ik, rcmdraw_geometry

sys.path.insert(0, str(C.REPO / "rcmdraw"))
from rcmdraw.layout import maximum_safe_circle_stroke  # noqa: E402
from rcmdraw.robot.rcm import Limits  # noqa: E402
from rcmdraw.robot.rcm_plans import RcmSettings, rcm_strokes_plan  # noqa: E402

DEFAULT_SWEEP = [1.0, 1.5, 2.0, 3.0, 5.0]


def run_scale(model, data, board, hole, app_board, geometry, circle,
              scale, hole_scale, move_scale, draw_scale, contact, torque_rate_limit,
              free_space, rcm_only, circle_only):
    draw_speed = 0.030 * scale * draw_scale
    if free_space:
        settings = RcmSettings(hover=0.005)
        plan = FreeSpaceCirclePlan(board, app_board, circle, draw_speed, settings.hover)
        active_hole = None
    elif rcm_only or circle_only:
        settings = RcmSettings(hover=0.005)
        plan = RcmCirclePlan(geometry, app_board, circle, draw_speed, settings.hover)
        active_hole = hole
    else:
        settings = RcmSettings(
            speed=draw_speed,
            travel=0.060 * scale * move_scale,
            hole_speed=0.020 * scale * hole_scale,
            insert_speed=0.080 * scale * move_scale,
            vertical=0.015 * scale * move_scale,
            approach_speed=0.005 * scale * move_scale,
            hover=0.0 if contact else 0.005,
        )
        plan = rcm_strokes_plan(geometry, app_board, [circle], rs=settings)
        active_hole = hole
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = C.Q_ABOVE_BOARD
    initial_pos, initial_rotation, _ = plan(0.0)
    ik(model, data, initial_pos, initial_rotation)
    mujoco.mj_forward(model, data)
    drawing_lift = settings.hover if settings.hover > 0 else -settings.depth
    follower = TorqueFollower(
        model, data, plan, active_hole, board.normal, drawing_lift=drawing_lift,
        torque_rate_limit=torque_rate_limit,
        adaptive_speed=not (rcm_only or circle_only),
    )

    while not follower.done and np.all(np.isfinite(data.qpos)):
        follower.step()
    return plan, follower


def report(scale, plan, follower, diameter, finite, free_space, no_environment):
    metrics = follower.metrics
    diverged = (
        metrics.max_position_error > 0.1
        or metrics.max_rcm_error > 0.05
        or metrics.max_actual_tip_speed > 2.0
    )
    unsafe = not no_environment and has_safety_violation(metrics)
    saturated = metrics.first_torque_saturation_time is not None
    rcm_failed = not no_environment and metrics.max_rcm_error > C.MIN_CLEARANCE
    if no_environment:
        contact_summary = "board and hole plate not modeled"
    elif metrics.first_plate_contact_time is None:
        contact_summary = "none"
    else:
        contact_summary = (
            f"first {metrics.first_plate_contact_time:.2f}s ({metrics.first_plate_contact_phase}); "
            f"first pairs {metrics.first_plate_contact_pairs}; "
            f"{metrics.plate_contact_steps} contact steps, {len(metrics.plate_contacts)} unique pairs, "
            f"max penetration {1000 * metrics.max_plate_penetration:.3f} mm"
        )
    if metrics.first_torque_saturation_time is None:
        torque_summary = "no torque saturation"
    else:
        torque_summary = (
            f"first saturation {metrics.first_torque_saturation_time:.2f}s "
            f"({metrics.first_torque_saturation_phase}, joint {metrics.first_torque_saturation_joint}, "
            f"{metrics.first_torque_saturation_requested_fraction:.2f}x limit, "
            f"tip error {1000 * metrics.first_torque_saturation_position_error:.2f} mm, "
            f"RCM {1000 * metrics.first_torque_saturation_rcm_error:.2f} mm; "
            f"torque terms tracking/RCM/rotation/bias="
            f"{metrics.first_saturation_tracking_torque_nm:.1f}/"
            f"{metrics.first_saturation_rcm_torque_nm:.1f}/"
            f"{metrics.first_saturation_rotation_torque_nm:.1f}/"
            f"{metrics.first_saturation_bias_torque_nm:.1f} Nm)"
        )
    rate_summary = (
        "no rate limiting" if metrics.first_torque_rate_limit_time is None else
        f"first rate limit {metrics.first_torque_rate_limit_time:.2f}s "
        f"({metrics.first_torque_rate_limit_phase})"
    )
    clearance_summary = "n/a" if no_environment else f"{1000 * metrics.min_plate_clearance:7.2f} mm"
    rcm_summary = "n/a" if free_space else f"{1000 * metrics.max_rcm_error:6.2f} mm"
    print(
        f"{scale:>5.2f}x | {1000 * diameter:>6.1f} mm | {plan.duration:>6.1f} s | "
        f"{1000 * metrics.max_reference_stroke_speed:>7.1f} / "
        f"{1000 * metrics.max_actual_stroke_speed:>7.1f} mm/s | "
        f"{1000 * metrics.max_position_error:>7.2f} mm | "
        f"{rcm_summary:>9} | "
        f"{clearance_summary:>11} | "
        f"{100 * metrics.max_torque_fraction:>5.1f}% clipped / "
        f"{100 * metrics.max_requested_torque_fraction:>5.1f}% requested | "
        f"{torque_summary}; rate {rate_summary} | "
        f"trajectory slowdown {metrics.trajectory_slowdown_steps} steps, "
        f"min rate {100 * metrics.min_trajectory_rate:.1f}%"
        + (f" from {metrics.first_trajectory_slowdown_time:.2f}s"
           if metrics.first_trajectory_slowdown_time is not None else "")
        + " | "
        f"{contact_summary} | "
        f"{'DIVERGED' if diverged or not finite else 'SATURATED' if saturated else 'RCM FAIL' if rcm_failed else 'FREE SPACE' if free_space and follower.done else 'RCM ONLY' if no_environment and follower.done else 'UNSAFE' if unsafe else 'complete' if follower.done else 'stopped'}"
    )


def has_safety_violation(metrics):
    return bool(metrics.plate_contacts) or (
        np.isfinite(metrics.min_plate_clearance)
        and metrics.min_plate_clearance < C.MIN_CLEARANCE - 5e-5
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact", action="store_true", help="simulate contact with the board")
    parser.add_argument("--speed-scale", type=float, default=1.0,
                        help="scale all phase speeds (default: 1.0)")
    parser.add_argument("--hole-scale", type=float, default=1.0,
                        help="additional scale for motion through the hole")
    parser.add_argument("--move-scale", type=float, default=1.0,
                        help="additional scale for insertion, lifting and travel")
    parser.add_argument("--draw-scale", type=float, default=1.0,
                        help="additional scale for circle drawing")
    parser.add_argument("--no-torque-rate-limit", action="store_true",
                        help="disable the FR3 torque-rate limit for an A/B comparison")
    parser.add_argument("--free-space", action="store_true",
                        help="test a fixed-orientation planar circle without board, plate or RCM control")
    parser.add_argument("--rcm-only", action="store_true",
                        help="keep RCM pose planning/control but omit board and plate collision geometry")
    parser.add_argument("--circle-only", action="store_true",
                        help="test only the RCM circle with plate collisions enabled; skip approach and withdrawal")
    parser.add_argument("--sweep", nargs="*", type=float, metavar="SCALE",
                        help=f"run multiple speeds; default sweep: {DEFAULT_SWEEP}")
    args = parser.parse_args()
    if args.contact and (args.free_space or args.rcm_only or args.circle_only):
        parser.error("--contact cannot be used in the isolated circle modes")
    if sum((args.free_space, args.rcm_only, args.circle_only)) > 1:
        parser.error("--free-space, --rcm-only, and --circle-only are mutually exclusive")
    scales = DEFAULT_SWEEP if args.sweep is not None and not args.sweep else (
        args.sweep if args.sweep is not None else [args.speed_scale]
    )
    if args.circle_only:
        scales = sorted(scales)
    phase_scales = (args.speed_scale, args.hole_scale, args.move_scale, args.draw_scale)
    if any(not 0.05 <= scale <= 10.0 for scale in (*scales, *phase_scales)):
        parser.error("speed scales must be between 0.05 and 10.0")

    board, hole = Board.load(C.BOARD_YAML), Hole.load(C.HOLE_YAML)
    app_board, geometry = rcmdraw_geometry(board, hole)
    limits = Limits(circle_diameter=C.DRAW_CIRCLE_MAX, shaft_diameter=C.TUBE_DIAMETER,
                    min_clearance=C.MIN_CLEARANCE)
    circle, diameter = maximum_safe_circle_stroke(app_board, geometry, limits)
    no_environment = args.free_space or args.rcm_only
    model = build_model(board, hole, drawing_circle_diameter=diameter,
                        include_environment=not no_environment)
    data = mujoco.MjData(model)

    if args.free_space:
        print(f"Free-space planar circle {1000 * diameter:.1f} mm; fixed pen orientation, "
              f"board and hole plate omitted; drawing scale={args.speed_scale * args.draw_scale:.2f}x.")
    elif args.rcm_only:
        print(f"RCM-only maximum circle {1000 * diameter:.1f} mm; board and hole plate collision geometry omitted; "
              f"drawing scale={args.speed_scale * args.draw_scale:.2f}x.")
    elif args.circle_only:
        print(f"Maximum RCM circle with plate collisions enabled: {1000 * diameter:.1f} mm; "
              f"drawing scale={args.speed_scale * args.draw_scale:.2f}x; approach/withdrawal omitted.")
    else:
        mode = "board contact" if args.contact else "5 mm dry-run hover"
        print(f"Maximum-safe circle {1000 * diameter:.1f} mm; {mode}; "
              f"scales hole/move/draw={args.speed_scale * args.hole_scale:.2f}/"
              f"{args.speed_scale * args.move_scale:.2f}/{args.speed_scale * args.draw_scale:.2f}x. "
              "Contacts are recorded, not used to stop the run.")
    print("scale | diameter | duration | reference / actual stroke speed | max tip error | "
          "max RCM error | min estimated clearance | max torque | contacts | state")
    results = []
    for scale in scales:
        print(f"Running {scale:.2f}x...", flush=True)
        plan, follower = run_scale(model, data, board, hole, app_board, geometry,
                                   circle, scale, args.hole_scale, args.move_scale,
                                   args.draw_scale, args.contact, not args.no_torque_rate_limit,
                                   args.free_space, args.rcm_only, args.circle_only)
        finite = bool(np.all(np.isfinite(data.qpos)))
        report(scale, plan, follower, diameter, finite, args.free_space, no_environment)
        diverged = (
            follower.metrics.max_position_error > 0.1
            or follower.metrics.max_rcm_error > 0.05
            or follower.metrics.max_actual_tip_speed > 2.0
        )
        unsafe = not no_environment and has_safety_violation(follower.metrics)
        saturated = follower.metrics.first_torque_saturation_time is not None
        rcm_failed = args.circle_only and (
            follower.metrics.max_rcm_error > C.MIN_CLEARANCE
        )
        failed = unsafe or (args.circle_only and rcm_failed) or (not args.rcm_only and saturated)
        results.append((plan, follower, finite, diverged, failed))
        if args.circle_only and (
            not finite or not follower.done or diverged or unsafe or rcm_failed or saturated
        ):
            print("Stopping the isolated-circle speed search at the first failed speed.")
            break

    if not all(finite and follower.done for _, follower, finite, _, _ in results):
        print("At least one dynamics run diverged before trajectory completion.")
        return 1
    if any(diverged for _, _, _, diverged, _ in results):
        print("At least one run completed numerically but clearly lost tracking; classify it as diverged.")
        return 1
    if any(unsafe for _, _, _, _, unsafe in results):
        if args.circle_only:
            print("At least one run contacted the plate or fell below the configured minimum clearance.")
        elif args.rcm_only:
            print("At least one RCM-only run numerically diverged before finishing.")
        else:
            print("At least one run contacted the plate or fell below the configured minimum clearance.")
        if args.circle_only:
            passed = [item for item in results if item[2] and item[1].done and not item[3] and not item[4]]
            if passed:
                fastest = passed[-1][1]
                print(
                    f"Fastest tested passing circle: {1000 * fastest.metrics.max_actual_stroke_speed:.1f} mm/s "
                    f"peak actual, {fastest.plan.duration:.2f} s planned circle time."
                )
            else:
                print("No tested circle speed passed the selected clearance/RCM/torque criteria.")
        return 1
    print("Sweep completed. This reports simulated behavior only; it does not certify real-robot speed or safety.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
