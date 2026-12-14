"""Draw an SVG through the hole from the command line, without the UI: the same plan and the same robot job as the
Drawing page's Draw button (it runs in the same real-time robot process, rcmdraw.robot.process).

    .venv/bin/python -m rcmdraw.robot.draw_cli 172.16.0.2 --svg svg/circle-100mm.svg --diameter 50 --dry-run 20
    .venv/bin/python -m rcmdraw.robot.draw_cli 172.16.0.2 --svg svg/circle-100mm.svg --diameter 50
    .venv/bin/python -m rcmdraw.robot.draw_cli sim --diameter 80          # MuJoCo sim (its own board and hole)

Board, hole and pen come from this PC's calibration files, as in the UI (config/board_calibration.local.yaml,
config/hole_calibration.local.yaml, config/rcm_setup.local.yaml); --board / --hole use other files. The drawing is
scaled so its bounding box just fits a circle of --diameter mm around the point below the hole (--dx/--dy shift it).
It plans first and stops if the plan breaks a limit (circle, hole, flange height); --plan-only stops there.
Ctrl-C stops the motion smoothly (as the UI's Stop). Close the UI's robot connection first: one FCI client at a time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .. import config
from ..board import BoardGeometry
from ..drawing import Stroke, load_svg, svg_to_strokes
from ..layout import circle_centre_mm, fit_in_circle, plan_drawing
from .jobs import draw_job
from .process import ProcessRunner
from .rcm import Hole
from .rcm_plans import RcmSettings

ROOT = Path(__file__).resolve().parents[2]          # rcmdraw/ (svg/, config/)


def load_inputs(args, setup):
    """Board, hole, pen length, pen tip xy: as the UI (the sim's own on "sim")."""
    if config.is_sim(args.robot_ip):
        board, hole = config.sim_board(), config.sim_hole(setup)
    else:
        bpath = Path(args.board) if args.board else config.board_file()
        if bpath is None:
            sys.exit("No board calibration (config/board_calibration.local.yaml): calibrate the board first.")
        board = BoardGeometry.from_calibration(bpath)
        hpath = Path(args.hole) if args.hole else config.hole_file()
        if hpath is None or not hpath.exists():
            sys.exit("No hole calibration (config/hole_calibration.local.yaml).")
        hole = Hole.from_yaml(hpath, setup, board)
    L = args.pen_length / 1000 if args.pen_length and not config.is_sim(args.robot_ip) \
        else config.pen_length(setup, args.robot_ip)
    if not L:
        sys.exit("No pen length (TCP calibration, config/rcm_setup.local.yaml pen.length_mm).")
    return board, hole, L, config.pen_tip_xy(setup, args.robot_ip)


def describe(board, hole, L, pen_xy):
    T = np.asarray(board.T_base_drawing, float)
    n = T[:3, 2]
    x, y, h = board.from_base(hole.centre)
    print(f"board: {board.source}")
    print(f"  {board.width_mm:.0f} x {board.height_mm:.0f} mm, {np.degrees(np.arccos(np.clip(n[2], -1, 1))):.2f} deg "
          f"from horizontal, marker 0 at z {T[2, 3] * 1e3:+.1f} mm")
    print(f"hole:  {hole.source}")
    print(f"  centre {np.round(hole.centre, 4).tolist()} m, {h * 1e3:.1f} mm above the board at ({x:.1f}, {y:.1f}) mm,"
          f" diameter {hole.diameter * 1e3:.1f} mm, plate {hole.thickness * 1e3:.1f} mm, fillet {hole.fillet * 1e3:.1f} mm")
    print(f"pen:   {L * 1e3:.1f} mm flange -> tip, tip offset ({pen_xy[0] * 1e3:.2f}, {pen_xy[1] * 1e3:.2f}) mm")


def plot_plan(plan, board, hole, L, path, title):
    """The planned trajectory (no robot): pen tip, flange, the pen every 0.5 s, hole, board; speeds over time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dt = 0.01
    ts = np.arange(0.0, plan.duration + dt / 2, dt)
    tip, fl, k, tilt = [], [], [], []
    T = np.asarray(board.T_base_drawing, float)
    n, o = T[:3, 2], T[:3, 3] * 1e3
    for t in ts:
        p, R, _ = plan(t)
        z = np.asarray(R)[:, 2]
        tip.append(p), fl.append(p - L * z), tilt.append(np.degrees(np.arccos(np.clip(-(z @ n), -1, 1))))
        k.append(plan.stroke_at(t) if t >= plan.approach_s else -2)
    tip, fl, k = np.array(tip) * 1e3, np.array(fl) * 1e3, np.array(k)
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for m, col, lab in ((k == -2, "tab:blue", "tip: free move from the start pose"),
                        (k == -1, "tab:purple", "tip: through the hole / below the plate"),
                        (k >= 0, "tab:green", "tip: strokes")):
        if m.any():
            ax.plot(*tip[m].T, ".", ms=1.5, color=col, label=lab)
    c = np.asarray(hole.centre) * 1e3
    for i in range(0, len(ts), int(round(0.5 / dt))):          # the pen, from the tip to 60 mm past the pivot
        z = (fl[i] - tip[i]) / np.linalg.norm(fl[i] - tip[i])
        ax.plot(*np.c_[tip[i], c + z * 60.0 + (tip[i] + z * ((c - tip[i]) @ z) - c)], color="0.6", lw=0.5)
    ax.scatter(*c, color="k", marker="x", s=60, label=f"hole centre ({(c - o) @ n:.0f} mm above the board)")
    q = c - ((c - o) @ n) * n
    u = np.cross(n, [1.0, 0.0, 0.0]); u /= np.linalg.norm(u); v = np.cross(n, u)
    g = np.linspace(-100, 100, 2)
    U, V = np.meshgrid(g, g)
    P = q[:, None, None] + u[:, None, None] * U + v[:, None, None] * V
    ax.plot_surface(P[0], P[1], P[2], color="tan", alpha=0.25)
    pts = np.vstack([tip[k != -2], c[None]])                   # scale: from the hole down (not the flange)
    mid, half = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2 + 5
    ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=9)
    vt = np.r_[0, np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt]
    vf = np.r_[0, np.linalg.norm(np.diff(fl, axis=0), axis=1) / dt]
    a1 = fig.add_subplot(3, 2, 2)
    a1.plot(ts, vt, label="tip"), a1.plot(ts, vf, label="flange")
    a1.set_ylabel("speed (mm/s)"), a1.legend(fontsize=8), a1.grid(alpha=0.3)
    a2 = fig.add_subplot(3, 2, 4, sharex=a1)
    a2.plot(ts, (tip - o) @ n, color="tab:green", label="tip")
    a2.axhline((c - o) @ n, color="k", lw=0.8, ls="--", label="hole centre")
    a2.set_ylabel("above the board (mm)"), a2.legend(fontsize=8), a2.grid(alpha=0.3)
    a3 = fig.add_subplot(3, 2, 6, sharex=a1)
    a3.plot(ts, tilt, color="tab:red"), a3.set_ylabel("pen tilt (deg)"), a3.set_xlabel("plan time (s)")
    a3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"plot:  {path}")


def follow(runner: ProcessRunner, every_s: float = 0.5) -> str:
    """Print the job's log and progress until it ends; Ctrl-C = Stop. Returns the final state."""
    seen, last, stopping = 0, 0.0, False
    while True:
        try:
            s = runner.status()
            for text in s.log[seen:]:
                print(f"  | {text}")
            seen = len(s.log)
            if not s.running:
                print(f"{s.state}: {s.message}")
                return s.state
            now = time.monotonic()
            if now - last >= every_s:
                last = now
                parts = [f"{s.progress * 100:5.1f} %", s.message]
                if s.force_n is not None:
                    parts.append(f"axial {s.force_n:4.1f} N")
                if s.lateral_force_n is not None:
                    parts.append(f"lateral {s.lateral_force_n:4.1f} N")
                if s.rcm_error_mm is not None:
                    parts.append(f"RCM {s.rcm_error_mm:5.2f} mm")
                print("  " + " | ".join(parts), flush=True)
            time.sleep(0.05)
        except KeyboardInterrupt:
            if stopping:
                print("\nstill stopping (the process ends by itself within 5 s)")
            else:
                print("\nCtrl-C: stopping smoothly ...")
                runner.stop()
                stopping = True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot_ip", nargs="?", default="172.16.0.2", help='robot IP, or "sim" for the MuJoCo sim')
    ap.add_argument("--svg", default=str(ROOT / "svg" / "circle-100mm.svg"))
    ap.add_argument("--line", type=float, metavar="MM",
                    help="instead of an SVG: one straight line this long, from the point below the hole outwards "
                         "(insert straight down, then a smooth minimum-jerk move)")
    ap.add_argument("--circle", type=float, metavar="RADIUS_MM",
                    help="instead of an SVG: a circle of this radius around the point below the hole, drawn as one "
                         "smooth minimum-jerk move (constant pen tilt)")
    ap.add_argument("--angle", type=float, default=0.0, metavar="DEG",
                    help="--line direction / --circle start on the board: 0 = along the board x (marker 0 -> 1), 90 = along y")
    ap.add_argument("--diameter", type=float, default=None,
                    help="circle around the point below the hole the drawing is scaled into (mm); default: the "
                         "setup's draw_circle.default_mm (100 mm), like the UI")
    ap.add_argument("--dx", type=float, default=0.0, help="shift on the board (mm)")
    ap.add_argument("--dy", type=float, default=0.0, help="shift on the board (mm)")
    ap.add_argument("--force", type=float, default=1.0, help="force along the pen while drawing (N)")
    ap.add_argument("--speed", type=float, default=30.0, help="drawing speed (mm/s)")
    ap.add_argument("--lift", type=float, default=10.0, help="pen lift between strokes (mm)")
    ap.add_argument("--dry-run", type=float, metavar="GAP_MM", default=None,
                    help="dry run: everything GAP_MM further back along the pen, no contact (e.g. 20)")
    ap.add_argument("--control", choices=("impedance", "position"), default="impedance",
                    help="impedance (as the UI): Cartesian impedance + force control along the pen; position: the "
                         "robot's stiff joint impedance controller follows the same poses, no force control")
    ap.add_argument("--depth", type=float, metavar="MM", default=None,
                    help="pen target this far into the board while drawing (default: 0.3 impedance, 0.0 position)")
    ap.add_argument("--depth-right", type=float, default=0.0, metavar="MM_PER_10MM",
                    help="extra depth per 10 mm to the right of the point below the hole (e.g. 0.1); negative: less")
    ap.add_argument("--depth-up", type=float, default=0.0, metavar="MM_PER_10MM",
                    help="extra depth per 10 mm upwards on the board (UI frame: towards the top)")
    ap.add_argument("--home", action="store_true", help="go to the home pose first")
    ap.add_argument("--board", help="board calibration file (default: as the UI)")
    ap.add_argument("--hole", help="hole calibration file (default: as the UI)")
    ap.add_argument("--pen-length", type=float, metavar="MM",
                    help="flange -> pen tip (mm) instead of the TCP calibration's (not on the sim)")
    ap.add_argument("--plot", metavar="PNG", help="save a plot of the planned trajectory (tip, flange, pen)")
    ap.add_argument("--start", metavar="X,Y,Z", help="start tip position for the plan / plot (m, base frame); "
                    "default: upright above the hole")
    ap.add_argument("--plan-only", action="store_true", help="plan and check, do not move")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    args = ap.parse_args(argv)
    if args.dry_run is not None and args.dry_run <= 0:
        sys.exit("--dry-run needs a gap > 0 mm")

    setup = config.load_setup()
    if args.diameter is None:
        args.diameter = float(setup["draw_circle"]["default_mm"])
    board, hole, L, pen_xy = load_inputs(args, setup)
    describe(board, hole, L, pen_xy)

    geom = config.geometry(board, hole)
    rs = RcmSettings(push_n=args.force, speed=args.speed / 1000, lift=args.lift / 1000,
                     depth_right=args.depth_right / 10, depth_up=args.depth_up / 10)
    if args.line and args.circle:
        sys.exit("--line or --circle, not both")
    if args.circle:
        x0, y0 = circle_centre_mm(board, geom)
        x0, y0 = x0 + args.dx, y0 + args.dy
        N = max(361, int(np.ceil(2 * np.pi * args.circle / 0.01)) + 1)       # a point every 0.01 mm
        th = np.radians(args.angle) + np.linspace(0.0, 2 * np.pi, N)
        strokes = [Stroke(points=[(x0 + args.circle * np.cos(a), y0 + args.circle * np.sin(a)) for a in th])]
        rs.min_jerk_strokes = True
        name = f"circle-r{args.circle:g}mm"
        what_drawn = f"a circle of radius {args.circle:g} mm around the point below the hole"
    elif args.line:
        x0, y0 = circle_centre_mm(board, geom)
        x0, y0 = x0 + args.dx, y0 + args.dy
        a = np.radians(args.angle)
        strokes = [Stroke(points=[(x0, y0), (x0 + args.line * np.cos(a), y0 + args.line * np.sin(a))])]
        rs.min_jerk_strokes = True
        name = f"line-{args.line:g}mm"
        what_drawn = f"a {args.line:g} mm line at {args.angle:g} deg from below the hole"
    else:
        drawing = load_svg(Path(args.svg).read_bytes())
        placement = fit_in_circle(drawing, circle_centre_mm(board, geom), args.diameter, args.dx, args.dy)
        strokes = svg_to_strokes(drawing, placement)
        if not strokes:
            sys.exit(f"{args.svg}: no strokes to draw")
        for w in drawing.warnings:
            print(f"svg: {w}")
        name = Path(args.svg).stem
        what_drawn = f"{Path(args.svg).name} in a {args.diameter:g} mm circle"
    if args.depth is not None:
        rs.depth = args.depth / 1000
    elif args.control == "position":
        rs.depth = 0.0                                  # stiff: no planned push into the board
    start = np.array([float(v) for v in args.start.split(",")]) if args.start else None
    plan, summary, _ = plan_drawing(board, geom, config.limits(setup), strokes, rs, start_pos=start)
    print(f"plan:  {what_drawn}: {summary.strokes} strokes, "
          f"{summary.length_mm:.0f} mm pen down, {summary.duration_s:.1f} s, max tilt {summary.max_tilt_deg:.1f} deg, "
          f"reaches a {summary.max_circle_mm:.0f} mm circle around the hole")
    if not summary.ok:
        print("plan breaks the limits:\n  " + "\n  ".join(summary.problems))
        sys.exit("not drawing: make --diameter smaller (or check the hole height / diameter)")
    print("plan OK (circle, hole, flange height)")
    if args.plot:
        plot_plan(plan, board, hole, L, args.plot, f"plan: {what_drawn}, pen {L * 1e3:.1f} mm, {args.control} "
                  f"control" + (f", dry run {args.dry_run:g} mm" if args.dry_run else ""))
    if args.plan_only:
        return 0

    if args.dry_run is not None:
        rs.hover = args.dry_run / 1000
        what = f"DRY RUN {args.dry_run:g} mm above the board"
    elif args.control == "position":
        what = f"DRAW, position control, pen {rs.depth * 1000:.2f} mm into the board (no force control)"
    else:
        what = f"DRAW with {args.force:g} N along the pen"
    if not args.yes:
        print(f"\n{what} on {args.robot_ip}. Keep a hand on the stop; Ctrl-C stops smoothly.")
        if input("Start? The arm will move. [y/N] ").strip().lower() != "y":
            print("not started")
            return 1

    runner = ProcessRunner()
    if args.home:
        print("going to the home pose")
        runner.start({"kind": "home", "robot_ip": args.robot_ip}, name="Go to home")
        if follow(runner) != "done":
            sys.exit("not at the home pose: not drawing")
    job = draw_job(board, hole, strokes, rs, L, name=name, pen_xy=pen_xy, control=args.control)
    job["robot_ip"], job["sim_reset"] = args.robot_ip, config.is_sim(args.robot_ip) and not args.home
    print(f"{what} [{args.control} control]: {name}")
    runner.start(job, name=f"Draw {name}")
    state = follow(runner)
    return 0 if state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
