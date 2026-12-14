"""Drawing mode: pick an SVG, place it in the drawing circle, motion settings, board preview, plan
check, simulate (the drawing job on the MuJoCo sim), draw on the robot, stop; the board view follows live.

All inputs live in st.session_state under widget keys, so ensure_plan() (called before the page) always plans
with the current values.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging

import numpy as np
import streamlit as st

from .. import config, preview
from ..drawing import SvgError, load_svg, svg_to_strokes
from ..layout import circle_centre_mm, fit_in_circle, plan_drawing
from ..robot.rcm_plans import RcmSettings
from . import force_plot, state

UPLOAD = "Upload …"
log = logging.getLogger("rcmdraw.drawing")
DEFAULT_FORCE_N = 1.0      # N along the pen: the pen is rigid in the tube, keep it low
DRY_HOVER = 0.020           # m: dry run default, everything this much more retracted along the pen (no contact)


def defaults() -> None:
    ss = st.session_state
    names = [f.name for f in config.svg_files()]
    default = next((n for n in ("circle-100mm.svg", "impl.svg") if n in names), names[0] if names else UPLOAD)
    ss.setdefault("svg_choice", default)             # the circle: the simplest test of the whole chain
    ss.setdefault("diameter_mm", float(ss.setup["draw_circle"]["default_mm"]))
    ss.setdefault("dx_mm", 0.0)
    ss.setdefault("dy_mm", 0.0)
    ss.setdefault("force_n", DEFAULT_FORCE_N)
    ss.setdefault("speed_mm_s", 30.0)
    ss.setdefault("lift_mm", 10.0)
    ss.setdefault("sim_speed", 5)
    ss.setdefault("dry_run", False)
    ss.setdefault("dry_gap_mm", DRY_HOVER * 1000)
    ss.setdefault("control", "position")      # stiff: follows the poses through the hole
    ss.setdefault("force_along", "pen")       # "Position + force while drawing": the force along the pen / board normal
    ss.setdefault("depth_mm", 0.0)
    ss.setdefault("depth_right", 0.0)
    ss.setdefault("depth_up", 0.0)


def settings() -> RcmSettings:
    ss = st.session_state
    rs = RcmSettings(push_n=float(ss.force_n), speed=ss.speed_mm_s / 1000, lift=ss.lift_mm / 1000)
    if ss.get("control") == "admittance":
        from ..robot.jobs import ADMITTANCE_DEPTH
        rs.depth = ADMITTANCE_DEPTH                       # stiff: the force control takes the pen deeper from there
    if ss.get("control") == "position":
        rs.depth = float(ss.depth_mm) / 1000              # stiff, no force control: the pen goes to this depth
        rs.depth_right = float(ss.depth_right) / 10       # mm per 10 mm -> m per m
        rs.depth_up = float(ss.depth_up) / 10
    return rs


def busy() -> bool:
    """A playback or a robot job is running."""
    return st.session_state.runner.status().running or state.ROBOT.status().running


def mujoco_available() -> bool:
    return importlib.util.find_spec("mujoco") is not None


def live_runner():
    """What the board view follows: the robot while a drawing job of this page runs, or after it as long as the
    drawing is still the one it drew (another drawing, size or shift: the new plan), else the playback."""
    ss = st.session_state
    if ss.get("robot_drawing") and state.ROBOT.status().state != "idle" and state.ROBOT.name.startswith("Draw"):
        if state.ROBOT.status().running or _still_the_drawn_one():
            return state.ROBOT
    return ss.runner


def _still_the_drawn_one() -> bool:
    ss = st.session_state
    planned, live = ss.get("planned"), ss.get("live_setup")
    return planned is not None and live is not None and planned[1] == live[2]


def _svg_bytes() -> tuple[str, bytes | None]:
    ss = st.session_state
    if ss.svg_choice == UPLOAD:
        up = ss.get("svg_upload")
        return (up.name, up.getvalue()) if up is not None else ("", None)
    path = config.SVG_DIR / ss.svg_choice
    return (ss.svg_choice, path.read_bytes()) if path.exists() else ("", None)


def ensure_plan() -> None:
    """(Re)load the SVG and (re)plan when an input changed. Result: ss.planned or ss.plan_error."""
    ss = st.session_state
    name, data = _svg_bytes()
    if data is None:
        ss.drawing, ss.planned, ss.plan_error = None, None, None
        return
    digest = hashlib.sha1(data).hexdigest()
    if ss.get("drawing_digest") != digest:
        try:
            ss.drawing, ss.drawing_name, ss.plan_error = load_svg(data), name, None
        except SvgError as exc:
            ss.drawing, ss.planned, ss.plan_error = None, None, f"Cannot use this SVG: {exc}"
            log.error("cannot use %s", name, exc_info=exc)
        ss.drawing_digest = digest
    if ss.drawing is None:
        return
    board, geom, demo = state.geometry()
    limits = config.limits(ss.setup)
    rs = settings()
    hole = state.active()[1]
    key = (digest, ss.diameter_mm, ss.dx_mm, ss.dy_mm, board.source, tuple(np.round(geom.c, 6)),
           hole.thickness, hole.fillet, repr(rs), repr(limits))
    if ss.planned is not None and ss.planned[0] == key:
        return
    try:
        placement = fit_in_circle(ss.drawing, circle_centre_mm(board, geom), ss.diameter_mm, ss.dx_mm, ss.dy_mm)
        strokes = svg_to_strokes(ss.drawing, placement)
        if not strokes:
            raise ValueError("The drawing has no strokes.")
        plan, summary, uvl = plan_drawing(board, geom, limits, strokes, rs)
        ss.planned, ss.plan_error = (key, strokes, plan, summary, uvl), None
        log.info("planned %s: %d strokes, %.0f mm pen down, %.1f s, max tilt %.1f°, circle %.0f mm%s",
                 ss.drawing_name, summary.strokes, summary.length_mm, summary.duration_s, summary.max_tilt_deg,
                 summary.max_circle_mm, "" if summary.ok else " | limits: " + "; ".join(summary.problems))
        for w in ss.drawing.warnings:
            log.warning("%s: %s", ss.drawing_name, w)
    except Exception as exc:
        ss.planned, ss.plan_error = None, f"Planning failed: {exc}"
        log.error("planning %s failed", name, exc_info=exc)


def page() -> None:
    ss = st.session_state
    board, geom, demo = state.geometry()
    max_mm = float(ss.setup["draw_circle"]["max_mm"])
    default_mm = float(ss.setup["draw_circle"]["default_mm"])
    if demo:
        st.info("Demo setup: board or hole not calibrated (Calibration). Placing and simulating works; the robot "
                "needs both calibrations.")
    left, right = st.columns([1, 2.2], gap="large")
    running = busy()
    with left:
        names = [f.name for f in config.svg_files()]
        st.selectbox("Drawing", names + [UPLOAD], key="svg_choice", disabled=running)
        if ss.svg_choice == UPLOAD:
            st.file_uploader("SVG file", type=["svg"], key="svg_upload", disabled=running)
        if ss.diameter_mm > max_mm:
            ss.diameter_mm = max_mm
        st.slider("Size (mm)", 20.0, max_mm, key="diameter_mm", step=5.0, disabled=running,
                  help=f"Circle around the drawing (its bounding box fits it). Default {default_mm:.0f} mm, at most "
                       f"{max_mm:.0f} mm: the pen no longer passes the hole well beyond.")
        lim = max_mm / 2
        c1, c2 = st.columns(2)
        c1.slider("Shift right (mm)", -lim, lim, key="dx_mm", step=1.0, disabled=running)
        c2.slider("Shift down (mm)", -lim, lim, key="dy_mm", step=1.0, disabled=running)

        def reset():
            ss.diameter_mm, ss.dx_mm, ss.dy_mm = default_mm, 0.0, 0.0
        st.button("Centre, default size", on_click=reset, disabled=running)
        with st.expander("Motion"):
            from ..robot.rcm_runner import axial_stop
            st.radio("Control", ["position", "admittance", "impedance"], key="control", horizontal=True, disabled=running,
                     format_func={"impedance": "Impedance + force", "position": "Position (stiff)",
                                  "admittance": "Position + force while drawing"}.get,
                     help="Position (default): the robot's stiff joint impedance controller follows the poses (small tracking error, the pen stays on the hole centre), no force control and no RCM feedback: the pen goes exactly to the planned depth. "
                          "Position + force while drawing: the same stiff control for the approach, through the hole, "
                          "tilting and between strokes; only while the pen is on the board, the force along the pen "
                          "is held at the set value (admittance: the pose moves along the pen axis). "
                          "Impedance + force: Franka's Cartesian impedance at the pen tip, the force along the pen "
                          "held at the set value, RCM feedback on; compliant, it lags a few mm when the pen tilts. "
                          "The safety stops stay in all.")
            position = ss.control == "position"
            if ss.control == "admittance":
                st.radio("Force direction", ["pen", "normal"], key="force_along", horizontal=True,
                         disabled=running, format_func={"pen": "Along the pen", "normal": "Board normal (down)"}.get,
                         help="Along the pen: the force along the pen axis is held, the tip moves along the axis "
                              "(the drawn point stays exactly). Board normal: the force straight into the board is "
                              "held, the tip moves along the board normal and the pen turns a little to keep "
                              "passing the hole centre (the drawn point moves by depth x tan(tilt), ~0.05 mm).")
            if position:
                st.number_input("Pen into the board (mm)", 0.0, 1.0, key="depth_mm", step=0.1, disabled=running,
                                help="Position control: how far the pen tip is commanded below the calibrated "
                                     "board. Start at 0 and go up in 0.1 mm steps: the stiff arm turns every 0.1 mm "
                                     f"into force quickly (the run stops at {axial_stop(ss.force_n):g} N).")
                c1, c2 = st.columns(2)
                tip = ("Extra depth per 10 mm from the point below the hole, a smooth tilt of the depth (no steps): "
                       "for a board that is lower on one side, e.g. a circle that does not touch in its top right. "
                       "Negative: less depth. Add the same amount to 'Pen into the board' so the opposite side "
                       "still touches.")
                c1.number_input("Deeper to the right (mm / 10 mm)", -1.0, 1.0, key="depth_right", step=0.05,
                                disabled=running, help=tip)
                c2.number_input("Deeper upwards (mm / 10 mm)", -1.0, 1.0, key="depth_up", step=0.05,
                                disabled=running, help=tip)
            st.slider("Force along the pen (N)", 0.2, 5.0, key="force_n", step=0.1, disabled=running or position,
                      help=(f"Default {DEFAULT_FORCE_N:g} N (the pen is rigid in the tube). The run stops smoothly at "
                           f"{axial_stop(ss.force_n):g} N (3 N above, at least 4 N).") + (
                           " Not used with position control." if position else ""))
            st.slider("Drawing speed (mm/s)", 5.0, 80.0, key="speed_mm_s", step=5.0, disabled=running)
            st.slider("Retract between strokes (mm)", 3.0, 30.0, key="lift_mm", step=1.0, disabled=running)
            st.toggle("Dry run on the robot", key="dry_run", disabled=running,
                      help=f"The same path {ss.dry_gap_mm:g} mm more retracted along the pen: the pen never "
                           "touches the board, no force.")
            if ss.dry_run:
                st.number_input("Dry-run gap above the board (mm)", 2.0, 50.0, key="dry_gap_mm", step=1.0,
                                disabled=running,
                                help="How far the pen tip stays off the board, along the pen axis (tilted pen: a "
                                     "little less straight above the board). The retraction between strokes comes "
                                     "on top. If the board calibration is off by more than this, the pen touches.")
        if ss.drawing is not None:
            for w in ss.drawing.warnings:
                st.caption(f"⚠ {w}")
    with right:
        if ss.get("plan_error"):
            st.error(ss.plan_error)
        if ss.planned:
            _actions(demo)
            _live()
            _plan_plot()
            _camera_overlay(demo)


def job_settings() -> tuple[RcmSettings, str]:
    """The settings the robot job runs with (settings() + the dry-run gap) and what they mean, for the job name."""
    ss = st.session_state
    rs, what = settings(), ""
    if ss.dry_run:
        rs.hover = float(ss.dry_gap_mm) / 1000
        what += f" (dry run, {ss.dry_gap_mm:g} mm above the board)"
    if ss.get("control") == "admittance":
        what += (f" (position control, {ss.force_n:g} N "
                 + ("along the board normal" if ss.get("force_along") == "normal" else "along the pen")
                 + " while drawing)")
    if ss.get("control") == "position":
        what += f" (position control, pen {ss.depth_mm:g} mm in" + (
            f", +{ss.depth_right:g} right / +{ss.depth_up:g} up per 10 mm" if ss.depth_right or ss.depth_up
            else "") + ")"
    return rs, what


def _start_job(board, hole, strokes, robot_ip: str, name: str, sim_reset: bool = False) -> None:
    ss = st.session_state
    from ..robot.jobs import draw_job
    rs, what = job_settings()
    name += what
    try:
        job = draw_job(board, hole, strokes, rs, config.pen_length(ss.setup, robot_ip), name=ss.drawing_name,
                       pen_xy=config.pen_tip_xy(ss.setup, robot_ip), control=ss.get("control", "position"),
                       force_along=ss.get("force_along", "pen"))
        job["robot_ip"], job["sim_reset"] = robot_ip, sim_reset
        state.ROBOT.start(job, name=name)
        ss.robot_drawing = True
        ss.live_setup = (board, config.geometry(board, hole), strokes)       # what the board view shows
        state.log(f"{name} on {robot_ip}" + (" (MuJoCo sim)" if config.is_sim(robot_ip) else ""))
    except Exception as exc:
        state.flash("error", f"Could not start: {exc}", exc)


def _draw() -> None:
    """Draw on the robot of the Robot page (or the sim, robot IP "sim"), with the active calibrations."""
    ss = st.session_state
    board, hole, _ = state.active()
    _start_job(board, hole, ss.planned[1], ss.robot_ip, f"Draw {ss.drawing_name}")


def _simulate() -> None:
    """The real drawing job on the MuJoCo sim (a viewer opens), the drawing placed on the sim's board the same way
    (size, shift around the point below the hole); it starts upright above the hole."""
    ss = st.session_state
    board, hole = config.sim_board(), config.sim_hole(ss.setup)
    try:
        geom = config.geometry(board, hole)
        placement = fit_in_circle(ss.drawing, circle_centre_mm(board, geom), ss.diameter_mm, ss.dx_mm, ss.dy_mm)
        strokes = svg_to_strokes(ss.drawing, placement)
    except Exception as exc:
        state.flash("error", f"Could not place the drawing in the sim: {exc}", exc)
        return
    _start_job(board, hole, strokes, config.SIM_IP, f"Draw {ss.drawing_name} (MuJoCo)", sim_reset=True)


def _actions(demo: bool) -> None:
    ss = st.session_state
    summary = ss.planned[3]
    runner = ss.runner
    running = busy()
    c = st.columns([1.1, 1.3, 1, 1.4], vertical_alignment="bottom")
    if mujoco_available():
        c[0].button("Simulate", on_click=_simulate, disabled=running, type="primary", width="stretch",
                    help="Runs the drawing job on the MuJoCo sim (FR3, CAD tool, hole stand); a viewer window opens "
                         "and stays open until you close it.")
        c[1].caption("MuJoCo, real time")
    else:
        if c[0].button("Simulate", disabled=running, type="primary", width="stretch",
                       help="Plays the plan back on the board view (install mujoco for the MuJoCo sim)."):
            ss.robot_drawing = False
            runner.start_plan(ss.planned[2], state.geometry()[0], speed=ss.sim_speed, name=ss.drawing_name)
            state.log(f"Simulate {ss.drawing_name}")
            st.rerun()
        c[1].select_slider("Speed", [1, 2, 5, 10], key="sim_speed", format_func=lambda v: f"{v}×",
                           label_visibility="collapsed")

    def stop():
        runner.stop()
        state.ROBOT.stop()
    c[2].button("Stop", on_click=stop, disabled=not running, width="stretch")
    sim = config.is_sim(ss.robot_ip)
    blocked = []
    if demo:
        blocked.append("Board and hole must be calibrated (or robot IP \"sim\" on the Robot page).")
    if not summary.ok:
        blocked.append("The plan breaks a limit.")
    if config.pen_length(ss.setup, ss.robot_ip) is None:
        blocked.append("Pen length not measured (Robot → Dimensions).")
    label = "Draw in the MuJoCo sim" if sim else "Draw on the robot"
    tip = " ".join(blocked) or (("MuJoCo sim (robot IP \"sim\"): " if sim else f"Robot {ss.robot_ip}: ")
                                 + "inserts the pen upright through the hole, draws with the force along the pen, "
                                   "pulls it out. Start with the pen above the plate.")
    c[3].button(label, on_click=_draw, disabled=running or bool(blocked), width="stretch", help=tip)


def _live() -> None:
    ss = st.session_state
    running = busy()

    @st.fragment(run_every=0.3 if running else None)
    def live():
        planned = ss.planned
        if planned is None:
            return
        board, geom, _ = state.geometry()
        strokes = planned[1]
        runner = live_runner()
        if runner is state.ROBOT and ss.get("live_setup"):
            board, geom, strokes = ss.live_setup
        s = runner.status()
        active = s.state != "idle"
        if runner is state.ROBOT:                          # the robot process sends what the pen drew
            trace = [list(seg) for seg in s.trace if seg]
        else:
            trace = [list(seg) for seg in runner.trace] if active else None
        st.markdown(preview.board_svg(board, geom, strokes, ss.diameter_mm,
                                      float(ss.setup["draw_circle"]["max_mm"]), trace=trace,
                                      tip=s.tool_xy_mm if s.running else None, tip_down=s.tool_down),
                    unsafe_allow_html=True)
        summary = planned[3]
        if active:
            st.progress(min(max(s.progress, 0.0), 1.0), text=s.message or s.state)
            if runner is state.ROBOT:
                r = st.columns(3)
                fmt = lambda v, f: "–" if v is None else f.format(v)                       # noqa: E731
                r[0].metric("Pen axis from the hole centre", fmt(s.rcm_error_mm, "{:.2f} mm"))
                r[1].metric("Force along the pen", fmt(s.force_n, "{:.1f} N"))
                r[2].metric("Force sideways", fmt(s.lateral_force_n, "{:.1f} N"))
                force_plot.show(s, "Force along the pen (N)")
                if s.state == "error":
                    st.error(s.message)
                if s.log:
                    with st.expander("Robot log (also in the log below)", expanded=s.state == "error"):
                        st.code("\n".join(s.log[-30:]), language=None)
        c = st.columns(4)
        c[0].metric("Strokes", summary.strokes if not s.running else f"{s.stroke_index + 1} / {summary.strokes}")
        c[1].metric("Pen down", f"{summary.length_mm / 1000:.2f} m")
        c[2].metric("Duration", f"{summary.duration_s:.0f} s")
        c[3].metric("Max tilt", f"{summary.max_tilt_deg:.1f}°")
        default_mm = float(ss.setup["draw_circle"]["default_mm"])
        if summary.max_circle_mm > default_mm + 0.5:
            st.warning(f"The drawing reaches a {summary.max_circle_mm:.0f} mm circle around the hole (default "
                       f"{default_mm:.0f} mm): the pen gets tight in the hole.")
        for p in summary.problems:
            st.error(p)
        if summary.ok:
            st.success("The plan stays inside the limits (drawing circle, hole, flange height).")
        if running and not s.running:
            st.rerun()                         # finished: whole page (buttons) follows
    live()


# ---------------------------------------------------------------- camera: where the drawing lands
def _camera_overlay(demo: bool) -> None:
    """The live camera image with the planned strokes in it (board calibration + robot pose + hand-eye), to check
    before drawing where the pen will go."""
    ss = st.session_state
    ss.setdefault("cam_overlay", False)
    with st.expander("Camera: where the drawing lands", expanded=ss.cam_overlay):
        st.toggle("Show the drawing in the live camera", key="cam_overlay",
                  help="Projects the planned strokes into the camera image with the board calibration, the robot "
                       "pose and the hand-eye calibration. Magenta: the strokes; orange: the drawing circle; cyan "
                       "rings: where the markers should be (on the detected markers if the calibrations are right); "
                       "red cross: the hole and the board point below it.")
        if not ss.cam_overlay:
            return
        if demo or config.is_sim(ss.robot_ip):
            st.info("Needs the real setup: the board and hole calibrations, not the demo or the sim.")
            return

        @st.fragment(run_every=0.5)
        def view():
            from .. import calibration, camera
            from ..robot.pose import MONITOR
            from ..vision.overlay import draw
            from ..handeye import detect
            from ..vision.rectify import annotate
            if MONITOR.raw is None:
                st.info("Connect the robot (Robot mode): the camera pose comes from the robot pose.")
                return
            try:
                f = camera.frame(ss.camera_source)
            except camera.NotAvailable as exc:
                st.info(f"No camera: {exc}")
                return
            if f is None or f.K is None:
                st.caption("Waiting for the camera …")
                return
            if camera.is_sim(f):
                st.info("The simulated camera does not show the real board: plug in the D435.")
                return
            T_fc = config.T_flange_camera(ss.setup)
            if T_fc is None:
                st.warning("No hand-eye calibration: the overlay uses the old hand mount and is wrong.")
            board, geom, _ = state.geometry()
            img = annotate(f.image, detect(f.image))
            centre = circle_centre_mm(board, geom)
            img, inside = draw(img, f.K, f.dist, calibration.camera_pose(MONITOR.raw, T_fc), board, ss.planned[1],
                               centre, float(ss.diameter_mm), geom.c)
            st.image(img, width="stretch",
                     caption=f"{f.source} · magenta: the drawing ({inside} points in view), orange: the drawing "
                             "circle, cyan: expected marker centres, red: the hole and the point below it")
        view()


# ---------------------------------------------------------------- the planned path, plotted before drawing
def _robot_start():
    """(tip position, orientation) the robot job would start from: the robot's pose now (flange + the pen), or None
    (not connected, or the sim: the plan then starts upright above the hole)."""
    ss = st.session_state
    from ..robot.pose import MONITOR
    from ..robot.tcp_pivot import flange_pose
    L = config.pen_length(ss.setup, ss.robot_ip)
    if config.is_sim(ss.robot_ip) or MONITOR.raw is None or L is None:
        return None
    T = flange_pose(MONITOR.raw)
    x, y = config.pen_tip_xy(ss.setup, ss.robot_ip)
    return T[:3, :3] @ np.array([x, y, L]) + T[:3, 3], T[:3, :3]


def _make_plot() -> None:
    ss = st.session_state
    from ..robot.plan_plot import png
    from ..robot.rcm_plans import rcm_strokes_plan
    board, hole, _ = state.active()
    geom = config.geometry(board, hole)
    L = config.pen_length(ss.setup, ss.robot_ip) or float(ss.setup["pen"].get("length_mm") or 300.0) / 1000
    rs, what = job_settings()
    start = _robot_start()
    try:
        plan = rcm_strokes_plan(geom, board, ss.planned[1], *(start or (None, None)), rs)
        title = (f"{ss.drawing_name}{what}, pen {L * 1000:.1f} mm, "
                 + ("from the robot's pose now" if start else "from upright above the hole"))
        ss.plan_png = (ss.planned[0], what, start is not None, png(plan, board, hole, L, title))
    except Exception as exc:
        state.flash("error", f"Could not plot the plan: {exc}", exc)


def _plan_plot() -> None:
    """The plan the robot job will run (same settings, from the robot's pose now): tip, flange and pen in 3D,
    speeds, height and tilt over time. Made on request (matplotlib takes a second)."""
    ss = st.session_state
    with st.expander("Planned path: pen tip, flange, pen through the hole"):
        st.caption("What the robot will do, before it does it: the same plan as the robot job (motion settings, dry "
                   "run), from the robot's current pose if it is connected. Check the flange speed (a low hole makes "
                   "it swing fast) and that the tip stays above the board until the strokes.")
        if importlib.util.find_spec("matplotlib") is None:
            st.caption("Needs matplotlib (start_rcmdraw.sh installs it; or `.venv/bin/pip install matplotlib`).")
            return
        st.button("Plot the plan", on_click=_make_plot, disabled=busy())
        got = ss.get("plan_png")
        if got is None:
            return
        key, what, from_robot, data = got
        if key != ss.planned[0] or what != job_settings()[1]:
            st.caption("⚠ The drawing or the settings changed since this plot: plot again.")
        st.image(data, width="stretch")
