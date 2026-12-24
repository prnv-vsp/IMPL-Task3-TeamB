"""Drawing mode: pick an SVG, place it in the drawing circle, motion settings, board preview, plan
check, simulate (plays the plan back), stop.

All inputs live in st.session_state under widget keys, so ensure_plan() (called before the page) always plans
with the current values.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import streamlit as st

from .. import config, preview
from ..drawing import SvgError, load_svg, svg_to_strokes
from ..layout import circle_centre_mm, fit_in_circle, plan_drawing
from ..robot.rcm_plans import RcmSettings
from . import state

UPLOAD = "Upload …"
log = logging.getLogger("rcmdraw.drawing")
ROBOT_PENDING = "Drawing on the robot comes with the robot runner (force along the pen axis, RCM monitoring)."


def defaults() -> None:
    ss = st.session_state
    names = [f.name for f in config.svg_files()]
    ss.setdefault("svg_choice", "impl.svg" if "impl.svg" in names else (names[0] if names else UPLOAD))
    ss.setdefault("diameter_mm", float(ss.setup["draw_circle"]["default_mm"]))
    ss.setdefault("dx_mm", 0.0)
    ss.setdefault("dy_mm", 0.0)
    ss.setdefault("force_n", 3.0)
    ss.setdefault("speed_mm_s", 30.0)
    ss.setdefault("lift_mm", 10.0)
    ss.setdefault("sim_speed", 5)


def settings() -> RcmSettings:
    ss = st.session_state
    return RcmSettings(push_n=float(ss.force_n), speed=ss.speed_mm_s / 1000, lift=ss.lift_mm / 1000)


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
    running = ss.runner.status().running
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
            st.slider("Force along the pen (N)", 0.5, 10.0, key="force_n", step=0.5, disabled=running,
                      help="The pen is rigid: keep it low.")
            st.slider("Drawing speed (mm/s)", 5.0, 80.0, key="speed_mm_s", step=5.0, disabled=running)
            st.slider("Retract between strokes (mm)", 3.0, 30.0, key="lift_mm", step=1.0, disabled=running)
        if ss.drawing is not None:
            for w in ss.drawing.warnings:
                st.caption(f"⚠ {w}")
    with right:
        if ss.get("plan_error"):
            st.error(ss.plan_error)
        if ss.planned:
            _actions(demo)
            _live()


def _actions(demo: bool) -> None:
    ss = st.session_state
    summary = ss.planned[3]
    runner = ss.runner
    running = runner.status().running
    c = st.columns([1.1, 1.3, 1, 1.4], vertical_alignment="bottom")
    if c[0].button("Simulate", disabled=running, type="primary", width="stretch"):
        runner.start_plan(ss.planned[2], state.geometry()[0], speed=ss.sim_speed, name=ss.drawing_name)
        state.log(f"Simulate {ss.drawing_name}")
        st.rerun()
    c[1].select_slider("Speed", [1, 2, 5, 10], key="sim_speed", format_func=lambda v: f"{v}×",
                       label_visibility="collapsed")
    if c[2].button("Stop", disabled=not running, width="stretch"):
        runner.stop()
    blocked = [ROBOT_PENDING]
    if demo:
        blocked.append("Board and hole must be calibrated.")
    if not summary.ok:
        blocked.append("The plan breaks a limit.")
    c[3].button("Draw on the robot", disabled=True, width="stretch", help=" ".join(blocked))


def _live() -> None:
    ss = st.session_state
    running = ss.runner.status().running

    @st.fragment(run_every=0.3 if running else None)
    def live():
        planned = ss.planned
        if planned is None:
            return
        board, geom, _ = state.geometry()
        s = ss.runner.status()
        active = s.state != "idle"
        trace = [list(seg) for seg in ss.runner.trace] if active else None
        st.markdown(preview.board_svg(board, geom, planned[1], ss.diameter_mm,
                                      float(ss.setup["draw_circle"]["max_mm"]), trace=trace,
                                      tip=s.tool_xy_mm if s.running else None, tip_down=s.tool_down),
                    unsafe_allow_html=True)
        summary = planned[3]
        if active:
            st.progress(min(max(s.progress, 0.0), 1.0), text=s.message or s.state)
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
