"""Calibration mode: live camera, hand-eye calibration (flange -> camera), board calibration, hole calibration."""
from __future__ import annotations

import numpy as np
import streamlit as st

from .. import calibration, camera, config, handeye
from ..robot.pose import MONITOR
from ..vision.rectify import annotate, layout_problem
from . import state


def page() -> None:
    ss = st.session_state
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        _camera_view()
    with right:
        tab_he, tab_board, tab_hole = st.tabs(["Hand-eye", "Board", "Hole"])
        with tab_he:
            _hand_eye()
        with tab_board:
            _board()
        with tab_hole:
            _hole()
    if MONITOR.raw is None:
        st.caption("The robot is not connected (Robot mode): camera calibrations need the robot pose.")


# ---------------------------------------------------------------- camera
def _camera_view() -> None:
    ss = st.session_state
    c1, c2 = st.columns([1, 1], vertical_alignment="center")
    ss.setdefault("live_cam", True)
    ss.setdefault("cam_fps", 5)
    c1.toggle("Live camera", key="live_cam")
    c2.select_slider("Frames per second", [1, 2, 5, 10], key="cam_fps", label_visibility="collapsed",
                     format_func=lambda v: f"{v} fps")

    @st.fragment(run_every=1.0 / ss.cam_fps if ss.live_cam else None)
    def live():
        try:
            f = camera.frame()
        except camera.NotAvailable as exc:
            st.info(f"No camera: {exc}")
            return
        if f is None:
            st.caption("Waiting for the first image …")
            return
        markers = handeye.detect(f.image)
        st.image(annotate(f.image, markers), width="stretch",
                 caption=f"{f.source} · {len(markers)}/4 board markers fully in view: "
                         + (", ".join(map(str, sorted(markers))) or "none"))
        problem = layout_problem(markers)
        if problem:
            st.error(problem)
        if len(markers) >= handeye.MIN_MARKERS and f.K is not None:
            try:
                T, err = handeye.target_pose(markers, f.K, f.dist, _points())
                st.caption(f"Board seen at {np.linalg.norm(T[:3, 3]) * 1000:.0f} mm from the lens, "
                           f"reprojection {err:.2f} px")
            except ValueError:
                pass
    live()


# ---------------------------------------------------------------- hand-eye
def _points():
    ss = st.session_state
    return handeye.target_points(ss.get("he_w", 450.0), ss.get("he_h", 300.0), ss.marker_mm)


def _add_view() -> None:
    ss = st.session_state
    try:
        v = handeye.capture(lambda: MONITOR.raw, lambda: camera.frame(), _points())
        ss.he_views.append(v)
        ss.he_result = None
        state.flash("success", f"View {len(ss.he_views)} added: markers {list(v.markers)}, "
                               f"reprojection {v.reproj_px:.2f} px.")
    except Exception as exc:
        state.flash("error", f"View not added: {exc}", exc)


def _solve() -> None:
    ss = st.session_state
    try:
        ss.he_result = r = handeye.solve(ss.he_views)
        state.log(f"hand-eye solved ({r.method}, {len(ss.he_views)} views): lens at "
                  f"{np.round(r.T_flange_camera[:3, 3] * 1000, 2).tolist()} mm, scatter {r.spread_mm:.2f} mm / "
                  f"{r.spread_deg:.2f}°, per view {np.round(r.per_view_mm, 2).tolist()}; "
                  + "; ".join(r.warnings))
    except Exception as exc:
        state.flash("error", f"Hand-eye calibration failed: {exc}", exc)


def _save() -> None:
    ss = st.session_state
    r = ss.he_result
    handeye.save(r, ss.he_views, ss.setup, config.CONFIG_DIR / "hand_eye.local.yaml")
    config.save_setup(ss.setup)
    state.flash("success", f"Flange → camera saved ({len(ss.he_views)} views, board scatter "
                           f"{r.spread_mm:.1f} mm). Calibrate the board again with it.")


def _hand_eye() -> None:
    ss = st.session_state
    st.markdown("Where the lens sits on the flange. Guide the arm by hand to different views of the board "
                "(heights, tilts, turns about the camera axis), hold it still, **Add view**. "
                f"At least {handeye.MIN_VIEWS} views, better {handeye.GOOD_VIEWS}+. Keep the pen out of the hole.")
    have = config.T_flange_camera(ss.setup)
    he = ss.setup["camera"].get("hand_eye")
    if have is None:
        st.warning("Not calibrated yet: the camera uses the old hand mount as a placeholder.")
    else:
        st.caption(f"Current: lens at {np.round(have[:3, 3] * 1000, 1).tolist()} mm in the flange frame"
                   + (f" · {he['views']} views, {he['spread_mm']} mm, {he['stamp']}" if he else ""))
    board = ss.board
    if "he_w" not in ss:
        ss.he_w = board.width_mm if board else 450.0
        ss.he_h = board.height_mm if board else 300.0
    c = st.columns(3)
    c[0].number_input("Marker 0→1 (mm)", 50.0, 2000.0, key="he_w", step=1.0,
                      help="Centre to centre. From the board calibration, or measure it.")
    c[1].number_input("Marker 0→3 (mm)", 50.0, 2000.0, key="he_h", step=1.0)
    c[2].number_input("Marker size (mm)", 10.0, 200.0, key="marker_mm", step=1.0)
    c = st.columns(3)
    c[0].button("Add view", on_click=_add_view, type="primary", width="stretch", disabled=MONITOR.raw is None)
    c[1].button("Remove last", on_click=lambda: (ss.he_views.pop(), setattr(ss, "he_result", None)),
                width="stretch", disabled=not ss.he_views)
    c[2].button("Clear", on_click=lambda: (ss.he_views.clear(), setattr(ss, "he_result", None)),
                width="stretch", disabled=not ss.he_views)
    if ss.he_views:
        rr = handeye.rotation_range_deg(ss.he_views)
        st.caption(f"{len(ss.he_views)} views · orientations differ by up to {rr:.0f}° · reprojection "
                   f"{max(v.reproj_px for v in ss.he_views):.2f} px at most")
    st.button("Solve", on_click=_solve, disabled=len(ss.he_views) < handeye.MIN_VIEWS)
    r = ss.he_result
    if r is not None:
        st.success(f"Lens at {np.round(r.T_flange_camera[:3, 3] * 1000, 1).tolist()} mm in the flange frame "
                   f"({r.method}). Board scatter over the views: {r.spread_mm:.1f} mm, {r.spread_deg:.2f}°.")
        for w in r.warnings:
            st.warning(w)
        st.caption("Per view (mm from the mean board position): "
                   + ", ".join(f"{i + 1}: {d:.1f}" for i, d in enumerate(r.per_view_mm)))
        st.button("Save as flange → camera", on_click=_save, type="primary")


# ---------------------------------------------------------------- board
def _calibrate_board() -> None:
    ss = st.session_state
    try:
        cal = calibration.run_on_robot(lambda: MONITOR.raw, lambda: camera.frame(), ss.marker_mm,
                                       T_flange_camera=config.T_flange_camera(ss.setup))
        calibration.save(cal, f"camera (ArUco, D435), RCM-Draw, marker {ss.marker_mm:g} mm")
        state.reload_calibrations()
        state.flash("success", f"Board calibrated: {cal.size_mm[0]:.1f} × {cal.size_mm[1]:.1f} mm, plane residuals "
                               f"≤ {max(abs(r) for r in cal.residuals_mm):.1f} mm."
                    + "".join(f" ⚠ {w}" for w in cal.warnings))
    except Exception as exc:
        state.flash("error", f"Board calibration failed: {exc}", exc)


def _board() -> None:
    ss = st.session_state
    if ss.board_error:
        st.error(f"Board calibration could not be read: {ss.board_error}")
    if ss.board is not None:
        b = ss.board
        st.success(f"Calibrated: {b.width_mm:.1f} × {b.height_mm:.1f} mm (marker 0→1, 0→3)")
        st.caption(b.source)
        for w in b.warnings:
            st.warning(w)
    else:
        st.info("Not calibrated: the app uses a demo board.")
    if config.T_flange_camera(ss.setup) is None:
        st.caption("⚠ Do the hand-eye calibration first: without it the board lands where the old hand mount "
                   "would put it.")
    st.button("Calibrate with the camera", on_click=_calibrate_board, type="primary", disabled=MONITOR.raw is None,
              help="Robot connected and still, all 4 markers fully in view.")
    up = st.file_uploader("Or load a board calibration (YAML)", type=["yaml", "yml"], key="board_upload")
    if up is not None and st.button("Use this board calibration"):
        try:
            from ..board import BoardGeometry
            text = up.getvalue().decode()
            BoardGeometry.from_calibration(text)               # validate first
            calibration.CONFIG.parent.mkdir(parents=True, exist_ok=True)
            calibration.CONFIG.write_text(text)
            state.reload_calibrations()
            state.flash("success", "Board calibration loaded.")
            st.rerun()
        except Exception as exc:
            state.flash("error", f"Not a board calibration: {exc}", exc)
            st.rerun()


# ---------------------------------------------------------------- hole
def _hole() -> None:
    ss = st.session_state
    if ss.hole_error:
        st.error(f"Hole calibration could not be read: {ss.hole_error}")
    if ss.hole is not None:
        h = ss.hole
        st.success(f"Calibrated: centre {np.round(h.centre * 1000, 1).tolist()} mm (base), "
                   f"±{h.uncertainty * 1000:.1f} mm")
        st.caption(h.source)
        if ss.board is not None:
            board, geom, _ = state.geometry()
            x, y = board.from_drawing(*geom.centre_uv)
            st.caption(f"{geom.height * 1000:.1f} mm above the board, above board point ({x:.0f}, {y:.0f}) mm")
            if h.normal is not None:
                ang = np.degrees(np.arccos(np.clip(h.normal @ geom.n_board, -1, 1)))
                st.caption(f"Plate tilted {ang:.1f}° against the board")
    else:
        st.info(f"No hole calibration ({config.HOLE.name}): the app assumes the hole "
                f"{config.DEMO_HEIGHT_M * 1000:.0f} mm above the middle of the board (demo).")
    up = st.file_uploader("Load a hole calibration (YAML, see hole_calibration/README.md)", type=["yaml", "yml"],
                          key="hole_upload")
    if up is not None and st.button("Use this hole calibration"):
        try:
            text = up.getvalue().decode()
            config.hole_from_text(text, ss.setup)               # validate first
            config.HOLE.write_text(text)
            state.reload_calibrations()
            state.flash("success", "Hole calibration loaded.")
            st.rerun()
        except Exception as exc:
            state.flash("error", f"Not a hole calibration: {exc}", exc)
            st.rerun()
