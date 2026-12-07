"""Calibration mode: live camera, hand-eye calibration (flange -> camera), TCP (pen tip), board calibration, hole
calibration."""
from __future__ import annotations

import time

import numpy as np
import streamlit as st

from .. import calibration, camera, config, handeye
from ..robot import tcp_pivot
from ..robot.pose import MONITOR
from ..vision.rectify import annotate, layout_problem
from . import state


def page() -> None:
    ss = st.session_state
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        _camera_view()
    with right:
        tab_he, tab_tcp, tab_board, tab_hole = st.tabs(["Hand-eye", "TCP", "Board", "Hole"])
        with tab_he:
            _hand_eye()
        with tab_tcp:
            _tcp()
        with tab_board:
            _board()
        with tab_hole:
            _hole()
    if MONITOR.raw is None:
        st.caption("The robot is not connected (Robot mode): camera calibrations need the robot pose.")


# ---------------------------------------------------------------- camera
def _frame():
    """The newest frame from the camera chosen in Robot mode (the simulated one shows the ChArUco board set here)."""
    return camera.frame(st.session_state.camera_source, target=_charuco(quiet=True))


def _real_frame():
    """A frame for a calibration: only from the D435."""
    f = _frame()
    if camera.is_sim(f):
        raise ValueError("The simulated camera does not follow the robot: plug in the D435 (or pick it in Robot "
                         "mode) to calibrate.")
    return f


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
            f = _frame()
        except camera.NotAvailable as exc:
            st.info(f"No camera: {exc}")
            return
        if f is None:
            st.caption("Waiting for the first image …")
            return
        markers = handeye.detect(f.image)
        img = annotate(f.image, markers)
        ch_text = ""
        target = _charuco(quiet=True)
        if target is not None:
            found = target.detect(f.image)
            img = target.draw(img, found)
            ch_text = f" · ChArUco: {len(found[1])}/{target.n_corners} corners"
            if len(found[1]) >= handeye.MIN_CORNERS and f.K is not None:
                try:
                    T, err, _ = target.pose(found, f.K, f.dist)
                    ch_text += f" at {np.linalg.norm(T[:3, 3]) * 1000:.0f} mm, {err:.2f} px"
                except ValueError:
                    pass
        if camera.is_sim(f):
            st.caption("Simulated camera (no D435 found, or chosen in Robot mode): it does not follow the robot, "
                       "so it can not be used to calibrate.")
        st.image(img, width="stretch",
                 caption=f"{f.source} · {len(markers)}/4 board markers fully in view: "
                         + (", ".join(map(str, sorted(markers))) or "none") + ch_text)
        problem = layout_problem(markers)
        if problem:
            st.error(problem)
        if len(markers) >= handeye.MIN_MARKERS and f.K is not None:
            try:
                T, err = handeye.target_pose(markers, f.K, f.dist, _board_points())
                st.caption(f"Board seen at {np.linalg.norm(T[:3, 3]) * 1000:.0f} mm from the lens, "
                           f"reprojection {err:.2f} px")
            except ValueError:
                pass
    live()


# ---------------------------------------------------------------- hand-eye
def _board_points():
    """The drawing board's 4 markers (sizes from its calibration, else the standard board): for the live caption."""
    ss = st.session_state
    b = ss.board
    return handeye.target_points(b.width_mm if b else 450.0, b.height_mm if b else 300.0, ss.marker_mm)


CHARUCO_KEYS = {"he_cx": "squares_x", "he_cy": "squares_y", "he_sq": "square_mm", "he_mk": "marker_mm",
                "he_dict": "dictionary", "he_legacy": "legacy"}


def _charuco_defaults() -> None:
    """The ChArUco board's sizes: from the setup (camera.charuco), else the lab board."""
    ss = st.session_state
    saved = (ss.setup.get("camera") or {}).get("charuco") or {}
    d = handeye.Charuco()
    for key, field in CHARUCO_KEYS.items():
        ss.setdefault(key, saved.get(field, getattr(d, field)))


def _charuco(quiet: bool = False) -> handeye.Charuco | None:
    ss = st.session_state
    _charuco_defaults()
    try:
        t = handeye.Charuco(int(ss.he_cx), int(ss.he_cy), float(ss.he_sq), float(ss.he_mk), ss.he_dict,
                            bool(ss.he_legacy))
        t.check()
        return t
    except Exception:
        if quiet:
            return None
        raise


def _add_view() -> None:
    ss = st.session_state
    try:
        v = handeye.capture(lambda: MONITOR.raw, _real_frame, _charuco())
        ss.he_views.append(v)
        ss.he_result = None
        state.flash("success", f"View {len(ss.he_views)} added: {len(v.markers)} ChArUco corners, "
                               f"reprojection {v.reproj_px:.2f} px.")
    except Exception as exc:
        state.flash("error", f"View not added: {exc}", exc)


def _solve() -> None:
    ss = st.session_state
    try:
        ss.he_result = r = handeye.solve(ss.he_views)
        state.log(f"hand-eye solved ({r.method}, {len(ss.he_views)} views, ChArUco {_charuco().as_dict()}): lens "
                  f"at {np.round(r.T_flange_camera[:3, 3] * 1000, 2).tolist()} mm, scatter {r.spread_mm:.2f} mm / "
                  f"{r.spread_deg:.2f}°, per view {np.round(r.per_view_mm, 2).tolist()}; "
                  + "; ".join(r.warnings))
    except Exception as exc:
        state.flash("error", f"Hand-eye calibration failed: {exc}", exc)


def _remove_view(i: int) -> None:
    """Drop view i; a result there was is solved again from the rest (if enough are left)."""
    ss = st.session_state
    had = ss.he_result is not None
    ss.he_views.pop(i)
    ss.he_result = None
    if had and len(ss.he_views) >= handeye.MIN_VIEWS:
        _solve()
    state.flash("success", f"View {i + 1} removed, {len(ss.he_views)} left"
                + (" (solved again)." if ss.he_result is not None else "."))


def _views_list() -> None:
    """Every view in a row: what it saw, how far it sits from the others after Solve, and ✕ to remove it."""
    ss = st.session_state
    r = ss.he_result
    d = r.per_view_mm if r is not None and len(r.per_view_mm) == len(ss.he_views) else None
    worst = int(np.argmax(d)) if d else -1
    with st.expander(f"Views ({len(ss.he_views)})", expanded=True):
        for i, v in enumerate(ss.he_views):
            dist = np.linalg.norm(v.T_cam_target[:3, 3]) * 1000
            fl = np.round(v.T_base_flange[:3, 3] * 1000).astype(int).tolist()
            text = (f"**{i + 1}** · {len(v.markers)} corners · {v.reproj_px:.2f} px · board {dist:.0f} mm from the "
                    f"lens · flange at {fl} mm")
            if d is not None:
                text += f" · **{d[i]:.1f} mm** off the mean"
                if i == worst and d[i] > max(2 * float(np.median(d)), 2.0):
                    text += " ⚠ the worst: remove it?"
            c = st.columns([12, 1], vertical_alignment="center")
            c[0].markdown(text)
            c[1].button("✕", key=f"he_rm_{i}", on_click=_remove_view, args=(i,), help=f"Remove view {i + 1}")
        if d is None:
            st.caption("After Solve: how far each view puts the board from the mean of all (large = a bad view).")


def _save() -> None:
    ss = st.session_state
    r, target = ss.he_result, _charuco()
    handeye.save(r, ss.he_views, ss.setup, config.CONFIG_DIR / "hand_eye.local.yaml", target)
    ss.setup["camera"]["charuco"] = target.as_dict()
    config.save_setup(ss.setup)
    state.flash("success", f"Flange → camera saved ({len(ss.he_views)} views, target scatter "
                           f"{r.spread_mm:.1f} mm). Calibrate the board again with it.")


def _clear_views() -> None:
    ss = st.session_state
    ss.he_views.clear()
    ss.he_result = None


def _hand_eye() -> None:
    ss = st.session_state
    st.markdown("Where the lens sits on the flange, with a **ChArUco board** lying still in the workspace. Guide "
                "the arm by hand to different views of it (heights, tilts, turns about the camera axis), hold it "
                f"still, **Add view**. At least {handeye.MIN_VIEWS} views, better {handeye.GOOD_VIEWS}+. Keep the "
                "pen out of the hole.")
    have = config.T_flange_camera(ss.setup)
    he = ss.setup["camera"].get("hand_eye")
    if have is None:
        st.warning("Not calibrated yet: the camera uses the old hand mount as a placeholder.")
    else:
        st.caption(f"Current: lens at {np.round(have[:3, 3] * 1000, 1).tolist()} mm in the flange frame"
                   + (f" · {he['views']} views, {he['spread_mm']} mm, {he['stamp']}" if he else ""))
    _charuco_defaults()
    locked = bool(ss.he_views)                       # the views were taken with these sizes
    with st.expander("ChArUco board", expanded=not locked and not (ss.setup["camera"].get("charuco"))):
        c = st.columns(3)
        c[0].number_input("Squares along x", 3, 30, key="he_cx", step=1, disabled=locked)
        c[1].number_input("Squares along y", 3, 30, key="he_cy", step=1, disabled=locked)
        c[2].selectbox("Dictionary", handeye.DICTIONARIES, key="he_dict", disabled=locked)
        c = st.columns(3)
        c[0].number_input("Square (mm)", 2.0, 300.0, key="he_sq", step=0.1, format="%.2f", disabled=locked,
                          help="Measured on the print (a printer scales).")
        c[1].number_input("Marker (mm)", 1.0, 300.0, key="he_mk", step=0.1, format="%.2f", disabled=locked)
        c[2].toggle("Legacy pattern", key="he_legacy", disabled=locked,
                    help="Boards from OpenCV < 4.6 or calib.io with 'legacy' ticked (matters for an even number of "
                         "rows). If no corners are found, try the other setting.")
        if locked:
            st.caption("Clear the views to change the board.")
        try:
            t = _charuco()
            st.caption(f"{t.n_corners} inner corners.")
            if t.dictionary.startswith("DICT_4X4_50"):
                st.warning("Same dictionary as the drawing board's markers (DICT_4X4_50, ids 0-3): keep the drawing "
                           "board out of view while calibrating.")
        except ValueError as exc:
            st.error(str(exc))
    c = st.columns(3)
    c[0].button("Add view", on_click=_add_view, type="primary", width="stretch", disabled=MONITOR.raw is None)
    c[1].button("Remove last", on_click=lambda: (ss.he_views.pop(), setattr(ss, "he_result", None)),
                width="stretch", disabled=not ss.he_views)
    c[2].button("Clear", on_click=_clear_views, width="stretch", disabled=not ss.he_views)
    if ss.he_views:
        rr = handeye.rotation_range_deg(ss.he_views)
        st.caption(f"{len(ss.he_views)} views · orientations differ by up to {rr:.0f}° · reprojection "
                   f"{max(v.reproj_px for v in ss.he_views):.2f} px at most")
        _views_list()
    st.button("Solve", on_click=_solve, disabled=len(ss.he_views) < handeye.MIN_VIEWS)
    r = ss.he_result
    if r is not None:
        st.success(f"Lens at {np.round(r.T_flange_camera[:3, 3] * 1000, 1).tolist()} mm in the flange frame "
                   f"({r.method}). Target scatter over the views: {r.spread_mm:.1f} mm, {r.spread_deg:.2f}°.")
        for w in r.warnings:
            st.warning(w)
        st.button("Save as flange → camera", on_click=_save, type="primary")


# ---------------------------------------------------------------- TCP (pen tip), Yash's pivot method
TCP_SAMPLES = 6                 # robot states per pose (the monitor reads at 10 Hz: ~0.6 s)


def _tcp_record() -> None:
    ss = st.session_state
    states, last = [], None
    end = time.time() + 2.0
    while len(states) < TCP_SAMPLES and time.time() < end:
        raw = MONITOR.raw
        if raw is not None and raw is not last:
            states.append(raw)
            last = raw
        time.sleep(0.02)
    if len(states) < 2:
        state.flash("error", "No robot pose: connect the robot in Robot mode.")
        return
    R, p, spread = tcp_pivot.pose_from_states(states)
    if spread * 1000 > tcp_pivot.STILL_MM:
        state.flash("warning", f"The arm moved {spread * 1000:.1f} mm while recording: hold it still, record again.")
        return
    near = [np.degrees(np.arccos(np.clip((np.trace(R.T @ Q) - 1) / 2, -1, 1))) for Q, _ in ss.tcp_poses]
    ss.tcp_poses.append((R, p))
    msg = f"Pose {len(ss.tcp_poses)} recorded."
    if near and min(near) < 5:
        msg += " Almost the same orientation as an earlier pose (< 5°): tilt it differently for the next one."
    state.flash("success", msg)


def _tcp_solution():
    ss = st.session_state
    if len(ss.tcp_poses) < tcp_pivot.MIN_POSES:
        return None
    R = np.array([r for r, _ in ss.tcp_poses])
    p = np.array([q for _, q in ss.tcp_poses])
    return tcp_pivot.solve_pivot(R, p), R, p


def _tcp_save() -> None:
    ss = st.session_state
    r, R, p = _tcp_solution()
    tcp_pivot.save(tcp_pivot.OUT, list(R), list(p), r)
    tcp_pivot.to_setup(ss.setup, r["t"])
    config.save_setup(ss.setup)
    state.reload_calibrations()
    state.flash("success", f"Pen length {r['t'][2] * 1000:.1f} mm saved (this PC: config/rcm_setup.local.yaml, "
                           f"loaded on every start). The drawing uses it now.")


def _tcp() -> None:
    ss = st.session_state
    ss.setdefault("tcp_poses", [])
    st.markdown("Where the pen tip is (flange → tip), as a UR robot's TCP calibration: put the tip on **one fixed "
                "sharp point** (e.g. a board corner, a cone), guide the arm by hand so the tip stays on it, and "
                f"**Record pose** with the tool tilted different ways. At least {tcp_pivot.MIN_POSES} poses, better "
                "6-8: straight down, then tilted 20-40° towards +x, −x, +y, −y. Only reads the robot pose, never "
                "moves the arm.")
    length = ss.setup["pen"].get("length_mm")
    if length:
        xy = ss.setup["pen"].get("tip_offset_mm") or [0, 0]
        st.caption(f"Now: pen length {float(length):.1f} mm, tip {np.hypot(*xy):.2f} mm off the flange axis.")
    else:
        st.caption("Not calibrated yet: the drawing on the robot needs the pen length.")
    c = st.columns(3)
    c[0].button("Record pose", on_click=_tcp_record, type="primary", width="stretch", disabled=MONITOR.raw is None,
                help="Hold the arm still: averages ~0.6 s of poses.")
    c[1].button("Remove last", key="tcp_undo", on_click=lambda: ss.tcp_poses.pop(), width="stretch",
                disabled=not ss.tcp_poses)
    c[2].button("Clear", key="tcp_clear", on_click=lambda: ss.tcp_poses.clear(), width="stretch",
                disabled=not ss.tcp_poses)
    if MONITOR.raw is None:
        st.caption("Connect the robot in Robot mode (Desk: FCI on; guiding: the buttons on the wrist).")
    n = len(ss.tcp_poses)
    if n and n < tcp_pivot.MIN_POSES:
        st.caption(f"{n} pose(s): {tcp_pivot.MIN_POSES - n} more to solve.")
    sol = _tcp_solution()
    if sol is None:
        return
    r, R, _ = sol
    t, res = r["t"], r["residuals"]
    st.success(f"Pen length {t[2] * 1000:.1f} mm along the flange axis, tip {np.hypot(t[0], t[1]) * 1000:.2f} mm "
               f"off it (x {t[0] * 1000:+.2f}, y {t[1] * 1000:+.2f} mm). Tip off the point: RMS "
               f"{np.sqrt(np.mean(res ** 2)) * 1000:.2f} mm, max {res.max() * 1000:.2f} mm over {n} poses, "
               f"{tcp_pivot.orientation_spread_deg(R):.0f}° apart.")
    st.caption("Per pose (mm from the point): " + ", ".join(f"{i + 1}: {e * 1000:.2f}" for i, e in enumerate(res)))
    for w in tcp_pivot.warnings(r, R):
        st.warning(w)
    st.button("Save as pen length", on_click=_tcp_save, type="primary")


# ---------------------------------------------------------------- board
def _calibrate_board() -> None:
    ss = st.session_state
    try:
        cal = calibration.run_on_robot(lambda: MONITOR.raw, _real_frame, ss.marker_mm,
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
