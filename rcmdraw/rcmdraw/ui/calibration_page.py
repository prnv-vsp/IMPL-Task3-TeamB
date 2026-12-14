"""Calibration mode: live camera, hand-eye calibration (flange -> camera), TCP (pen tip), board calibration, hole
calibration."""
from __future__ import annotations

import time

import numpy as np
import streamlit as st

from .. import calibration, camera, config, handeye
from ..robot import tcp_pivot, touch_cal
from ..robot.pose import MONITOR
from ..vision.rectify import annotate, layout_problem
from . import cal_store, force_plot, state


def page() -> None:
    ss = st.session_state
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        _camera_view()
        _diagnosis()
    with right:
        tab_he, tab_tcp, tab_board, tab_hole = st.tabs(["Hand-eye", "TCP", "Board", "Hole"], key="cal_tab",
                                                       on_change="rerun")   # stays on the open tab after a click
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


# ---------------------------------------------------------------- diagnosis: camera vs robot
def _diagnosis() -> None:
    """Live: the board markers' distance from the image alone vs from the robot pose + hand-eye + board in use."""
    ss = st.session_state
    ss.setdefault("diag_on", False)
    with st.expander("Diagnosis: camera vs robot (which calibration is wrong?)", expanded=ss.diag_on):
        st.caption("Camera: the 4 board markers from the image alone (pixels, intrinsics, marker size). Robot: the "
                   "lens from the joint angles + hand-eye, the board from the board calibration in use. Hold the arm "
                   "still above the board and measure with a ruler: the lens's height above the board, and the "
                   "markers' spacing. Whichever side disagrees with the ruler is wrong.")
        st.toggle("Run the diagnosis", key="diag_on")
        if not ss.diag_on:
            return

        @st.fragment(run_every=1.0)
        def live():
            from ..vision import diagnose
            try:
                f = _frame()
            except camera.NotAvailable as exc:
                st.info(f"No camera: {exc}")
                return
            if f is None or f.K is None:
                st.caption("Waiting for an image with intrinsics …")
                return
            K = np.asarray(f.K, float)
            h, w = f.image.shape[:2]
            fov = np.degrees(2 * np.arctan([w / 2 / K[0, 0], h / 2 / K[1, 1]]))
            st.caption(f"{f.source}: {w} × {h} px, fx {K[0, 0]:.1f}, fy {K[1, 1]:.1f}, centre ({K[0, 2]:.1f}, "
                       f"{K[1, 2]:.1f}) px → field of view {fov[0]:.1f}° × {fov[1]:.1f}° (D435 colour: ~69° × 42°)"
                       + (" · SIMULATED camera: does not follow the robot" if camera.is_sim(f) else ""))
            centres = calibration.marker_centres_camera(f.image, f.K, f.dist, ss.marker_mm / 1000)
            if not centres:
                st.warning("No board marker (ids 0-3) fully in view.")
                return
            raw = MONITOR.raw
            T_fc = config.T_flange_camera(ss.setup)
            if raw is None or ss.board is None:
                st.caption("Camera only (robot not connected or no board calibration): " + ", ".join(
                    f"marker {i} at {np.linalg.norm(p) * 1000:.0f} mm" for i, p in sorted(centres.items())))
                return
            r = diagnose.compare(centres, calibration.camera_pose(raw, T_fc), ss.board.T_base_drawing)
            st.markdown("**1. Lens height above the board surface** (perpendicular, not along the view): compare "
                        "both with a ruler from the RGB lens down to the whiteboard (add ~3-4 mm: the optical centre "
                        "sits behind the glass). The one that disagrees with the ruler is the wrong side.")
            st.caption(f"Board in use for the robot side: {ss.board.source}")
            c = st.columns(2)
            c[0].metric("Robot + hand-eye", f"{r['lens_above_board_robot_mm']:.0f} mm",
                        help="From the joint angles, the hand-eye calibration and the board calibration in use (load "
                             "a touched plane for this: a wrong camera plane makes this number wrong too).")
            if "lens_above_board_camera_mm" in r:
                c[1].metric("Camera only", f"{r['lens_above_board_camera_mm']:.0f} mm",
                            help="Distance of the lens from the plane through the markers, from the image alone.")
            st.markdown("**2. Per marker:** lens → marker from the image (camera) vs lens → board along the same "
                        "image ray from the robot. Agree: ratio ≈ 1.00, the marker ≈ 0 mm above the board.")
            rows = [{"marker": i, "lens → marker, camera (mm)": round(m["camera_mm"]),
                     "lens → board, robot (mm)": round(m["robot_mm"]), "camera / robot": round(m["ratio"], 3),
                     "marker above the board (mm)": round(m["height_mm"], 1)} for i, m in r["markers"].items()]
            st.dataframe(rows, hide_index=True, width="stretch")
            if r["spacing_mm"]:
                st.markdown("**3. Marker spacing from the camera**, centre to centre: check one with a ruler "
                            "(camera alone; wrong here = marker size or intrinsics).")
                st.caption(", ".join(
                    f"{a}–{b}: {d:.0f} mm" for (a, b), d in r["spacing_mm"].items()))
            st.caption(f"Lens (robot) at ({', '.join(f'{v:.0f}' for v in r['lens_base_mm'])}) mm in the base "
                       f"frame; optical axis {r['optical_axis_vs_board_normal_robot_deg']:.1f}° from the board "
                       "normal (robot)" + (f", {r['optical_axis_vs_board_normal_camera_deg']:.1f}° (camera)"
                                           if "optical_axis_vs_board_normal_camera_deg" in r else "")
                       + ("" if T_fc is not None else " · ⚠ no hand-eye calibration: the old hand mount is used"))
            for v in diagnose.verdict(r):
                st.markdown(f"- {v}")
        live()


# ---------------------------------------------------------------- what is loaded; load / save by hand
def _summary(kind: str) -> str:
    ss = st.session_state
    if kind == "handeye":
        T = config.T_flange_camera(ss.setup)
        if T is None:
            return "the camera uses the old hand mount as a placeholder"
        he = ss.setup["camera"].get("hand_eye") or {}
        extra = ", ".join(str(x) for x in (f"{he['views']} views" if he.get("views") else None,
                                           f"scatter {he['spread_mm']} mm" if he.get("spread_mm") is not None else None,
                                           he.get("stamp")) if x)
        return f"lens at {np.round(T[:3, 3] * 1000, 1).tolist()} mm in the flange frame" + (f" ({extra})" if extra else "")
    if kind == "tcp":
        L = ss.setup["pen"].get("length_mm")
        if L is None:
            return "no pen length: drawing on the robot needs it"
        xy = ss.setup["pen"].get("tip_offset_mm") or [0, 0]
        return f"pen length {float(L):.1f} mm, tip {np.hypot(*xy):.2f} mm off the flange axis"
    if kind == "board":
        b = ss.board
        return "the app uses a demo board" if b is None else f"{b.width_mm:.1f} × {b.height_mm:.1f} mm"
    h = ss.hole
    return (f"the app assumes the hole {config.DEMO_HEIGHT_M * 1000:.0f} mm above the middle of the board (demo)"
            if h is None else f"centre {np.round(h.centre * 1000, 1).tolist()} mm (base), ±{h.uncertainty * 1000:.1f} mm")


def _use_upload(kind: str, save: bool) -> None:
    f = st.session_state.get(f"cal_up_{kind}")
    if f is None:
        return
    try:
        txt = f.getvalue().decode()
        if save:
            cal_store.save_on_pc(kind, txt)
            state.flash("success", f"{cal_store.KINDS[kind]} calibration from {f.name} saved on this PC: used on every "
                                   "start from now on.")
        else:
            cal_store.use_for_session(kind, f.name, txt)
            state.flash("success", f"{cal_store.KINDS[kind]} calibration from {f.name} used for this session; after "
                                   "a reload this PC's own is used again.")
    except Exception as exc:
        state.flash("error", f"Not a {cal_store.KINDS[kind].lower()} calibration: {exc}", exc)


def _back_to_pc(kind: str) -> None:
    cal_store.back_to_pc(kind)
    state.flash("success", f"{cal_store.KINDS[kind]} calibration: back to this PC's own.")


def _keep_on_pc(kind: str) -> None:
    try:
        cal_store.save_on_pc(kind, cal_store.manual(kind)["text"])
        state.flash("success", f"{cal_store.KINDS[kind]} calibration saved on this PC: used on every start from now "
                               "on.")
    except Exception as exc:
        state.flash("error", f"Could not save the {cal_store.KINDS[kind].lower()} calibration: {exc}", exc)


def _store(kind: str) -> None:
    """Which calibration is loaded and from where, its data, save it to a file, load one from a file."""
    where, loaded = cal_store.origin(kind)
    manual = cal_store.manual(kind) is not None
    msg = f"**Loaded:** {where} · {_summary(kind)}" if loaded else f"**Not calibrated:** {_summary(kind)}"
    (st.warning if manual else st.success if loaded else st.info)(msg)
    txt = cal_store.text(kind)
    with st.expander("Data · save to a file · load from a file"):
        if txt:
            st.code(txt, language="yaml")
            st.download_button("Save to a file", txt, file_name=cal_store.FILE_NAMES[kind], mime="text/yaml",
                               key=f"cal_dl_{kind}")
        else:
            st.caption("Nothing to show or save yet.")
        if manual:
            c = st.columns(2)
            c[0].button("Back to this PC's calibration", key=f"cal_back_{kind}", on_click=_back_to_pc,
                        args=(kind,), width="stretch")
            c[1].button("Save it on this PC", key=f"cal_keep_{kind}", width="stretch", on_click=_keep_on_pc,
                        args=(kind,))
        up = st.file_uploader("Load from a file (YAML)", type=["yaml", "yml"], key=f"cal_up_{kind}")
        if up is not None:
            c = st.columns(2)
            c[0].button("Use it for this session", key=f"cal_use_{kind}", on_click=_use_upload, args=(kind, False),
                        width="stretch", help="This PC's own calibration stays as it is and is used again after a "
                                              "reload.")
            c[1].button("Use it and save it on this PC", key=f"cal_save_{kind}", on_click=_use_upload,
                        args=(kind, True), type="primary", width="stretch",
                        help="Replaces this PC's calibration: used on every start from now on.")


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
    new = {}
    handeye.save(r, ss.he_views, new, config.CONFIG_DIR / "hand_eye.local.yaml", target)
    new["camera"]["charuco"] = target.as_dict()
    ss.cal_manual.pop("handeye", None)                   # the new one replaces one loaded by hand
    cal_store.save_setup_values(new)
    state.flash("success", f"Flange → camera saved ({len(ss.he_views)} views, target scatter "
                           f"{r.spread_mm:.1f} mm). Calibrate the board again with it.")


def _clear_views() -> None:
    ss = st.session_state
    ss.he_views.clear()
    ss.he_result = None


def _hand_eye() -> None:
    ss = st.session_state
    _store("handeye")
    st.markdown("Where the lens sits on the flange, with a **ChArUco board** lying still in the workspace. Guide "
                "the arm by hand to different views of it (heights, tilts, turns about the camera axis), hold it "
                f"still, **Add view**. At least {handeye.MIN_VIEWS} views, better {handeye.GOOD_VIEWS}+. Keep the "
                "pen out of the hole.")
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


def _still_pose():
    """The flange pose (R, p) averaged over ~0.6 s of monitor states, or None (flashed why: no robot, it moved)."""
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
        return None
    R, p, spread = tcp_pivot.pose_from_states(states)
    if spread * 1000 > tcp_pivot.STILL_MM:
        state.flash("warning", f"The arm moved {spread * 1000:.1f} mm while recording: hold it still, record again.")
        return None
    return R, p


def _tcp_record() -> None:
    ss = st.session_state
    pose = _still_pose()
    if pose is None:
        return
    R, p = pose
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
    new = {}
    tcp_pivot.to_setup(new, r["t"])
    ss.cal_manual.pop("tcp", None)
    cal_store.save_setup_values(new)
    state.reload_calibrations()
    state.flash("success", f"Pen length {r['t'][2] * 1000:.1f} mm saved (this PC: config/rcm_setup.local.yaml, "
                           f"loaded on every start). The drawing uses it now.")


def _tcp() -> None:
    ss = st.session_state
    ss.setdefault("tcp_poses", [])
    _store("tcp")
    st.markdown("Where the pen tip is (flange → tip), as a UR robot's TCP calibration: put the tip on **one fixed "
                "sharp point** (e.g. a board corner, a cone), guide the arm by hand so the tip stays on it, and "
                f"**Record pose** with the tool tilted different ways. At least {tcp_pivot.MIN_POSES} poses, better "
                "6-8: straight down, then tilted 20-40° towards +x, −x, +y, −y. Only reads the robot pose, never "
                "moves the arm.")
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
    _store("board")
    if ss.board is not None:
        for w in ss.board.warnings:
            st.warning(w)
    if config.T_flange_camera(ss.setup) is None:
        st.caption("⚠ Do the hand-eye calibration first: without it the board lands where the old hand mount "
                   "would put it.")
    st.number_input("Board marker size (mm)", 10.0, 200.0, key="marker_mm", step=0.1,
                    help="Edge of one of the 4 board markers (the black square incl. its black border, ids 0-3, "
                         "4x4). Measured 14 Dec: 47.7 mm. The camera gets every distance from it: 5 % off here puts "
                         "the board 5 % too far or too near.")
    st.button("Calibrate with the camera", on_click=_calibrate_board, type="primary", disabled=MONITOR.raw is None,
              help="Robot connected and still, all 4 markers fully in view.")
    _board_touch()


# ---------------------------------------------------------------- hole
def _hole() -> None:
    ss = st.session_state
    if ss.hole_error:
        st.error(f"Hole calibration could not be read: {ss.hole_error}")
    _store("hole")
    if ss.hole is not None:
        h = ss.hole
        if ss.board is not None:
            board, geom, _ = state.geometry()
            x, y = board.from_drawing(*geom.centre_uv)
            mx, my, _ = board.from_base(board.marker_middle_base())
            st.caption(f"{geom.height * 1000:.1f} mm above the board, above board point ({x:.0f}, {y:.0f}) mm · "
                       f"the middle of the 4 markers is ({mx:.0f}, {my:.0f}) mm, the hole "
                       f"{np.hypot(x - mx, y - my):.1f} mm from it")
            if h.normal is not None:
                ang = np.degrees(np.arccos(np.clip(h.normal @ geom.n_board, -1, 1)))
                st.caption(f"Plate tilted {ang:.1f}° against the board")
    st.caption("Format: hole_calibration/README.md.")
    _hole_touch()


# ---------------------------------------------------------------- board and hole by touching with the pen tip
def _pen_t():
    """Flange -> tip (m) from the TCP calibration, or None."""
    ss = st.session_state
    L = config.pen_length(ss.setup, ss.robot_ip)
    if L is None:
        return None
    x, y = config.pen_tip_xy(ss.setup, ss.robot_ip)
    return np.array([x, y, L])


def _touch_points(kind: str):
    """Record / remove / clear the touched points of `kind` ("board", "hole"); returns the tip points (N, 3) with
    the pen as calibrated now, or None (no pen length)."""
    ss = st.session_state
    key = f"touch_{kind}"
    ss.setdefault(key, [])
    t = _pen_t()

    def record():
        pose = _still_pose()
        if pose is None:
            return
        if t is not None and ss[key]:
            x = touch_cal.tips([pose], t)[0]
            near = np.linalg.norm(touch_cal.tips(ss[key], t) - x, axis=1).min()
            if near < 0.002:
                state.flash("warning", f"Point {len(ss[key]) + 1} recorded, but only {near * 1000:.1f} mm from an "
                                       "earlier one: is the tip on a new point?")
        ss[key].append(pose)

    def remove(i):
        ss[key].pop(i)

    c = st.columns(3)
    c[0].button("Record point", key=f"{key}_rec", on_click=record, type="primary", width="stretch",
                disabled=MONITOR.raw is None or t is None,
                help="Tip on the point, let go, hold still: averages ~0.6 s of poses. Any tilt of the pen is fine.")
    c[1].button("Remove last", key=f"{key}_undo", on_click=lambda: ss[key].pop(), width="stretch",
                disabled=not ss[key])
    c[2].button("Clear", key=f"{key}_clear", on_click=lambda: ss[key].clear(), width="stretch", disabled=not ss[key])
    if t is None:
        st.caption("Needs the pen length: do the TCP calibration first.")
        return None
    P = touch_cal.tips(ss[key], t)
    for i, x in enumerate(P):
        r = st.columns([5, 1], vertical_alignment="center")
        r[0].caption(f"{i + 1}: tip at ({x[0] * 1000:.1f}, {x[1] * 1000:.1f}, {x[2] * 1000:.1f}) mm")
        r[1].button("✕", key=f"{key}_rm_{i}", on_click=remove, args=(i,), help="Remove this point")
    return P


def _board_text() -> str | None:
    return cal_store.text("board")


def _board_touch() -> None:
    ss = st.session_state
    st.divider()
    st.markdown("**Correct the plane by touching it with the pen**")
    st.caption("The camera finds the markers well in the plane but gets the board's height and tilt wrong by mm and "
               "degrees. The plane through points the pen tip touched replaces the camera's; the markers' positions "
               "in the plane stay. Kept over a new camera calibration. Valid for this pen length.")
    if ss.board is None or _board_text() is None:
        st.caption("Needs a board calibration (with the camera, or loaded) first.")
        return
    if ss.get("board_touch_saved"):
        st.success(ss.board_touch_saved)
    _board_touch_auto()
    st.markdown("*By hand*")
    st.caption("Guide the arm by hand, put the pen tip on the board at "
               f"{touch_cal.MIN_PLANE_POINTS}+ points spread over the drawing area (4-5 points ~100 mm apart around "
               "the point below the hole), Record point at each. Only reads the robot pose.")
    P = _touch_points("board")
    if P is None or len(P) < touch_cal.MIN_PLANE_POINTS:
        if P is not None and len(P):
            st.caption(f"{touch_cal.MIN_PLANE_POINTS - len(P)} more point(s) to fit the plane.")
        return
    f = touch_cal.fit_plane(P)
    tilt = np.degrees(np.arccos(np.clip(f["n"][2], -1, 1)))
    now = np.asarray(ss.board.T_base_drawing, float)
    ang = np.degrees(np.arccos(np.clip(abs(now[:3, 2] @ f["n"]), -1, 1)))
    h = [ss.board.from_base(x)[2] * 1000 for x in P]
    st.success(f"Plane through {len(P)} points: {tilt:.2f}° from horizontal, points off it ≤ "
               f"{np.abs(f['residuals']).max() * 1000:.2f} mm. Against the board in use: {ang:.2f}° tilted, the "
               f"points {np.mean(h):+.1f} mm above it (from {min(h):+.1f} to {max(h):+.1f} mm).")
    for w in touch_cal.plane_warnings(f, P):
        st.warning(w)
    st.button("Save the touched plane", key="touch_board_save", on_click=_board_touch_save, type="primary",
              help="Writes this PC's board calibration (config/board_calibration.local.yaml, the old one kept as "
                   ".bak); the drawing uses it at once.")


TOUCH_JOB = "Touch the board"


def _camera_board_frame():
    """The board frame from the camera calibration (4x4): the rough positions for touching automatically."""
    import yaml
    d = yaml.safe_load(_board_text())
    return np.asarray(d.get("T_base_drawing_camera") or d["T_base_drawing"], float)


def _touch_auto_start() -> None:
    from ..robot.jobs import touch_board_job
    ss = st.session_state
    try:
        t = _pen_t()
        job = touch_board_job(_camera_board_frame(), ss.board.width_mm, ss.board.height_mm, ss.touch_inset_mm,
                              float(t[2]), (float(t[0]), float(t[1])), f_stop=ss.touch_f_stop,
                              marker_mm=ss.marker_mm)
        job["robot_ip"] = ss.robot_ip
        state.ROBOT.start(job, name=TOUCH_JOB)
        ss.touch_plate_off = False                   # confirm again for the next run
    except Exception as exc:
        state.flash("error", f"Could not start touching: {exc}", exc)


def _board_touch_auto() -> None:
    from ..robot.touch import corner_targets
    ss = st.session_state
    st.markdown("*Automatically: the 4 corners*")
    st.caption("The robot moves the pen above 4 points near the markers (from the camera calibration), turns it to "
               "point into the board, lowers it slowly (2 mm/s, position control) and stops at the same force at "
               "every point; the contact is where the force starts to rise. The arm moves freely 50 mm above the "
               "board: the hole plate must be off. Start with the pen tip at least 50 mm above the board (e.g. Go "
               "to home).")
    c = st.columns(2)
    c[0].number_input("From the markers' inner corners, diagonally (mm)", 0.0, 200.0, key="touch_inset_mm",
                      step=5.0, help="Each point this far from the inner corner of a marker (its corner towards the "
                                     "middle of the board; marker size as set above) along the diagonal towards the "
                                     "middle.")
    c[1].number_input("Stop force (N)", 1.0, 8.0, key="touch_f_stop", step=0.5,
                      help="Every descent stops this far above the force in the air, so all points are measured "
                           "alike. The contact itself is extrapolated back to 0 N.")
    try:
        pts = corner_targets(ss.board, ss.touch_inset_mm, ss.marker_mm)
        st.caption("Points (board mm): " + ", ".join(f"{n} ({x:.0f}, {y:.0f})" for n, (x, y) in pts))
    except ValueError as exc:
        st.warning(str(exc))
        pts = None
    st.checkbox("The hole plate is off: the arm may move freely above the board", key="touch_plate_off")
    sim = config.is_sim(ss.robot_ip)
    why = ("Not on the MuJoCo sim (its hole plate is in place)." if sim
           else "Connect the robot first (Robot mode)." if MONITOR.raw is None
           else "Needs the pen length: do the TCP calibration first." if _pen_t() is None
           else None)
    if why:
        st.caption(why)
    running = state.ROBOT.status().running
    st.button("Touch the 4 corners", key="touch_auto_go", on_click=_touch_auto_start, type="primary",
              disabled=bool(why) or pts is None or not ss.touch_plate_off or running,
              help="Starts the robot. Stop: the button below while it runs.")
    _touch_auto_status()


@st.fragment(run_every=0.5)
def _touch_auto_status() -> None:
    ss = st.session_state
    state.toast_pending()                        # "Save the touched plane" below reruns only this fragment
    if state.ROBOT.name != TOUCH_JOB:
        return
    s = state.ROBOT.status()
    if s.running:
        st.progress(min(max(s.progress, 0.0), 1.0), text=s.message or "touching")
        st.button("Stop", key="touch_auto_stop", on_click=state.ROBOT.stop, type="primary")
        force_plot.show(s, "Force along the board normal (N)")
        return
    force_plot.show(s, "Force along the board normal (N)")      # the last seconds, after the run too
    if s.state in ("idle", "running"):
        return
    touch = s.touch
    (st.success if s.state == "done" else st.error)(f"Touching: {s.message}")
    if not touch:
        return
    rows = [{"point": n, "contact vs the camera's plane (mm)": None if h is None else round(h, 2),
             "force up to (N)": round(f, 1)}
            for n, h, f in zip(touch["names"], touch["heights_mm"], touch["forces_max"])]
    st.dataframe(rows, hide_index=True)
    P = np.array([c for c in touch["contacts"] if c is not None], float)
    if len(P) < touch_cal.MIN_PLANE_POINTS:
        return
    f = touch_cal.fit_plane(P)
    cam = _camera_board_frame()[:3, 2]
    ang = np.degrees(np.arccos(np.clip(abs(cam @ f["n"]), -1, 1)))
    st.info(f"Plane through {len(P)} contacts: {ang:.2f}° against the camera's plane, contacts off the plane ≤ "
            f"{np.abs(f['residuals']).max() * 1000:.2f} mm.")
    for w in touch_cal.plane_warnings(f, P):
        st.warning(w)
    st.button("Save the touched plane", key="touch_auto_save", on_click=_touch_auto_save, args=(P, touch),
              type="primary", help="Writes this PC's board calibration (the old one kept as .bak); the drawing uses "
                                   "it at once.")


def _touch_auto_save(P, touch) -> None:
    import yaml
    try:
        t = _pen_t()
        new = touch_cal.board_with_touched_plane(
            yaml.safe_load(_board_text()), P, t,
            method=f"pen tip touched automatically at {len(P)} points {touch['inset_mm']:g} mm from the markers' "
                   "inner corners "
                   f"(position control, stop at {touch['f_stop']:g} N, contact = start of the force rise)")
        cal_store.save_on_pc("board", yaml.safe_dump(new, sort_keys=False))
        _touch_saved(new, "automatically")
        state.flash("success", f"Touched plane saved ({len(P)} points, {new['touch']['angle_to_camera_plane_deg']:.2f}° "
                               "against the camera's plane). The drawing uses it now.")
    except Exception as exc:
        state.flash("error", f"Could not save the touched plane: {exc}", exc)


def _touch_saved(new: dict, how: str) -> None:
    """The confirmation that stays in the Board tab."""
    tc = new["touch"]
    st.session_state.board_touch_saved = (
        f"✅ Saved {tc['stamp'][11:19]}: the plane touched {how} at {len(tc['points_base_m'])} points, "
        f"{tc['angle_to_camera_plane_deg']:.2f}° and {tc['camera_plane_offset_mm']:+.1f} mm against the camera's "
        f"plane, in {calibration.CONFIG.name}. The drawing uses it now.")


def _board_touch_save() -> None:
    import yaml
    ss = st.session_state
    try:
        new = touch_cal.board_with_touched_plane(yaml.safe_load(_board_text()), touch_cal.tips(ss.touch_board,
                                                 _pen_t()), _pen_t())
        cal_store.save_on_pc("board", yaml.safe_dump(new, sort_keys=False))
        _touch_saved(new, "by hand")
        ss.touch_board = []
        state.flash("success", f"Touched plane saved ({len(new['touch']['points_base_m'])} points, "
                               f"{new['touch']['angle_to_camera_plane_deg']:.2f}° against the camera's plane). The "
                               "drawing uses it now.")
    except Exception as exc:
        state.flash("error", f"Could not save the touched plane: {exc}", exc)


def _hole_touch() -> None:
    ss = st.session_state
    hole_cfg = ss.setup.get("hole", {})
    st.divider()
    st.markdown("**Measure the hole by touching its edge with the pen**")
    st.caption("Guide the pen tip onto the hole's top edge at 3+ points spread around it (~120° apart; 4-6 is "
               "better), Record point at each. The circle through them gives the hole centre; it is moved down to "
               "the narrowest section (our plate: the bottom face, one plate thickness down). Only reads the robot "
               "pose. A round tip on the edge reads the circle a little small; the centre is not affected.")
    P = _touch_points("hole")
    ss.setdefault("touch_hole_depth", float(hole_cfg.get("plate_thickness_mm") or 5.0))
    ss.setdefault("touch_hole_board_normal", True)
    ss.setdefault("touch_hole_rim", False)
    ss.setdefault("touch_hole_diameter", float(hole_cfg.get("diameter_mm") or 21.0))
    c = st.columns(2)
    c[0].number_input("Down to the narrowest section (mm)", 0.0, 50.0, key="touch_hole_depth", step=0.5,
                      help="From the touched edge along the plate normal. Top edge of our plate: its thickness.")
    c[1].checkbox("Plate parallel to the board", key="touch_hole_board_normal", disabled=ss.board is None,
                  help="Use the board's normal as the plate's: for a small hole more accurate than the circle's "
                       "own (0.5 mm of placement error tilts it by degrees).")
    c = st.columns(2)
    c[0].checkbox("I touched a bigger rim, not the hole", key="touch_hole_rim",
                  help="E.g. the top of the tripod table around the hole: then give the hole's own diameter.")
    if ss.touch_hole_rim:
        c[1].number_input("Hole diameter (mm)", 5.0, 100.0, key="touch_hole_diameter", step=0.5)
    if P is None or len(P) < 3:
        if P is not None and len(P):
            st.caption(f"{3 - len(P)} more point(s) to fit the circle.")
        return
    try:
        h, f, warns = _hole_fit(P)
    except Exception as exc:
        st.error(f"No circle through these points: {exc}")
        return
    msg = (f"Circle through {len(P)} points: Ø {2 * f['radius'] * 1000:.1f} mm"
           + (f", RMS {np.sqrt(np.mean(f['residuals'] ** 2)) * 1000:.2f} mm off it" if len(P) > 3 else "")
           + f"; centre ±{h['uncertainty_mm']:.2f} mm (the planner keeps that much more room in the hole"
           + ("; 4+ points tell how exact it is" if len(P) <= 3 else "") + ")")
    if ss.board is not None:
        x, y, z = ss.board.from_base(np.asarray(h["centre_base_m"]))
        mx, my, _ = ss.board.from_base(ss.board.marker_middle_base())
        msg += (f". Hole centre {z * 1000:.1f} mm above the board, over board point ({x:.0f}, {y:.0f}) mm, "
                f"{x - mx:+.1f} mm right / {my - y:+.1f} mm up from the middle of the 4 markers")
    if ss.hole is not None:
        msg += f"; {np.linalg.norm(np.asarray(h['centre_base_m']) - ss.hole.centre) * 1000:.1f} mm from the hole in use"
    st.success(msg + ".")
    for w in warns:
        st.warning(w)
    st.button("Save as the hole", key="touch_hole_save", on_click=_hole_touch_save, type="primary",
              help="Writes this PC's hole calibration (config/hole_calibration.local.yaml, the old one kept); the "
                   "drawing uses it at once.")


def _hole_fit(P):
    ss = st.session_state
    n = None
    if ss.touch_hole_board_normal and ss.board is not None:
        n = np.asarray(ss.board.T_base_drawing, float)[:3, 2]
        n = n if n[2] >= 0 else -n
    return touch_cal.hole_from_points(P, ss.touch_hole_depth / 1000, n,
                                      ss.touch_hole_diameter if ss.touch_hole_rim else None)


def _hole_touch_save() -> None:
    import yaml
    ss = st.session_state
    try:
        h, _, _ = _hole_fit(touch_cal.tips(ss.touch_hole, _pen_t()))
        cal_store.save_on_pc("hole", yaml.safe_dump(h, sort_keys=False))
        ss.touch_hole = []
        state.flash("success", "Hole saved from the touched edge. The drawing uses it now.")
    except Exception as exc:
        state.flash("error", f"Could not save the hole: {exc}", exc)
