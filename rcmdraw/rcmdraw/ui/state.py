"""Session state shared by the pages: setup, calibrations (or the demo setup), drawing, plan, runners, messages."""
from __future__ import annotations

import logging

import streamlit as st

from .. import config
from . import cal_store
from ..robot.playback import PlaybackRunner
from ..robot.process import ProcessRunner
from ..robot.rcm_plans import RcmSettings

ROBOT = ProcessRunner()                  # one robot: one runner for the whole app (all browser tabs)

# Widget values that must survive a mode switch: Streamlit drops the state of a keyed widget in a run that does not
# draw it, so these are assigned to themselves at the start of every run (keep_widget_values).
PERSIST = ("svg_choice", "diameter_mm", "dx_mm", "dy_mm", "force_n", "speed_mm_s", "lift_mm", "sim_speed",
           "dry_run", "dry_gap_mm", "control", "force_along", "depth_mm", "depth_right", "depth_up", "live_cam", "cam_fps", "camera_source", "he_cx", "he_cy", "he_sq", "he_mk", "he_dict",
           "he_legacy", "marker_mm", "touch_inset_mm", "touch_f_stop", "robot_ip", "log_level", "log_filter",
           "log_follow")


def init() -> None:
    ss = st.session_state
    if "setup" not in ss:
        ss.setup = config.load_setup()
    if "board" not in ss:
        reload_calibrations()
    ss.setdefault("robot_ip", "172.16.0.2")
    ss.setdefault("touch_inset_mm", 60.0)     # touching the board automatically: 60 mm from the markers' inner corners
    ss.setdefault("touch_f_stop", 3.0)        #   ... every descent stops at 3 N
    ss.setdefault("touch_plate_off", False)
    ss.setdefault("marker_mm", 47.7)          # the 4 board markers (DICT_4X4, ids 0-3), measured 14 Dec: 47.7 mm
    ss.setdefault("camera_source", "auto")
    ss.setdefault("runner", PlaybackRunner())
    ss.setdefault("drawing", None)           # SvgDrawing
    ss.setdefault("drawing_name", "")
    ss.setdefault("planned", None)           # (key, strokes, plan, summary, uvl)
    ss.setdefault("he_views", [])            # hand-eye views
    ss.setdefault("he_result", None)
    ss.setdefault("cal_manual", {})          # calibrations loaded by hand, this session only (cal_store)


def keep_widget_values() -> None:
    ss = st.session_state
    for k in PERSIST:
        if k in ss:
            ss[k] = ss[k]


def reload_calibrations() -> None:
    ss = st.session_state
    ss.board, ss.board_error, ss.hole, ss.hole_error = None, None, None, None
    ss._sim_setup = None
    try:
        ss.board = config.load_board()
        _log.info("board calibration: %s", ss.board.source if ss.board else "none (demo board)")
    except Exception as exc:                  # a broken file must not stop the app
        ss.board_error = f"{type(exc).__name__}: {exc}"
        _log.error("board calibration could not be read", exc_info=exc)
    try:
        ss.hole = config.load_hole(ss.setup, board=ss.board)
        _log.info("hole calibration: %s", f"centre {ss.hole.centre.round(4).tolist()} m ({ss.hole.source})"
                  if ss.hole else "none (demo hole)")
    except Exception as exc:
        ss.hole_error = f"{type(exc).__name__}: {exc}"
        _log.error("hole calibration could not be read", exc_info=exc)
    try:
        cal_store.apply_manual_board_hole()              # a board / hole loaded by hand for this session
    except Exception as exc:
        ss.hole_error = f"loaded by hand, not usable: {exc}"
        _log.error("calibration loaded by hand could not be applied", exc_info=exc)


def active():
    """(board, hole, demo): the calibrations, or the demo setup if the board or the hole is not calibrated."""
    ss = st.session_state
    if config.is_sim(ss.get("robot_ip")):                # robot IP "sim": the sim's board and hole
        if ss.get("_sim_setup") is None:
            ss._sim_setup = (config.sim_board(), config.sim_hole(ss.setup))
        return ss._sim_setup[0], ss._sim_setup[1], False
    if ss.board is not None and ss.hole is not None:
        return ss.board, ss.hole, False
    board = ss.board or config.demo_board()
    return board, config.demo_hole(board, ss.setup), True


def pen_fields() -> dict:
    """The hole and the pen for a home / pull-out job ({} if the pen length is not measured: then not checked)."""
    from ..robot.jobs import pen_fields as fields
    ss = st.session_state
    L = config.pen_length(ss.setup, ss.get("robot_ip", ""))
    if L is None:
        return {}
    board, hole, _ = active()
    return fields(board, hole, L, config.pen_tip_xy(ss.setup, ss.get("robot_ip", "")))


def geometry():
    board, hole, demo = active()
    return board, config.geometry(board, hole), demo


_log = logging.getLogger("rcmdraw.ui")


def flash(kind: str, text: str, exc: BaseException | None = None) -> None:
    """A message shown at the top of the next run (survives st.rerun), also in the log (with the traceback of
    `exc`, if given)."""
    st.session_state.flash = [kind, text, False]      # False: not shown as a toast yet
    level = {"error": logging.ERROR, "warning": logging.WARNING}.get(kind, logging.INFO)
    _log.log(level, text, exc_info=exc)


def _toast(f) -> None:
    if not f[2]:                               # a toast: seen wherever the page is scrolled to
        st.toast(f[1], icon={"success": "✅", "error": "❌", "warning": "⚠️"}.get(f[0], "ℹ️"))
        f[2] = True


def toast_pending() -> None:
    """The message as a toast now (in a fragment: its callbacks rerun only the fragment, not the page top)."""
    f = st.session_state.get("flash")
    if f:
        _toast(f)


def show_flash() -> None:
    """At the top of every run: the message (and its toast, if not shown yet)."""
    f = st.session_state.pop("flash", None)
    if f:
        getattr(st, f[0])(f[1])
        _toast(f)


def log(text: str) -> None:
    _log.info(text)


STALE_S = 2.0          # no robot data for this long while connected: shown as a problem


def robot_status() -> tuple[str, str]:
    """(text, kind) of the robot connection for the status bar; kind "ok", "off" or "err"."""
    from ..robot.pose import MONITOR
    ss = st.session_state
    if config.is_sim(ss.get("robot_ip")) and not MONITOR.running:
        return "Robot: MuJoCo sim", "ok"
    if not MONITOR.running:
        return "Robot not connected", "off"
    if MONITOR.paused:
        return "Robot: job running", "ok"
    age = MONITOR.age
    if MONITOR.pose is not None and age is not None and age < STALE_S:
        return f"Robot live ({MONITOR.ip})", "ok"
    if MONITOR.error:
        return "Robot connection lost: reconnecting", "err"
    if MONITOR.pose is not None:
        return f"Robot: no data for {age:.0f} s", "err"
    return "Robot connecting …", "off"
