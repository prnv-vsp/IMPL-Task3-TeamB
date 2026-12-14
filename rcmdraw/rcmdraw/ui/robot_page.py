"""Robot mode: connection and live pose, home pose (show, take the current pose, go there), the real-time setup of
this PC (check it, run a setup script), dimensions."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import streamlit as st

from .. import camera, config
from ..robot import home, jobs, rt_setup
from ..robot.pose import MONITOR, RETRY_S
from ..robot.rcm import Hole
from . import state


def page() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        _connection()
        _home()
        _realtime()
    with right:
        _dimensions()
        _camera()


# ---------------------------------------------------------------- camera
def _camera() -> None:
    st.subheader("Camera")
    st.selectbox("Camera", list(camera.SOURCES), key="camera_source", format_func=camera.SOURCES.get,
                 help="Auto uses the D435 when it is plugged in and free, else the simulated camera (it shows the "
                      "ChArUco board; calibrations from it are refused). Plugging the D435 in switches over by itself.")


# ---------------------------------------------------------------- connection
def _connect() -> None:
    ss = st.session_state
    try:
        import pylibfranka  # noqa: F401
    except ImportError:
        state.flash("error", "pylibfranka is not installed (requirements-robot.txt, lab PC).")
        return
    MONITOR.start(ss.robot_ip)
    state.log(f"Connecting to {ss.robot_ip}")


def _connection() -> None:
    ss = st.session_state
    st.subheader("Connection")
    busy = state.ROBOT.status().running
    c = st.columns([2, 1, 1], vertical_alignment="bottom")
    c[0].text_input("Robot IP", key="robot_ip", help='"sim": the robot jobs run on the MuJoCo sim (simulation/), '
                                                      "with the sim's board, hole and pen length.")
    sim = config.is_sim(ss.robot_ip)
    c[1].button("Connect", on_click=_connect, type="primary", width="stretch",
                disabled=busy or MONITOR.running or sim)
    c[2].button("Disconnect", on_click=MONITOR.stop, width="stretch", disabled=not MONITOR.running)
    if sim:
        st.info("MuJoCo sim: Go to home and Draw run on the sim, a viewer window opens while a job runs. Board, hole "
                f"and pen length ({config.SIM_PEN_LENGTH * 1000:.0f} mm) are the sim's (simulation/calib). The live "
                "pose is not shown.")
        return
    st.caption("Desk: FCI on, brakes open. Connect only reads the pose; it never moves the robot.")

    @st.fragment(run_every=0.5 if MONITOR.running else None)
    def pose():
        p = MONITOR.pose
        if p is None:
            if MONITOR.paused:
                st.info("A robot job is running: it has the robot now (one FCI client at a time). The live pose "
                        "comes back by itself when the job ends.")
            elif MONITOR.running and MONITOR.error:
                st.warning(f"Connection lost, reconnecting every {RETRY_S:.0f} s (Desk: FCI on? network?): "
                           f"{MONITOR.error}")
            else:
                st.caption("Connecting …" if MONITOR.running else "Not connected.")
            return
        with st.container(border=True):
            c = st.columns(3)
            c[0].metric("Mode", p.mode)
            c[1].metric("Pen from straight down", f"{p.tool_down_deg:.1f}°")
            c[2].metric("External force", f"{np.linalg.norm(p.f_ext):.1f} N")
            st.caption("Joints: " + ", ".join(f"{v:.1f}°" for v in p.q_deg))
            st.caption("EE (as set in Desk): " + ", ".join(f"{v * 1000:.1f}" for v in p.position) + " mm")
            if p.errors:
                st.warning(p.errors)
    pose()


# ---------------------------------------------------------------- home
def _take_home() -> None:
    try:
        home.save(MONITOR.pose.q_deg, "taken from the robot")
        state.flash("success", "Home pose saved (config/robot_home.local.json, this PC).")
    except ValueError as exc:
        state.flash("error", str(exc))


def _go_home() -> None:
    ss = st.session_state
    try:
        state.ROBOT.start({"kind": "home", "robot_ip": ss.robot_ip, **state.pen_fields()}, name="Go to home")
        state.log("Go to home")
    except Exception as exc:
        state.flash("error", f"Could not start: {exc}", exc)


def _pull_out() -> None:
    ss = st.session_state
    try:
        fields = state.pen_fields()
        if not fields:
            raise ValueError("the pen length is not measured (Calibration -> TCP)")
        state.ROBOT.start({"kind": "pull_out", "robot_ip": ss.robot_ip, **fields}, name="Pull out of the hole")
        state.log("Pull out of the hole")
    except Exception as exc:
        state.flash("error", f"Could not start: {exc}", exc)


def _home() -> None:
    st.subheader("Home pose")
    data = home.load()
    st.markdown(f"`{', '.join(f'{v:.1f}' for v in data['q_deg'])}` °")
    st.caption(f"{data.get('source', '')}" + (f" · {data['stamp']}" if data.get("stamp") else "")
               + " · The camera should see all 4 markers from here, and the pen be out of the hole.")
    runner = state.ROBOT
    busy = runner.status().running
    c = st.columns(4)
    c[0].button("Go to home", on_click=_go_home, type="primary", width="stretch", disabled=busy,
                help="Slow joint move with the robot's own controller. Stop brakes smoothly. Refuses while the pen "
                     "is in the hole (it would drag the tube through the plate): Pull out of the hole first.")
    c[1].button("Pull out of the hole", on_click=_pull_out, width="stretch", disabled=busy,
                help="After a stop or a reflex with the pen in the hole: slowly up along the pen (it passes the hole "
                     f"centre) until the tip is {jobs.PULL_OUT_ABOVE * 1000:.0f} mm above the plate. Stops above "
                     f"{jobs.PULL_OUT_FORCE_N:g} N.")
    c[2].button("Stop", on_click=runner.stop, width="stretch", disabled=not busy)
    c[3].button("Use the current pose", on_click=_take_home, width="stretch", disabled=MONITOR.pose is None,
                help="Guide the arm there by hand (Desk), connect, then take the pose.")
    with st.expander("Type the home pose"):
        text = st.text_input("7 joint angles (degrees)", ", ".join(f"{v:.1f}" for v in data["q_deg"]))
        if st.button("Save the typed pose"):
            try:
                home.save(home.parse(text), "typed in the UI")
                state.flash("success", "Home pose saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    @st.fragment(run_every=0.3 if busy else None)
    def progress():
        s = runner.status()
        if s.state == "idle":
            return
        st.progress(min(max(s.progress, 0.0), 1.0), text=f"{runner.name} · {s.state} · {s.message}")
        if s.state == "error":
            st.error(s.message)
        if s.log:
            with st.expander("Robot log (also in the log below)", expanded=s.state == "error"):
                st.code("\n".join(s.log[-40:]), language=None)
        if busy and not s.running:
            st.rerun()
    progress()


# ---------------------------------------------------------------- real-time setup of this PC
OTHER = "Another script (path) …"


def _run_script() -> None:
    ss = st.session_state
    path = Path(ss.rt_script_path if ss.rt_script == OTHER else ss.rt_script).expanduser()
    if not path.is_file():
        state.flash("error", f"No script at {path}.")
        return
    try:
        rt_setup.RUN.start(path, ss.rt_script_args.split())
        state.log(f"Real-time setup: running {path} {ss.rt_script_args} as root (pkexec)")
    except RuntimeError as exc:
        state.flash("error", str(exc))


def _tune(undo: bool = False) -> None:
    ss = st.session_state
    from ..robot import system
    core = system.pick_core()
    args = ["--undo"] if undo else [str(ss.robot_ip).strip(), str(os.getpid()), str(core if core is not None else 2)]
    try:
        rt_setup.RUN.start(rt_setup.TUNE, args)
        state.log(f"Real-time setup: tune_realtime.sh {' '.join(args)} as root (pkexec)")
    except RuntimeError as exc:
        state.flash("error", str(exc))


def _comm_test() -> None:
    ss = st.session_state
    try:
        state.ROBOT.start({"kind": "comm_test", "robot_ip": str(ss.robot_ip).strip()}, name="Communication test")
        state.log("Communication test")
    except Exception as exc:
        state.flash("error", f"Could not start: {exc}", exc)


def _loop_bench() -> None:
    try:
        state.ROBOT.start({"kind": "loop_bench", "robot_ip": "none"}, name="Loop benchmark")
        state.log("Loop benchmark")
    except Exception as exc:
        state.flash("error", f"Could not start: {exc}", exc)


def _realtime() -> None:
    ss = st.session_state
    st.subheader("Real-time setup of this PC")
    sim = config.is_sim(ss.robot_ip)
    items = rt_setup.check(robot_ip=None if sim else str(ss.robot_ip).strip())
    bad = rt_setup.missing(items)
    st.caption("What the 1 kHz loop needs: a real-time kernel, real-time priority, memory locked, the CPU at full "
               "speed and never asleep, the network card handing over every packet at once. Lost packets (the "
               "robot log's 'success' below 1) come from here. Most of it resets at reboot: tune once per session, "
               "with the robot idle (the network link may drop for a moment).")
    busy = rt_setup.RUN.running or state.ROBOT.status().running
    c = st.columns(2)
    c[0].button("Tune this PC (this session)", on_click=_tune, type="primary", width="stretch", disabled=busy,
                help="tune_realtime.sh as root (the system's password dialog): governor performance, no CPU sleep "
                     "states, the robot's network card (rx-usecs 0, EEE off), memlock / rtprio for this app, then a "
                     "1 kHz ping test. Saves the values from before.")
    c[1].button("Undo the tuning", on_click=_tune, kwargs={"undo": True}, width="stretch", disabled=busy,
                help="tune_realtime.sh --undo: the governor, sleep states and network card as before the first "
                     "tuning of this boot. The app's limits stay until it is restarted.")
    c = st.columns(2)
    c[1].button("Loop benchmark (no robot)", on_click=_loop_bench, width="stretch", disabled=busy,
                help="Our drawing loop against a simulated arm, in the robot process on the robot core: our computing "
                     "time per tick on this PC (it must stay well under 1 ms). The robot is not used.")
    c[0].button("Communication test (5 s, the robot holds still)", on_click=_comm_test, width="stretch",
              disabled=busy or sim,
              help="The same session as drawing, but the loop only sends back the pose the robot has: the robot "
                   "does not move. Success rate low here: the PC or the network; fine here but not while drawing: "
                   "the drawing loop's own work. The result shows under Home pose (robot log).")
    with st.expander("All needed settings applied" if not bad else f"{len(bad)} needed settings not applied",
                     expanded=bool(bad)):
        def rows(opt):
            return [{"": "✅" if i.ok else "❌" if i.ok is False else "–", "Item": i.name, "Now": i.value,
                     "To fix": i.hint} for i in items if i.optional == opt]
        st.dataframe(rows(False), hide_index=True, width="stretch")
        st.caption("Optional, permanent (setup_realtime.sh, then reboot): a core of its own for the robot process.")
        st.dataframe(rows(True), hide_index=True, width="stretch")
        st.button("Check again", key="rt_check_again")

    with st.expander("Run another setup script (root rights)",
                     expanded=rt_setup.RUN.running or bool(rt_setup.RUN.lines)):
        names = [str(p) for p in rt_setup.scripts()]
        ss.setdefault("rt_script", names[0] if names else OTHER)
        ss.setdefault("rt_script_args", "")
        ss.setdefault("rt_script_path", "")
        st.selectbox("Script", names + [OTHER], key="rt_script",
                     format_func=lambda v: v if v == OTHER else Path(v).name,
                     help="Scripts next to the app (rcmdraw/*.sh); a colleague's: copy it there or give its path.")
        if ss.rt_script == OTHER:
            st.text_input("Path of the script", key="rt_script_path", placeholder="/home/…/setup.sh")
        st.text_input("Arguments", key="rt_script_args", placeholder="e.g. 2 (the robot core, setup_realtime.sh)")
        path = Path(ss.rt_script_path if ss.rt_script == OTHER else ss.rt_script).expanduser()
        if path.is_file():
            with st.expander(f"What runs as root: {path.name}"):
                st.code(path.read_text(errors="replace"), language="bash")
        st.button("Run as root", on_click=_run_script, type="primary", disabled=rt_setup.RUN.running,
                  help="The system's password dialog asks (pkexec); this app never sees the password. Most "
                       "settings need a reboot afterwards (the checks above show what is active).")

    @st.fragment(run_every=0.5 if rt_setup.RUN.running else None)
    def output():
        run = rt_setup.RUN
        if not run.script:
            return
        if run.running:
            st.info(f"Running {Path(run.script).name} … (password dialog open?)")
        elif run.code == 0:
            st.success(f"{Path(run.script).name}: done. Reboot if it says so; then check again.")
        else:
            st.error(f"{Path(run.script).name}: ended with exit code {run.code}.")
        if run.lines:
            st.code("\n".join(run.lines[-60:]), language=None)
        if not run.running and ss.get("rt_was_running"):
            ss.rt_was_running = False
            st.rerun()                                     # the checks above: fresh
        ss.rt_was_running = run.running
    output()


# ---------------------------------------------------------------- dimensions
def _num(label, value, lo, hi, step, help=None):
    """number_input that allows an empty value (None = not measured)."""
    return st.number_input(label, lo, hi, None if value is None else float(value), step, help=help,
                           placeholder="not measured")


def _dimensions() -> None:
    ss = st.session_state
    s = ss.setup
    st.subheader("Dimensions")
    with st.form("dimensions", border=True):
        c1, c2 = st.columns(2)
        default = c1.number_input("Drawing circle, default (mm)", 20.0, 300.0,
                                  float(s["draw_circle"]["default_mm"]), 5.0)
        maximum = c2.number_input("Drawing circle, max (mm)", 20.0, 300.0, float(s["draw_circle"]["max_mm"]), 5.0)
        with c1:
            diameter = st.number_input("Hole diameter (mm)", 5.0, 50.0, float(s["hole"].get("diameter_mm", 21.0)), 0.5)
            thickness = _num("Plate thickness (mm)", s["hole"].get("plate_thickness_mm"), 0.0, 30.0, 0.5)
            fillet = st.number_input("Hole top edge rounding (mm)", 0.0, 30.0, float(s["hole"].get("fillet_mm") or 0.0),
                                     0.5, help="0: straight hole, centre mid-plate. > 0: funnel, narrowest at the "
                                               "bottom face, the centre there (our printed plate: R5).")
            length = _num("Pen length, flange → tip (mm)", s["pen"].get("length_mm"), 50.0, 600.0, 1.0,
                          help="From the TCP calibration (Calibration → TCP), or typed in.")
        with c2:
            clearance = st.number_input("Keep from the hole edge (mm)", 0.0, 10.0,
                                        float(s["hole"].get("min_clearance_mm", 0.1)), 0.05)
            shaft = _num("Shaft diameter at the hole (mm)", s["pen"].get("shaft_diameter_mm"), 1.0, 40.0, 0.5)
            flange = st.number_input("Flange above the plate (mm)", 0.0, 200.0,
                                     float(s["pen"].get("flange_above_plate_mm", 30.0)), 5.0)
        if st.form_submit_button("Save", type="primary"):
            if default > maximum:
                st.error("The default circle must not be larger than the max.")
            else:
                from .cal_store import save_setup_values
                ss.cal_manual.pop("tcp", None)                # a typed pen length replaces one loaded by hand
                save_setup_values({"draw_circle": dict(default_mm=default, max_mm=maximum),
                                   "hole": dict(diameter_mm=diameter, plate_thickness_mm=thickness, fillet_mm=fillet,
                                                min_clearance_mm=clearance),
                                   "pen": dict(shaft_diameter_mm=shaft, length_mm=length,
                                               flange_above_plate_mm=flange)})
                state.reload_calibrations()
                state.flash("success", "Dimensions saved (config/rcm_setup.local.yaml, this PC).")
                st.rerun()
    h = state.geometry()[1].height
    if s["pen"].get("shaft_diameter_mm"):
        hole = Hole(centre=np.zeros(3), diameter=s["hole"]["diameter_mm"] / 1000,
                    thickness=(s["hole"].get("plate_thickness_mm") or 0) / 1000,
                    fillet=(s["hole"].get("fillet_mm") or 0) / 1000)
        th = hole.max_tilt(s["pen"]["shaft_diameter_mm"] / 1000, s["hole"].get("min_clearance_mm", 0.1) / 1000)
        st.caption(f"The hole allows {np.degrees(th):.1f}° tilt → a circle of at most "
                   f"{2000 * h * np.tan(th):.0f} mm at {h * 1000:.0f} mm height.")
    else:
        st.caption("Enter the shaft diameter to see how far the hole lets the pen tilt.")
    st.caption("The pen length comes from the TCP calibration (Calibration → TCP).")

