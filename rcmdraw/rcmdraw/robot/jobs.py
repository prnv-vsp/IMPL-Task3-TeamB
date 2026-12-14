"""Robot jobs, run inside the robot process (rcmdraw.robot.process). Each job gets:

    job      dict: {"kind": ..., "robot_ip": ..., ...}
    update   update(**RunStatus fields)
    log      log(text)
    stop     threading.Event, set when the user presses Stop
"""
from __future__ import annotations

import os

import numpy as np

COLLISION_TORQUE = [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0]
COLLISION_FORCE = [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]
JOINT_IMPEDANCE = [3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0]


def realtime_kernel() -> bool:
    return "PREEMPT_RT" in os.uname().version


def connect(ip: str, log):
    """pylibfranka.Robot with the collision limits set and a Reflex acknowledged. Without a real-time kernel
    (laptop) kIgnore: it runs, but the 1 kHz loop may break off; the lab PC has the real-time kernel."""
    import pylibfranka as plf
    from .pose import recover_if_needed
    rt = plf.RealtimeConfig.kEnforce if realtime_kernel() else plf.RealtimeConfig.kIgnore
    robot = plf.Robot(ip, rt)
    robot.set_collision_behavior(COLLISION_TORQUE, COLLISION_TORQUE, COLLISION_FORCE, COLLISION_FORCE)
    recover_if_needed(robot, log)
    return robot


def run_home(job: dict, update, log, stop, robot=None) -> None:
    """Joint move to the home pose (robot/home.py: this PC's, else the team's): the robot's own joint position controller, a slow
    minimum-jerk path, a smooth stop on Stop. robot: an open connection (after a draw or touch job), else connect."""
    import pylibfranka as plf
    from . import home
    from .joint_move import MinJerkPath, check, duration
    if robot is None:
        update(message="connecting to the robot (FCI)")
        robot = connect(job["robot_ip"], log)
    robot.set_joint_impedance(JOINT_IMPEDANCE)
    s0 = robot.read_once()
    why = pen_in_hole_reason(job, s0)
    if why:
        raise RuntimeError(f"Not moving home: {why}")
    if not job.get("hole") or job.get("pen_length_m") is None:
        log("home: the pen was not checked against the hole (no hole or pen length known)")
    q0 = np.asarray(s0.q, float)
    target = home.load()
    q1 = home.q_rad(target["q_deg"])
    problems = check(q0, q1, home.LIMITS_DEG)
    if problems:
        raise RuntimeError("Not moving home: " + "; ".join(problems) + ".")
    T = duration(q0, q1)
    path = MinJerkPath(q0, q1, T)
    log(f"home pose {np.round(target['q_deg'], 1).tolist()} ({target.get('source', '')}), largest joint change "
        f"{np.degrees(np.max(np.abs(q1 - q0))):.0f}°, {T:.1f} s")
    update(message="moving to the home pose")
    ctrl = robot.start_joint_position_control(plf.ControllerMode.JointImpedance)
    t, tick = 0.0, 0
    while True:
        _, period = ctrl.readOnce()
        dt = period.to_sec()
        t += dt
        tick += 1
        if stop.is_set():
            path.stop(t)
        q, finished = path.step(t, dt)
        cmd = plf.JointPositions(q.tolist())
        cmd.motion_finished = finished
        ctrl.writeOnce(cmd)
        if tick % 50 == 0:
            update(progress=path.progress,
                   message="moving to the home pose" + (" (stopping)" if path.t_stop is not None else ""))
        if finished:
            break
    done = path.progress >= 1.0
    update(state="done" if done else "stopped", progress=path.progress,
           message="at the home pose" if done else "stopped on the way home")


# ---------------------------------------------------------------- drawing
CARTESIAN_IMPEDANCE = [3000.0, 3000.0, 3000.0, 300.0, 300.0, 300.0]
TOUCH_H = 0.001               # m: the live view shows the pen on the board (red dot, drawn line) this close to the plane
TOUCH_H_FORCE = 0.005         # m: with force control also up to this far from it when pressing in a stroke
TOUCH_F = 0.3                 # N: ... with at least this force along the pen
RUN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "runs")


CONTROL_MODES = ("position", "admittance", "impedance")
ADMITTANCE_GAIN = 0.001       # m/s per N: force control along the pen on the stiff joint controller (the contact is
                              # ~5-20 N/mm there, vs ~3 N/mm through the Cartesian impedance: the default 0.004 would
                              # make the loop ring: 4 N stop on a 50 N/mm contact in the test, 0.001 holds 1 N)
ADMITTANCE_DEPTH = 0.0001     # m: planned depth into the board while drawing with "admittance": the force control
                              # only presses while the plan is below the surface; it takes the pen deeper from there


def draw_job(board, hole, strokes, rs, pen_length: float, safety=None, name: str = "drawing",
             pen_xy=(0.0, 0.0), control: str = "position", force_along: str = "pen") -> dict:
    """The JSON job for run_draw from the app's objects (BoardGeometry, Hole, [Stroke], RcmSettings, Safety).
    pen_length / pen_xy: flange -> tip in the flange frame (m), from the TCP calibration.
    control: "position" (the robot's joint impedance controller follows the poses stiffly, no force control: the
    pen goes to the planned depth), "admittance" (the same stiff controller for everything; only while the pen is on
    the board, our force control moves the pose along the pen axis to hold the set force; approach, insertion,
    tilting and moves between strokes stay pure position control) or "impedance" (Cartesian impedance + force
    control along the pen, compliant everywhere). force_along ("admittance"): "pen" (the force along the pen axis)
    or "normal" (the force along the board normal, the tip pressed straight down onto the board)."""
    from dataclasses import asdict
    if control not in CONTROL_MODES:
        raise ValueError(f"control must be one of {CONTROL_MODES}, not {control!r}")
    if force_along not in ("pen", "normal"):
        raise ValueError(f"force_along must be 'pen' or 'normal', not {force_along!r}")
    return {"kind": "draw", "name": name, "pen_length_m": float(pen_length), "control": control,
            "force_along": force_along,
            "pen_xy_m": [float(pen_xy[0]), float(pen_xy[1])],
            "board": {"width_mm": board.width_mm, "height_mm": board.height_mm, "margin_mm": board.margin_mm,
                      "T_base_drawing": np.asarray(board.T_base_drawing, float).tolist(), "source": board.source},
            "hole": {"centre": np.asarray(hole.centre, float).tolist(),
                     "normal": None if hole.normal is None else np.asarray(hole.normal, float).tolist(),
                     "diameter": hole.diameter, "thickness": hole.thickness, "fillet": hole.fillet,
                     "uncertainty": hole.uncertainty, "source": hole.source},
            "strokes": [[list(map(float, p)) for p in s.points] for s in strokes],
            "settings": asdict(rs), "safety": asdict(safety) if safety else None}


def start_check(geom, tip, above_plate: float) -> str | None:
    """Where the free approach may start from: the pen tip above the plate (it then moves upright over the hole),
    never in or below it. None: fine, else the reason."""
    h = float((np.asarray(tip, float) - geom.c) @ geom.n_plate) - geom.hole.top
    if h < min(0.010, above_plate):
        return (f"the pen tip is {h * 1000:.0f} mm above the plate top: start with the pen out of the hole, "
                "above the plate (e.g. Go to home)")
    return None


START_MISMATCH_MM = 20.0     # commanded vs measured start pose: more is not sag but a stale pose
START_MISMATCH_DEG = 5.0


def reset_ee(robot, log) -> None:
    """EE back to the nominal end effector. After an error inside a motion the robot can still be in "Move", and
    set_EE is rejected there: stop the motion first. Never raises (it ran in a finally and hid the real error)."""
    flat = np.eye(4).reshape(-1, order="F").tolist()
    try:
        robot.set_EE(flat)
        return
    except Exception:                                  # noqa: BLE001
        pass
    try:
        if hasattr(robot, "stop"):
            robot.stop()
        robot.set_EE(flat)
    except Exception as exc:                           # noqa: BLE001
        log(f"EE frame not reset ({type(exc).__name__}: {exc}); every pen job sets it again before it moves")


def ne_to_tip(state, F_T_tip) -> np.ndarray:
    """NE_T_EE for set_EE so that EE = the pen tip: set_EE is relative to the nominal end effector (NE) set in Desk
    (e.g. the Franka Hand, 103.4 mm), the TCP calibration measures from the flange. F_T_NE = F_T_EE * inv(NE_T_EE)."""
    from .pose_runner import as_T
    F_T_EE = as_T(state.F_T_EE)
    NE_T_EE = as_T(state.NE_T_EE) if hasattr(state, "NE_T_EE") else np.eye(4)
    F_T_NE = F_T_EE @ np.linalg.inv(NE_T_EE)
    return np.linalg.inv(F_T_NE) @ np.asarray(F_T_tip, float)


def timing(runlog) -> str:
    """One short line: did the PC keep the 1 kHz loop (late ticks = lost packets)?"""
    from . import system
    cores = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    cpu = system.cpu_now(next(iter(cores)) if len(cores) == 1 else None)   # throttled by heat / power limit?
    rows = list(getattr(runlog, "last", []))
    calc = sorted(r[18] * 1000 for r in rows if len(r) > 18)
    if calc:                                       # our time from readOnce to writeOnce (budget: ~0.3 ms)
        cpu += f" | our compute (last {len(calc)} ticks) median {calc[len(calc) // 2]:.2f} ms, max {calc[-1]:.2f} ms"
    after = sorted(r[20] * 1000 for r in rows if len(r) > 20 and r[20] == r[20])
    if after:                                      # status / live view / run log after writeOnce
        waiting = sum(1 for r in rows if len(r) > 19 and r[19] * 1000 < 0.05)
        cpu += (f", work after writeOnce max {after[-1]:.2f} ms, robot message already waiting in {waiting} "
                f"ticks (we were late for it)")
    late = runlog.late
    if not late:
        return f"timing: {cpu} | no late ticks (every tick within 1.5 ms)"
    return (f"TIMING: {cpu} | {len(late)} late ticks, longest {max(ms for _, ms in late):.1f} ms, last at "
            + ", ".join(f"{t:.2f} s ({ms:.1f} ms)" for t, ms in late[-4:]) + ": the PC was late (lost packets)")


def run_draw(job: dict, update, log, stop) -> None:
    """Draw strokes through the hole: insert upright, draw with force control along the pen axis, pull out.
    O_T_EE is set to the pen tip (flange -> tip from the job, whatever end effector Desk has set)."""
    import time

    import pylibfranka as plf
    from ..board import BoardGeometry
    from ..drawing.strokes import Stroke
    from .rcm import Hole, RcmGeometry
    from .rcm_plans import RcmSettings, rcm_strokes_plan
    from .rcm_runner import Safety, axial_stop, run_rcm_plan
    b, h = job["board"], job["hole"]
    board = BoardGeometry(width_mm=b["width_mm"], height_mm=b["height_mm"], margin_mm=b.get("margin_mm", 40.0),
                          T_base_drawing=np.asarray(b["T_base_drawing"], float), source=b.get("source", ""))
    normal = None if h.get("normal") is None else np.asarray(h["normal"], float)
    hole = Hole(centre=np.asarray(h["centre"], float), normal=normal,
                diameter=h["diameter"], thickness=h["thickness"], fillet=h.get("fillet", 0.0),
                uncertainty=h.get("uncertainty", 0.0), source=h.get("source", ""))
    strokes = [Stroke(points=[tuple(p) for p in pts]) for pts in job["strokes"]]
    rs = RcmSettings(**job.get("settings", {}))
    safety = Safety(**job["safety"]) if job.get("safety") else Safety(max_axial_n=axial_stop(rs.push_n))
    if job.get("control", "position") in ("position", "admittance") and not job.get("safety"):
        safety.rcm_gain = 0.0        # the stiff joint controller holds the axis; the feedback would oscillate
    L = float(job["pen_length_m"])
    dry = rs.hover > 0
    control = job.get("control", "position")
    if control not in CONTROL_MODES:
        raise ValueError(f"Unknown control {control!r} (one of {CONTROL_MODES}).")
    position = control == "position"
    stiff = control in ("position", "admittance")          # the robot's joint impedance controller
    along = job.get("force_along", "pen") if control == "admittance" else "pen"
    push = None if dry or position else rs.push_n          # position control: no force control along the pen

    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    if stiff:
        robot.set_joint_impedance(JOINT_IMPEDANCE)
        mode = plf.ControllerMode.JointImpedance           # Cartesian poses, the robot's IK + joint controller
    else:
        robot.set_cartesian_impedance(CARTESIAN_IMPEDANCE)
        mode = plf.ControllerMode.CartesianImpedance
    F_T_tip = np.eye(4)
    F_T_tip[:3, 3] = [*job.get("pen_xy_m", (0.0, 0.0)), L]
    robot.set_EE(ne_to_tip(robot.read_once(), F_T_tip).reshape(-1, order="F").tolist())   # O_T_EE = the pen tip
    try:
        from .pose_runner import as_T
        s0 = robot.read_once()
        # Start exactly at the last COMMANDED pose: libfranka's motion generator continues from it (a first command
        # anywhere else is a velocity / acceleration discontinuity). It must agree with the measured pose, else it
        # is stale (e.g. from before set_EE) and the run must not start.
        T0 = as_T(s0.O_T_EE_c)
        Tm = as_T(s0.O_T_EE)
        d_mm = float(np.linalg.norm(Tm[:3, 3] - T0[:3, 3]) * 1000)
        d_deg = float(np.degrees(np.arccos(np.clip((np.trace(Tm[:3, :3].T @ T0[:3, :3]) - 1) / 2, -1, 1))))
        log(f"start pose: commanded tip {np.round(T0[:3, 3], 4).tolist()} m, measured "
            f"{np.round(Tm[:3, 3], 4).tolist()} m ({d_mm:.1f} mm, {d_deg:.1f}° apart)")
        if d_mm > START_MISMATCH_MM or d_deg > START_MISMATCH_DEG:
            raise RuntimeError(f"Not starting: the robot's last commanded pose is {d_mm:.0f} mm / {d_deg:.0f}° from "
                               "the measured one (stale, end effector changed?). Go to home again, then draw.")
        geom = RcmGeometry.build(board.T_base_drawing, hole, T0[:3, :3])
        why = start_check(geom, T0[:3, 3], rs.above_plate)
        if why:
            raise RuntimeError("Not starting: " + why + ".")
        update(message="planning")
        plan = rcm_strokes_plan(geom, board, strokes, T0[:3, 3], T0[:3, :3], rs)
        log(f"{job.get('name', 'drawing')}: {len(strokes)} strokes, plan {plan.duration:.1f} s, pen {L * 1000:.1f} mm "
            f"flange -> tip, " + ("POSITION control (joint impedance), " if position
                                   else "POSITION control, force control "
                                        + ("along the board normal" if along == "normal" else "along the pen")
                                        + f" only on the board (admittance, gain {ADMITTANCE_GAIN:g} m/s/N), "
                                   if stiff
                                   else "impedance control, ")
            + ("RCM feedback off, " if safety.rcm_gain <= 0 else "")
            + (f"DRY RUN {rs.hover * 1000:.0f} mm retracted" if dry else f"{rs.push_n:g} N along the pen" if push
               else f"no force control, pen {rs.depth * 1000:.2f} mm into the board") + f" | stops: {safety.max_axial_n:g} N axial, {safety.max_lateral_n:g} N lateral, "
            f"RCM {safety.max_rcm_mm:g} mm | hole {hole.source}")
        update(message="moving above the hole", force_target=push,
               force_stop=safety.max_axial_n, forces=[])
        forces, trace, down = [], [], [False]

        def on_status(t, tau, Tm, info):
            x, y, hgt = board.from_base(Tm[:3, 3])
            k = info["stroke"]
            # on the board: within 1 mm of the calibrated plane, or (force control: the board may sit a few mm
            # off the calibration) pressing in a stroke
            touching = not dry and (hgt < TOUCH_H or (push is not None and k >= 0 and hgt < TOUCH_H_FORCE
                                                      and info["axial_n"] > TOUCH_F))
            if touching:                                  # the drawn line, for the live board view
                if not down[0]:
                    trace.append([])
                seg = trace[-1]
                if not seg or np.hypot(x - seg[-1][0], y - seg[-1][1]) >= 0.5:
                    seg.append((round(float(x), 2), round(float(y), 2)))
            down[0] = touching
            msg = ("stopping" if info["stopping"] else "moving above the hole" if tau < plan.approach_s
                   else f"stroke {k + 1}/{len(strokes)}" if k >= 0 else "in the hole / below the plate")
            forces.append((round(t, 3), round(max(info["axial_n"], 0.0), 2)))
            del forces[:-300]
            update(progress=min(tau / plan.duration, 1.0), message=msg, stroke_index=max(k, 0),
                   tool_xy_mm=(x, y), tool_down=touching, force_n=max(info["axial_n"], 0.0),
                   trace=trace,                           # the same lists, only appended to
                   lateral_force_n=max(info["lateral_n"], 0.0), rcm_error_mm=info["rcm_mm"], forces=list(forces))

        from .rcm_runner import RunLog

        def save(runlog, reason):
            try:
                os.makedirs(RUN_DIR, exist_ok=True)
                path = os.path.join(RUN_DIR, time.strftime("draw-%Y%m%d-%H%M%S.npz"))
                np.savez(path, c=geom.c, T_board=board.T_base_drawing, reason=reason, **runlog.arrays())
                log(f"run log saved: {path}")
            except OSError as exc:
                log(f"run log not saved: {exc}")

        runlog = RunLog()
        try:
            reason, runlog, limiter = run_rcm_plan(
                lambda: robot.start_cartesian_pose_control(mode), plan, stop.is_set, push, safety, on_status,
                runlog=runlog, force_gain=ADMITTANCE_GAIN if control == "admittance" else None, force_along=along)
        except Exception as exc:                          # a libfranka error (reflex, discontinuity): keep the log
            log(timing(runlog))
            log(f"run (ended by {type(exc).__name__}): " + runlog.summary())
            try:                                          # what we commanded in the last ticks: our jump or not?
                from .runlog_report import ticks
                log("last ticks:\n" + "\n".join(ticks(runlog.arrays(), n=12)))
            except Exception as e:                        # noqa: BLE001
                log(f"last ticks: not available ({e})")
            save(runlog, f"{type(exc).__name__}: {exc}")
            raise
        log(timing(runlog))
        log("run: " + runlog.summary())
        if limiter is not None:
            log(f"force control: mean in contact {limiter.wipe_force_mean:.1f} N (set {rs.push_n:g} N), pen pushed "
                f"up to {-limiter.z_min * 1000:.1f} mm further / retracted up to {limiter.z_max * 1000:.1f} mm")
        save(runlog, reason)
        state = "done" if reason == "done" else ("stopped" if "user" in reason else "error")
        update(state=state, tool_down=False, message=reason, **({"progress": 1.0} if state == "done" else {}))
    finally:
        reset_ee(robot, log)
    return robot if reason == "done" else None        # the plan ended with the pen out of the hole: may go home


# ---------------------------------------------------------------- touching the board
TOUCH_MIN_START = 0.05        # m: the pen tip must start at least this far above the board (free moves above it)


def touch_board_job(T_board, width_mm: float, height_mm: float, inset_mm: float, pen_length: float,
                    pen_xy=(0.0, 0.0), f_stop: float = 3.0, speed_mm_s: float = 2.0, marker_mm: float = 0.0) -> dict:
    """The JSON job for run_touch_board. T_board: the board frame from the camera calibration (4x4, base frame, m),
    width / height: marker 0 -> 1 / 0 -> 3 (mm), inset_mm: the touch points this far from the markers' inner corners
    (marker_mm: their edge) along the diagonals, pen_length / pen_xy: flange -> tip (m)."""
    return {"kind": "touch_board", "T_board": np.asarray(T_board, float).tolist(), "width_mm": float(width_mm),
            "height_mm": float(height_mm), "inset_mm": float(inset_mm), "marker_mm": float(marker_mm),
            "pen_length_m": float(pen_length),
            "pen_xy_m": [float(pen_xy[0]), float(pen_xy[1])], "f_stop": float(f_stop),
            "speed_mm_s": float(speed_mm_s)}


def run_touch_board(job: dict, update, log, stop) -> None:
    """Touch the board with the pen tip at 4 points near the corners, position control (the robot's stiff joint
    impedance controller follows the poses): above each point (from the camera's plane), the pen turned to point into
    the board, down along the normal at speed_mm_s until the force is f_stop above its in-air value, back up. Contact
    = where the force rise starts (touch.TouchPlan), so every point is measured at the same force. The hole plate must
    be off: the arm moves freely 50 mm above the board. Result: update(touch=...) for the Calibration page."""
    import pylibfranka as plf
    from ..board import BoardGeometry
    from .plans import _rot_error
    from .pose_runner import as_T, run_pose_control
    from .touch import HOVER, PlaneBoard, TouchPlan, corner_targets
    board = PlaneBoard(job["T_board"])
    g = BoardGeometry(width_mm=job["width_mm"], height_mm=job["height_mm"])
    targets = corner_targets(g, job["inset_mm"], job.get("marker_mm", 0.0))
    f_stop = float(job.get("f_stop", 3.0))

    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    robot.set_joint_impedance(JOINT_IMPEDANCE)
    F_T_tip = np.eye(4)
    F_T_tip[:3, 3] = [*job.get("pen_xy_m", (0.0, 0.0)), job["pen_length_m"]]
    robot.set_EE(ne_to_tip(robot.read_once(), F_T_tip).reshape(-1, order="F").tolist())   # O_T_EE = the pen tip
    try:
        s0 = robot.read_once()
        T0, Tm = as_T(s0.O_T_EE_c), as_T(s0.O_T_EE)          # start at the last commanded pose (see run_draw)
        d_mm = float(np.linalg.norm(Tm[:3, 3] - T0[:3, 3]) * 1000)
        if d_mm > START_MISMATCH_MM:
            raise RuntimeError(f"Not starting: the robot's last commanded pose is {d_mm:.0f} mm from the measured "
                               "one (stale, end effector changed?). Go to home again, then touch.")
        h0 = board.height(T0[:3, 3])
        if h0 < TOUCH_MIN_START:
            raise RuntimeError(f"Not starting: the pen tip is {h0 * 1000:.0f} mm above the board, at least "
                               f"{TOUCH_MIN_START * 1000:.0f} mm needed (the moves between the points are "
                               f"{HOVER * 1000:.0f} mm above it). Move the arm up or go home first.")
        plan = TouchPlan(g, board, T0[:3, 3], T0[:3, :3], speed=job.get("speed_mm_s", 2.0) / 1000, travel=0.10,
                         f_stop=f_stop, targets=targets)
        names = [n for n, _ in plan.targets]
        log(f"touching the board at {len(names)} points {job['inset_mm']:g} mm from the markers' inner corners "
            f"(markers {job.get('marker_mm', 0.0):g} mm): "
            + ", ".join(f"{n} ({x:.0f}, {y:.0f}) mm" for n, (x, y) in plan.targets)
            + f" | pen {job['pen_length_m'] * 1000:.1f} mm, position control, down at {job.get('speed_mm_s', 2.0):g} "
            f"mm/s, stop at {f_stop:g} N above the in-air force | pen turned "
            f"{np.degrees(np.linalg.norm(_rot_error(plan.R1, plan.R0))):.0f}° to the board normal")
        last = [0.0]

        def observe(tau, pos, f):
            last[0] = tau
            plan.observe(tau, pos, f)

        def finished():                                    # the last move up is over, held 0.3 s: at rest
            return plan.done_at is not None and last[0] >= plan.done_at + 0.3

        forces = []

        def on_status(t, tau, Tm, f_rel, stopping):
            k = plan.current_target(tau)
            n_done = len(plan._finished)                   # descents over (contact or not)
            forces.append((round(t, 3), round(max(f_rel, 0.0), 2)))   # every 20 ms: the live force plot
            del forces[:-500]
            update(progress=min(n_done / len(names), 1.0), force_n=max(f_rel, 0.0), forces=list(forces),
                   message="stopping" if stopping else f"touching {names[k]}" if k >= 0
                   else f"moving ({n_done}/{len(names)} touched)")

        update(message="moving above the first point", force_stop=f_stop)
        late = []
        try:
            reason, _ = run_pose_control(
                lambda: robot.start_cartesian_pose_control(plf.ControllerMode.JointImpedance), plan, board.normal,
                f_stop + 5.0, stop.is_set, on_status, settle_s=0.3, observe=observe, finished=finished,
                force_check=lambda tau, f: plan.safety(tau, f, f_stop + 5.0, 4.0), late=late)
        finally:
            res = plan.result()                            # the contacts: computed now, outside the loop
            log("touched so far vs the camera's plane: " + ", ".join(
                f"{n}: {'%+.2f mm' % h if h is not None else 'no contact'}" for n, h in zip(res.names,
                                                                                             res.heights_mm)))
            if late:
                log(f"{len(late)} late ticks (> 1.5 ms, longest {max(ms for _, ms in late):.1f} ms, at "
                    + ", ".join(f"{t:.2f} s" for t, _ in late[-5:]) + "): the PC was late")
        res = plan.result()
        for name, c, h, fm in zip(res.names, res.contacts, res.heights_mm, res.forces_max):
            log(f"{name}: " + (f"contact {h:+.2f} mm from the camera's plane at "
                               f"{np.round(np.asarray(c) * 1000, 1).tolist()} mm" if c is not None else "no contact")
                + f", force up to {fm:.1f} N")
        touch = {"names": res.names, "contacts": [None if c is None else np.asarray(c, float).tolist()
                                                  for c in res.contacts],
                 "heights_mm": res.heights_mm, "forces_max": [float(f) for f in res.forces_max],
                 "inset_mm": float(job["inset_mm"]), "f_stop": f_stop, "reason": reason}
        if reason != "done":
            update(state="stopped" if "user" in reason else "error", message=reason, touch=touch)
        elif not res.ok:
            update(state="error", touch=touch, message="fewer than 3 contacts: no plane (board lower than the "
                                                       "camera says by more than 15 mm?)")
        else:
            update(state="done", progress=1.0, touch=touch,
                   message=f"{sum(c is not None for c in res.contacts)} points touched")
    finally:
        reset_ee(robot, log)
    return robot if reason == "done" else None        # all points done, the pen back up: may go home


# ---------------------------------------------------------------- communication test
COMM_TEST_S = 5.0


def run_comm_test(job: dict, update, log, stop) -> None:
    """The robot holds still for COMM_TEST_S (the same session as drawing: Cartesian pose, joint impedance), the
    loop only sends back the held pose: is the PC / network fast enough by itself? (pylibfranka-fix-guide, 7.)
    success rate low with almost no computing: PC or network; fine: the drawing loop's own work is the problem."""
    import time as _time

    import pylibfranka as plf
    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    robot.set_joint_impedance(JOINT_IMPEDANCE)
    update(message="communication test: the robot holds still")
    ctrl = robot.start_cartesian_pose_control(plf.ControllerMode.JointImpedance)
    state, period = ctrl.readOnce()
    hold = list(state.O_T_EE_c)                         # the pose the robot has now: commanding it = no motion
    n = int(COMM_TEST_S * 1000)
    calc, rate, lost = [], [], 0
    t, tick, finished = 0.0, 0, False
    while True:
        if tick:
            state, period = ctrl.readOnce()
        t0 = _time.perf_counter()
        dt = period.to_sec()
        t += dt
        lost += max(int(round(dt * 1000)) - 1, 0)       # robot messages we never saw
        tick += 1
        r = float(getattr(state, "control_command_success_rate", float("nan")))
        finished = tick >= n or stop.is_set()
        cmd = plf.CartesianPose(hold)
        cmd.motion_finished = finished
        calc.append(_time.perf_counter() - t0)
        if tick > 100:                                  # the rate covers the last 100 commands
            rate.append(r)
        ctrl.writeOnce(cmd)
        if tick % 100 == 0:
            update(progress=min(tick / n, 1.0), message=f"communication test: {t:.1f} s, success rate now {r:.2f}")
        if finished:
            break
    calc_ms = np.asarray(calc) * 1000
    rates = np.asarray(rate) if rate else np.asarray([np.nan])
    worst = float(np.nanmin(rates))
    from . import system
    cores = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    verdict = ("fine: the PC and network keep up; if drawing loses packets, it is the drawing loop's own work"
               if worst >= 0.95 else
               "packets lost although the loop does almost nothing: the PC or the network (Robot page: Tune this "
               "PC; cable; Desk system image)")
    msg = (f"communication test {t:.1f} s: success rate min {worst:.2f}, mean {np.nanmean(rates):.3f} | "
           f"robot messages missed {lost} | our computing per tick mean {calc_ms.mean():.3f} ms, max "
           f"{calc_ms.max():.3f} ms | {system.cpu_now(next(iter(cores)) if len(cores) == 1 else None)} -> {verdict}")
    log(msg)
    update(state="done" if not stop.is_set() else "stopped", progress=1.0, message=msg)


def run_loop_bench(job: dict, update, log, stop) -> None:
    from .loop_bench import run_loop_bench as bench
    bench(job, update, log, stop)


# ---------------------------------------------------------------- the pen in the hole
IN_HOLE_R = 0.030             # m: the pen axis crosses the plate's top this close to the hole centre, tip below it:
                              #   the pen is in the hole (a joint move home would drag the tube through the plate)
PULL_OUT_ABOVE = 0.030        # m: pull out until the tip is this far above the plate's top face
PULL_OUT_SPEED = 0.010        # m/s (average; a minimum-jerk move)
PULL_OUT_MAX_OFF = 0.003      # m: the pen axis at most this far from the hole centre, else guide it out by hand
PULL_OUT_FORCE_N = 10.0       # N above the first 0.3 s: stop pulling (stuck on the edge?)


def pen_fields(board, hole, pen_length, pen_xy=(0.0, 0.0)) -> dict:
    """What home / pull_out jobs need to know where the pen is against the hole (the same keys as a draw job)."""
    n = hole.normal if hole.normal is not None else np.asarray(board.T_base_drawing, float)[:3, 2]
    n = np.asarray(n, float) / np.linalg.norm(n)
    return {"hole": {"centre": np.asarray(hole.centre, float).tolist(), "normal": (n if n[2] >= 0 else -n).tolist(),
                     "diameter": hole.diameter, "thickness": hole.thickness, "fillet": hole.fillet,
                     "uncertainty": hole.uncertainty, "source": hole.source},
            "pen_length_m": None if pen_length is None else float(pen_length),
            "pen_xy_m": [float(pen_xy[0]), float(pen_xy[1])]}


def _hole_of(job: dict):
    """(Hole, plate normal up) from a job's "hole" (normal None: the board's, from a draw job's board)."""
    from .rcm import Hole
    h = job["hole"]
    n = h.get("normal")
    if n is None:
        n = np.asarray(job["board"]["T_base_drawing"], float)[:3, 2]
    n = np.asarray(n, float) / np.linalg.norm(n)
    n = n if n[2] >= 0 else -n
    hole = Hole(centre=np.asarray(h["centre"], float), normal=n, diameter=h["diameter"], thickness=h["thickness"],
                fillet=h.get("fillet", 0.0), uncertainty=h.get("uncertainty", 0.0), source=h.get("source", ""))
    return hole, n


def _F_T_tip(job: dict) -> np.ndarray:
    F_T_tip = np.eye(4)
    F_T_tip[:3, 3] = [*job.get("pen_xy_m", (0.0, 0.0)), float(job["pen_length_m"])]
    return F_T_tip


def pen_in_hole(T_tip, hole, n) -> tuple[bool, float, float]:
    """(in the hole, tip below the plate's top face (m, > 0: below), where the pen axis crosses the top face: its
    distance from the hole centre (m)). T_tip: the pen tip pose, z along the pen towards the tip."""
    T_tip = np.asarray(T_tip, float)
    tip, a = T_tip[:3, 3], T_tip[:3, 2]
    d = float((tip - hole.centre) @ n) - hole.top                # tip height above the top face
    an = float(a @ n)
    if d >= 0 or an > -0.1:                                       # above the plate, or not pointing down
        return False, -d, float("nan")
    x = tip - (d / an) * a                                       # the axis at the top face
    r = (x - hole.centre) - float((x - hole.centre) @ n) * n
    off = float(np.linalg.norm(r))
    return off < IN_HOLE_R, -d, off


def pen_in_hole_reason(job: dict, state) -> str | None:
    """Why the arm must not do a free (joint) move now, or None. Needs the job's hole and pen length."""
    if not job.get("hole") or job.get("pen_length_m") is None:
        return None
    from .tcp_pivot import flange_pose
    hole, n = _hole_of(job)
    inside, below, off = pen_in_hole(flange_pose(state) @ _F_T_tip(job), hole, n)
    if not inside:
        return None
    return (f"the pen is in the hole (tip {below * 1000:.0f} mm below the plate's top, its axis {off * 1000:.1f} mm "
            "from the hole centre): a joint move would drag it through the plate. Pull it out first (Robot page: "
            "Pull out of the hole), or guide it out by hand along the pen.")


class _Line:
    """Straight minimum-jerk move of the tip, orientation kept: plan(t) -> (pos, R, 0)."""

    def __init__(self, T0, delta, duration):
        self.p0, self.R, self.delta, self.duration = T0[:3, 3].copy(), T0[:3, :3].copy(), np.asarray(delta), duration

    def __call__(self, t):
        from .plans import _min_jerk
        x = _min_jerk(min(max(t / self.duration, 0.0), 1.0))
        return self.p0 + x * self.delta, self.R, 0.0


def run_pull_out(job: dict, update, log, stop) -> None:
    """Pull the pen out of the hole along its own axis (it passes the hole centre, so it slides out as during a
    drawing) until the tip is PULL_OUT_ABOVE over the plate. Position control, slow, a force stop."""
    import pylibfranka as plf
    from .pose_runner import as_T, run_pose_control
    from .rcm import axis_distance
    hole, n = _hole_of(job)
    F_T_tip = _F_T_tip(job)
    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    robot.set_joint_impedance(JOINT_IMPEDANCE)
    robot.set_EE(ne_to_tip(robot.read_once(), F_T_tip).reshape(-1, order="F").tolist())   # O_T_EE = the pen tip
    try:
        s0 = robot.read_once()
        T0, Tm = as_T(s0.O_T_EE_c), as_T(s0.O_T_EE)               # start at the commanded pose (see run_draw)
        if float(np.linalg.norm(Tm[:3, 3] - T0[:3, 3])) * 1000 > START_MISMATCH_MM:
            raise RuntimeError("The robot's commanded pose is far from the measured one (stale): not moving.")
        inside, below, off = pen_in_hole(Tm, hole, n)
        if not inside:
            update(state="done", progress=1.0, message="The pen is not in the hole: nothing to pull out.")
            log(f"pull out: not in the hole (tip {-below * 1000:.0f} mm above the plate's top)")
            return
        rcm = axis_distance(Tm, hole.centre)
        if rcm > PULL_OUT_MAX_OFF:
            raise RuntimeError(f"The pen axis is {rcm * 1000:.1f} mm from the hole centre (> "
                               f"{PULL_OUT_MAX_OFF * 1000:g} mm): pulling along it would scrape the edge. Guide it "
                               "out by hand.")
        a = T0[:3, 2]
        dist = (PULL_OUT_ABOVE + below) / -float(a @ n)            # along the pen to PULL_OUT_ABOVE over the plate
        T = max(1.875 * dist / PULL_OUT_SPEED, 1.0)
        plan = _Line(T0, -a * dist, T)
        log(f"pull out: tip {below * 1000:.0f} mm below the plate's top, axis {rcm * 1000:.1f} mm from the hole "
            f"centre; {dist * 1000:.0f} mm up along the pen in {T:.1f} s")
        update(message="pulling the pen out of the hole")

        def on_status(t, tau, Tm, f_rel, stopping):
            update(progress=min(tau / T, 1.0), force_n=max(f_rel, 0.0),
                   message="stopping" if stopping else "pulling the pen out of the hole")

        reason, _ = run_pose_control(lambda: robot.start_cartesian_pose_control(plf.ControllerMode.JointImpedance),
                                     plan, None, PULL_OUT_FORCE_N, stop.is_set, on_status=on_status)
        log(f"pull out: {reason}")
        if reason == "done":
            update(state="done", progress=1.0, message="The pen is out of the hole: Go to home is free.")
        else:
            update(state="stopped" if "user" in reason else "error", message=reason)
    finally:
        reset_ee(robot, log)


JOBS = {"home": run_home, "draw": run_draw, "touch_board": run_touch_board, "comm_test": run_comm_test,
        "loop_bench": run_loop_bench, "pull_out": run_pull_out}
HOME_AFTER = ("draw", "touch_board")   # these go home afterwards when their plan finished (not after a stop or a
                                       # reflex: the pen may still be in the hole or on the board)


def go_home_after(job: dict, robot, update, log, stop, status) -> None:
    """After a draw / touch job whose plan finished: joint move to the home pose on the same connection. The job's
    result (state, message) stays; the message tells whether the arm got home."""
    if robot is None or job.get("kind") not in HOME_AFTER or not job.get("home_after", True):
        return
    state, message, progress = status.state, status.message, status.progress
    log("going to the home pose")
    update(state="running", message=f"{message}; going to the home pose", progress=0.0)
    run_home(job, update, log, stop, robot=robot)
    home = "back at the home pose" if status.state == "done" else "stopped on the way home"
    update(state=state, message=f"{message}; {home}", progress=progress)
