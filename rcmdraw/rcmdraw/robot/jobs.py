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


def run_home(job: dict, update, log, stop) -> None:
    """Joint move to the home pose (robot/home.py: this PC's, else the team's): the robot's own joint position controller, a slow
    minimum-jerk path, a smooth stop on Stop."""
    import pylibfranka as plf
    from . import home
    from .joint_move import MinJerkPath, check, duration
    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    robot.set_joint_impedance(JOINT_IMPEDANCE)
    q0 = np.asarray(robot.read_once().q, float)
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
RUN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "runs")


CONTROL_MODES = ("impedance", "position")


def draw_job(board, hole, strokes, rs, pen_length: float, safety=None, name: str = "drawing",
             pen_xy=(0.0, 0.0), control: str = "impedance") -> dict:
    """The JSON job for run_draw from the app's objects (BoardGeometry, Hole, [Stroke], RcmSettings, Safety).
    pen_length / pen_xy: flange -> tip in the flange frame (m), from the TCP calibration.
    control: "impedance" (Cartesian impedance + force control along the pen) or "position" (the robot's joint
    impedance controller follows the same poses stiffly, no force control: the pen goes to the planned depth)."""
    from dataclasses import asdict
    if control not in CONTROL_MODES:
        raise ValueError(f"control must be one of {CONTROL_MODES}, not {control!r}")
    return {"kind": "draw", "name": name, "pen_length_m": float(pen_length), "control": control,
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


def ne_to_tip(state, F_T_tip) -> np.ndarray:
    """NE_T_EE for set_EE so that EE = the pen tip: set_EE is relative to the nominal end effector (NE) set in Desk
    (e.g. the Franka Hand, 103.4 mm), the TCP calibration measures from the flange. F_T_NE = F_T_EE * inv(NE_T_EE)."""
    from .pose_runner import as_T
    F_T_EE = as_T(state.F_T_EE)
    NE_T_EE = as_T(state.NE_T_EE) if hasattr(state, "NE_T_EE") else np.eye(4)
    F_T_NE = F_T_EE @ np.linalg.inv(NE_T_EE)
    return np.linalg.inv(F_T_NE) @ np.asarray(F_T_tip, float)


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
    if job.get("control") == "position" and not job.get("safety"):
        safety.rcm_gain = 0.0        # the stiff joint controller holds the axis; the feedback would oscillate
    L = float(job["pen_length_m"])
    dry = rs.hover > 0
    control = job.get("control", "impedance")
    if control not in CONTROL_MODES:
        raise ValueError(f"Unknown control {control!r} (one of {CONTROL_MODES}).")
    position = control == "position"
    push = None if dry or position else rs.push_n          # position control: no force control along the pen

    update(message="connecting to the robot (FCI)")
    robot = connect(job["robot_ip"], log)
    if position:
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
            f"flange -> tip, " + ("POSITION control (joint impedance), " if position else "impedance control, ")
            + ("RCM feedback off, " if safety.rcm_gain <= 0 else "")
            + (f"DRY RUN {rs.hover * 1000:.0f} mm retracted" if dry else f"{rs.push_n:g} N along the pen" if push
               else f"no force control, pen {rs.depth * 1000:.2f} mm into the board") + f" | stops: {safety.max_axial_n:g} N axial, {safety.max_lateral_n:g} N lateral, "
            f"RCM {safety.max_rcm_mm:g} mm | hole {hole.source}")
        update(message="moving above the hole", force_target=push,
               force_stop=safety.max_axial_n, forces=[])
        forces, trace, down = [], [], [False]

        def on_status(t, tau, Tm, info):
            x, y, hgt = board.from_base(Tm[:3, 3])
            touching = hgt < 0.001 and not dry
            if touching:                                  # the drawn line, for the live board view
                if not down[0]:
                    trace.append([])
                seg = trace[-1]
                if not seg or np.hypot(x - seg[-1][0], y - seg[-1][1]) >= 0.5:
                    seg.append((round(float(x), 2), round(float(y), 2)))
            down[0] = touching
            k = info["stroke"]
            msg = ("stopping" if info["stopping"] else "moving above the hole" if tau < plan.approach_s
                   else f"stroke {k + 1}/{len(strokes)}" if k >= 0 else "in the hole / below the plate")
            forces.append((round(t, 3), round(max(info["axial_n"], 0.0), 2)))
            del forces[:-300]
            update(progress=min(tau / plan.duration, 1.0), message=msg, stroke_index=max(k, 0),
                   tool_xy_mm=(x, y), tool_down=touching, force_n=max(info["axial_n"], 0.0),
                   trace=[list(s) for s in trace],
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
                runlog=runlog)
        except Exception as exc:                          # a libfranka error (reflex, discontinuity): keep the log
            log(f"run (ended by {type(exc).__name__}): " + runlog.summary())
            save(runlog, f"{type(exc).__name__}: {exc}")
            raise
        log("run: " + runlog.summary())
        if limiter is not None:
            log(f"force control: mean in contact {limiter.wipe_force_mean:.1f} N (set {rs.push_n:g} N), pen pushed "
                f"up to {-limiter.z_min * 1000:.1f} mm further / retracted up to {limiter.z_max * 1000:.1f} mm")
        save(runlog, reason)
        state = "done" if reason == "done" else ("stopped" if "user" in reason else "error")
        update(state=state, tool_down=False, message=reason, **({"progress": 1.0} if state == "done" else {}))
    finally:
        robot.set_EE(np.eye(4).reshape(-1, order="F").tolist())


JOBS = {"home": run_home, "draw": run_draw}
