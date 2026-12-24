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
    """Joint move to the home pose (config/robot_home.json): the robot's own joint position controller, a slow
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


JOBS = {"home": run_home}
