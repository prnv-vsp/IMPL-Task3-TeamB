"""A tiny stand-in for pylibfranka (tests only): an arm that follows joint position commands exactly, 1 ms ticks,
no real time. FAKE_FRANKA_Q0 (comma-separated radians) sets the start joints; FAKE_FRANKA_LOG, if set, is a file
that gets the last commanded joints and the number of ticks."""
import json
import os
import threading
import time
from enum import Enum

import numpy as np


class RealtimeConfig(Enum):
    kEnforce = 0
    kIgnore = 1


class ControllerMode(Enum):
    JointImpedance = 0
    CartesianImpedance = 1


class _Errors:
    pass


class RobotState:
    def __init__(self, q):
        self.q = list(q)
        self.robot_mode = "RobotMode.Idle"
        self.last_motion_errors = _Errors()
        self.O_T_EE = list(np.eye(4).ravel(order="F"))
        self.F_T_EE = list(np.eye(4).ravel(order="F"))
        self.O_F_ext_hat_K = [0.0] * 6
        self.O_T_EE_c = list(self.O_T_EE)
        self.control_command_success_rate = 1.0


class Duration:
    def __init__(self, s):
        self._s = s

    def to_sec(self):
        return self._s


class JointPositions:
    def __init__(self, q):
        self.q = list(q)
        self.motion_finished = False


class CartesianPose:
    def __init__(self, O_T_EE):
        self.O_T_EE = list(O_T_EE)
        self.motion_finished = False


class _Control:
    def __init__(self, robot):
        self.robot, self.ticks = robot, 0

    def readOnce(self):
        self.ticks += 1
        if os.environ.get("FAKE_FRANKA_REALTIME"):                 # 1 ms per tick, as the robot
            time.sleep(0.001)
        if self.ticks == 100:
            self.threads = threading.active_count()               # Python threads while the session runs
        return RobotState(self.robot.q), Duration(0.001)

    def writeOnce(self, cmd):
        if isinstance(cmd, CartesianPose):                         # the arm holds still (comm test)
            self.robot.cart_cmds = getattr(self.robot, "cart_cmds", 0) + 1
            self.robot.cart_last = list(cmd.O_T_EE)
            if cmd.motion_finished:
                log = os.environ.get("FAKE_FRANKA_LOG")
                if log:
                    with open(log, "w") as f:
                        json.dump({"cart_cmds": self.robot.cart_cmds, "ticks": self.ticks,
                                   "held": self.robot.cart_last == RobotState(self.robot.q).O_T_EE_c}, f)
            return
        self.robot.q = list(cmd.q)
        if cmd.motion_finished:
            log = os.environ.get("FAKE_FRANKA_LOG")
            if log:
                with open(log, "w") as f:
                    json.dump({"q": self.robot.q, "ticks": self.ticks, "threads": getattr(self, "threads", None)}, f)


class Robot:
    def __init__(self, ip, realtime_config=None):
        q0 = os.environ.get("FAKE_FRANKA_Q0")
        self.q = [float(v) for v in q0.split(",")] if q0 else [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]

    def read_once(self):
        return RobotState(self.q)

    def set_collision_behavior(self, *a):
        pass

    def set_joint_impedance(self, *a):
        pass

    def automatic_error_recovery(self):
        pass

    def start_joint_position_control(self, mode):
        return _Control(self)

    def start_cartesian_pose_control(self, mode):
        return _Control(self)

    def set_cartesian_impedance(self, *a):
        pass

    def set_EE(self, *a):
        pass
