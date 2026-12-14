"""Rate limiter for Cartesian pose commands, against what the robot last ACCEPTED (libfranka's limitRate).

C++ robot.control() runs every command through libfranka's rate limiter; the Python readOnce / writeOnce path
does not (pylibfranka-fix-guide). When a command is lost or late, the robot goes on by itself (constant
acceleration), so its last accepted pose O_T_EE_c moves away from our timeline: our next command, right for our
plan, is then a jump for the robot -> cartesian_motion_generator_{velocity,acceleration,joint_acceleration}_
discontinuity at a smooth plan. Limiting jerk, acceleration and velocity against O_T_EE_c / O_dP_EE_c / O_ddP_EE_c
(what the robot accepted) keeps every command continuous for the robot.

The wanted velocity is the plan's own velocity plus a gentle pull back onto the plan (time constant 1 / GAIN):
normally the robot accepted our last command, the error is 0 and the command is exactly the plan. libfranka's
limitRate instead wants "position error / 1 ms"; once jerk or acceleration saturate, that rings (a test showed
a limit cycle of 0.1 m/s) -- fine for C++ examples that never saturate, not for catching up after a lost command.
Jerk -> acceleration -> velocity are then limited as in libfranka rate_limiting.cpp, with the FR3's limits.
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.001
MARGIN = 0.8
GAIN = 50.0                  # 1/s: an error against the plan decays with 20 ms
# FR3 Cartesian limits (Franka documentation): translation 3 m/s, 9 m/s^2, 4500 m/s^3; rotation 2.5 rad/s,
# 17 rad/s^2, 8500 rad/s^3
TRANS = (3.0 * MARGIN, 9.0 * MARGIN, 4500.0 * MARGIN)
ROT = (2.5 * MARGIN, 17.0 * MARGIN, 8500.0 * MARGIN)


def _clamp(x: np.ndarray, limit: float) -> np.ndarray:
    n = math.sqrt(float(x @ x))
    return x * (limit / n) if n > limit else x


def limit_rate(limits, v_cmd, v_last, a_last) -> tuple[np.ndarray, np.ndarray]:
    """libfranka's limitRate for a 3-vector: (velocity, acceleration) to command, given the wanted velocity and the
    last accepted velocity and acceleration."""
    v_max, a_max, j_max = limits
    jerk = _clamp(((v_cmd - v_last) / DT - a_last) / DT, j_max)
    acc = _clamp(a_last + jerk * DT, a_max)
    vel = _clamp(v_last + acc * DT, v_max)
    return vel, (vel - v_last) / DT


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix (small angles here: one tick)."""
    c = max(-1.0, min(1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    angle = math.acos(c)
    s = math.sin(angle)
    if s < 1e-9:
        return 0.5 * w                                  # angle ~0 (one tick); 180 deg does not happen in a tick
    return w * (angle / (2.0 * s))


def rotmat(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = math.sqrt(float(w @ w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def orthonormal(R: np.ndarray) -> np.ndarray:
    """The nearest-enough rotation matrix (Gram-Schmidt on the columns x, y). libfranka rejects a pose whose
    rotation is off orthonormal by more than 1e-5 ("invalid transformation ... column major"): built on the
    robot's O_T_EE_c tick after tick, tiny rounding errors would add up to that."""
    x = R[:, 0] / math.sqrt(float(R[:, 0] @ R[:, 0]))
    z = np.cross(x, R[:, 1])
    z /= math.sqrt(float(z @ z))
    return np.column_stack((x, np.cross(z, x), z))


class CartesianLimiter:
    """limit(T_wanted, state) -> the 4x4 pose to send. Uses the state's O_T_EE_c, O_dP_EE_c, O_ddP_EE_c (the
    robot's last accepted command, its velocity and acceleration); without them (simulations) our own last
    command and its finite differences."""

    def __init__(self):
        self.T_last = None                               # our fallback: what we sent last
        self.want_last = None                            # the plan's pose of the last tick
        self.v = np.zeros(6)
        self.a = np.zeros(6)
        self.limited = 0                                 # ticks where the command was not the plan
        self.source = ""                                 # what it limits against (for the run log)

    def _accepted(self, state):
        Tc = getattr(state, "O_T_EE_c", None)
        dP = getattr(state, "O_dP_EE_c", None)
        ddP = getattr(state, "O_ddP_EE_c", None)
        if Tc is not None and dP is not None and ddP is not None:
            self.source = "the robot's accepted command (O_T_EE_c, O_dP_EE_c, O_ddP_EE_c)"
            T = np.asarray(Tc, float).reshape(4, 4, order="F")
            return T, np.asarray(dP, float), np.asarray(ddP, float)
        self.source = ("our own last command (the robot state has no O_dP_EE_c / O_ddP_EE_c: a lost command "
                       "is not seen)")
        if self.T_last is None:
            T = np.asarray(Tc if Tc is not None else state.O_T_EE, float).reshape(4, 4, order="F")
            return T, np.zeros(6), np.zeros(6)
        return self.T_last, self.v, self.a

    def limit(self, T_want: np.ndarray, state) -> np.ndarray:
        T0, dP, ddP = self._accepted(state)
        p0, R0 = T0[:3, 3], T0[:3, :3]
        prev = self.want_last if self.want_last is not None else T0
        # the plan's velocity, plus the pull back: where the plan was last tick vs what the robot accepted
        v_want = (T_want[:3, 3] - prev[:3, 3]) / DT + GAIN * (prev[:3, 3] - p0)
        w_want = rotvec(T_want[:3, :3] @ prev[:3, :3].T) / DT + GAIN * rotvec(prev[:3, :3] @ R0.T)
        self.want_last = np.array(T_want, float)
        v, a = limit_rate(TRANS, v_want, dP[:3], ddP[:3])
        w, alpha = limit_rate(ROT, w_want, dP[3:], ddP[3:])
        T = np.eye(4)
        T[:3, 3] = p0 + v * DT
        T[:3, :3] = orthonormal(rotmat(w * DT) @ R0)       # never drifts off a rotation
        if float(np.abs(T[:3, 3] - T_want[:3, 3]).max()) > 1e-7:
            self.limited += 1
        self.T_last, self.v, self.a = T, np.r_[v, w], np.r_[a, alpha]
        return T
