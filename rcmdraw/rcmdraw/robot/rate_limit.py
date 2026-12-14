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
GAIN = 50.0                  # 1/s: an error against the plan decays with 20 ms
# Limits: (velocity, acceleration, jerk), translation m/s..., rotation rad/s... Far below the FR3's Cartesian
# limits (3 m/s, 9 m/s^2, 4500 m/s^3; 2.5 rad/s, 17 rad/s^2, 8500 rad/s^3): at 80 % of those, a catch-up after
# lost commands turned into 10,000 rad/s^3 at joint 6 (lab, 14 Dec: reflex cartesian_motion_generator_joint_
# acceleration_discontinuity; the joints allow ~5000). Our plans need at most ~0.8 m/s^2 and ~5 m/s^3.
TRANS = (1.0, 2.0, 500.0)
ROT = (1.5, 3.0, 500.0)       # rotation goes almost 1:1 into joint 7: 1000 rad/s^3 gave ~3900 rad/s^3 there
                              # (reflex); 2 rad/s^2 was below a drawing plan's own 2.25 rad/s^2 (always limited).
                              # Jerk / acceleration must stay above ~150 (with GAIN 50): 300 / 6 made the pull-back
                              # ring (test_a_smooth_plan_goes_through_unchanged)


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix (numpy; the loop uses _rotvec)."""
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


# ---- the limiter on plain floats, for the 1 kHz loop: numpy costs ~1 us per call on 3-vectors, and the limiter has
# dozens of them (0.11 ms median per tick with numpy, the loop's whole budget for computing is ~0.4 ms).
# R: row-major 9-tuple, vectors: 3-tuples.

def _mul_t(A, B):
    """A @ B.T"""
    return tuple(A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1] + A[3 * i + 2] * B[3 * j + 2]
                 for i in range(3) for j in range(3))


def _rotvec(R):
    c = max(-1.0, min(1.0, (R[0] + R[4] + R[8] - 1.0) / 2.0))
    w = (R[7] - R[5], R[2] - R[6], R[3] - R[1])
    angle = math.acos(c)
    s = math.sin(angle)
    f = 0.5 if s < 1e-9 else angle / (2.0 * s)
    return (w[0] * f, w[1] * f, w[2] * f)


def _rotmat_mul(w, R):
    """rotmat(w) @ R, then made orthonormal (Gram-Schmidt): libfranka rejects a rotation off orthonormal by more
    than 1e-5, and built on the robot's O_T_EE_c tick after tick, tiny rounding errors would add up to that."""
    angle = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if angle < 1e-12:
        M = R
    else:
        x, y, z = w[0] / angle, w[1] / angle, w[2] / angle
        s, c = math.sin(angle), 1.0 - math.cos(angle)
        Q = (1 - c * (y * y + z * z), -s * z + c * x * y, s * y + c * x * z,
             s * z + c * x * y, 1 - c * (x * x + z * z), -s * x + c * y * z,
             -s * y + c * x * z, s * x + c * y * z, 1 - c * (x * x + y * y))
        M = tuple(Q[3 * i] * R[j] + Q[3 * i + 1] * R[3 + j] + Q[3 * i + 2] * R[6 + j]
                  for i in range(3) for j in range(3))
    x0, x1, x2 = M[0], M[3], M[6]                         # Gram-Schmidt on the columns x, y
    n = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    x0, x1, x2 = x0 / n, x1 / n, x2 / n
    y0, y1, y2 = M[1], M[4], M[7]
    z0, z1, z2 = x1 * y2 - x2 * y1, x2 * y0 - x0 * y2, x0 * y1 - x1 * y0
    n = math.sqrt(z0 * z0 + z1 * z1 + z2 * z2)
    z0, z1, z2 = z0 / n, z1 / n, z2 / n
    y0, y1, y2 = z1 * x2 - z2 * x1, z2 * x0 - z0 * x2, z0 * x1 - z1 * x0
    return (x0, y0, z0, x1, y1, z1, x2, y2, z2)


def _clamp3(x, limit):
    n = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
    if n > limit:
        f = limit / n
        return (x[0] * f, x[1] * f, x[2] * f)
    return x


def _limit_rate3(limits, v_cmd, v_last, a_last):
    v_max, a_max, j_max = limits
    jerk = _clamp3(tuple(((v_cmd[k] - v_last[k]) / DT - a_last[k]) / DT for k in range(3)), j_max)
    acc = _clamp3(tuple(a_last[k] + jerk[k] * DT for k in range(3)), a_max)
    vel = _clamp3(tuple(v_last[k] + acc[k] * DT for k in range(3)), v_max)
    return vel, tuple((vel[k] - v_last[k]) / DT for k in range(3))


def _split(flat):
    """Column-major 16 (libfranka) -> (p, R row-major)."""
    f = [float(x) for x in flat]
    return (f[12], f[13], f[14]), (f[0], f[4], f[8], f[1], f[5], f[9], f[2], f[6], f[10])


class CartesianLimiter:
    """limit(T_wanted, state) -> the 4x4 pose to send. Uses the state's O_T_EE_c, O_dP_EE_c, O_ddP_EE_c (the
    robot's last accepted command, its velocity and acceleration); without them (simulations) our own last
    command and its finite differences."""

    ZERO = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def __init__(self):
        self.last = None                                 # our fallback: what we sent last (p, R)
        self.want_last = None                            # the plan's pose of the last tick (p, R)
        self.v, self.a = self.ZERO, self.ZERO
        self.limited = 0                                 # ticks where the command was not the plan
        self.source = ""                                 # what it limits against (for the run log)

    def _accepted(self, state):
        Tc = getattr(state, "O_T_EE_c", None)
        dP = getattr(state, "O_dP_EE_c", None)
        ddP = getattr(state, "O_ddP_EE_c", None)
        if Tc is not None and dP is not None and ddP is not None:
            self.source = "the robot's accepted command (O_T_EE_c, O_dP_EE_c, O_ddP_EE_c)"
            return _split(Tc), tuple(float(x) for x in dP), tuple(float(x) for x in ddP)
        self.source = ("our own last command (the robot state has no O_dP_EE_c / O_ddP_EE_c: a lost command "
                       "is not seen)")
        if self.last is None:
            return _split(Tc if Tc is not None else state.O_T_EE), self.ZERO, self.ZERO
        return self.last, self.v, self.a

    def limit(self, T_want: np.ndarray, state) -> np.ndarray:
        f = T_want.tolist()
        return self.limit_pr((f[0][3], f[1][3], f[2][3]), (*f[0][:3], *f[1][:3], *f[2][:3]), state)

    def limit_pr(self, pw, Rw, state) -> np.ndarray:
        """limit() with the wanted pose as position (3) and rotation (row-major 9) floats."""
        (p0, R0), dP, ddP = self._accepted(state)
        pp, Rp = self.want_last if self.want_last is not None else (p0, R0)
        # the plan's velocity, plus the pull back: where the plan was last tick vs what the robot accepted
        v_want = tuple((pw[k] - pp[k]) / DT + GAIN * (pp[k] - p0[k]) for k in range(3))
        w1, w2 = _rotvec(_mul_t(Rw, Rp)), _rotvec(_mul_t(Rp, R0))
        w_want = tuple(w1[k] / DT + GAIN * w2[k] for k in range(3))
        self.want_last = (pw, Rw)
        v, a = _limit_rate3(TRANS, v_want, dP[:3], ddP[:3])
        w, alpha = _limit_rate3(ROT, w_want, dP[3:], ddP[3:])
        p = (p0[0] + v[0] * DT, p0[1] + v[1] * DT, p0[2] + v[2] * DT)
        R = _rotmat_mul((w[0] * DT, w[1] * DT, w[2] * DT), R0)    # never drifts off a rotation
        if max(abs(p[0] - pw[0]), abs(p[1] - pw[1]), abs(p[2] - pw[2])) > 1e-7:
            self.limited += 1
        self.last, self.v, self.a = (p, R), (*v, *w), (*a, *alpha)
        return np.array(((R[0], R[1], R[2], p[0]), (R[3], R[4], R[5], p[1]), (R[6], R[7], R[8], p[2]),
                         (0.0, 0.0, 0.0, 1.0)))
