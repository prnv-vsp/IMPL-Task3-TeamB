"""Run an RcmPlan on the robot: the robot's own Cartesian pose controller follows the tool-tip poses (as in EraseBot,
pose_runner), with three additions for the hole:

  force along the pen axis   In contact the commanded lift (retraction along the pen axis) is corrected so the
                             force along the axis is `push_n` (pose_runner.ContactForceLimiter on the scalar lift).
                             Moving along the pen axis keeps the axis through the hole; moving along the board
                             normal, as EraseBot did, would not.
  RCM check, every tick      the distance of the measured pen axis from the hole centre c
  sideways force, every tick the force in the board plane (the tube pressing against the hole edge; the board's
                             own push is along its normal, the drawing friction ~1 N). Not the force across the pen
                             axis: a tilted pen pressed on the board has a part of the board's push across its axis.

  RCM feedback               the measured axis is pulled back onto c: the commanded pose is shifted by the integral
                             of the measured offset (as the RCM error feedback in Sadeghian et al. 2018). The board
                             pushing a tilted pen sideways otherwise moves the axis off c by the arm's compliance.

Above a limit, or on a stop request, the plan time slows down smoothly to a standstill (no velocity jump), as in
pose_runner. Every 10 ms a sample goes into the run log (measured / commanded tip, RCM error, forces): saved as .npz
for plots, summarised in the log.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .pose_runner import BASELINE_S, ContactForceLimiter, TimeScaler, as_T, to_flat
from .rcm import axis_distance
from .rate_limit import CartesianLimiter
from .rcm_plans import RcmPlan

LOG_EVERY = 10              # ticks between run-log samples (10 ms)
NORMAL_FADE = (0.030, 0.060)  # m above the board: force_along "normal" moves the tip along the normal fully below
                             # the first, not at all above the second (smoothly in between): higher up the pen goes
                             # through the hole and its tip passes c, where (tip - c) has no direction
LATE_S = 0.0015             # a tick this long (s) means control packets were lost: the command jumps
LAST_TICKS = 300            # every one of the last ticks is kept in the run log (what led to a reflex)
STATUS_EVERY = 20           # ticks between status callbacks
REST_DQ = 0.005             # rad/s: every joint slower than this (~1.5 mm/s at 0.3 m; joint velocity noise ~1e-3) ...
REST_S = 0.1                # ... for this long: the arm is at rest, the motion may be finished
HOLD_MAX_S = 3.0            # s: finish anyway after holding the last pose this long
DT_CMD = 0.001              # s: the plan advances this much per command (the robot's cycle)
TABLE_DT = 0.001            # s: without force control and RCM feedback the pose depends on the plan time only: it
                            # is computed before the motion for every ms (the 1 kHz loop then only looks it up)


@dataclass
class Safety:
    max_axial_n: float = 4.0         # force along the pen axis above its in-air value (see axial_stop)
    force_tau_s: float = 0.03        # forces low-pass filtered for the checks (contact and the estimate are noisy)
    max_lateral_n: float = 6.0       # force in the board plane above its in-air value (tube against the hole)
    max_rcm_mm: float = 2.0          # measured pen axis this far from the hole centre
    rcm_grace_s: float = 0.05        # the RCM error must stay above the limit this long (one noisy tick is no stop)
    rcm_gain: float = 20.0           # 1/s: RCM feedback (0: off)
    rcm_max_corr_mm: float = 2.0     # the RCM feedback shifts the pose at most this far
    max_start_jump_mm: float = 2.0   # the first command this far from the robot's commanded pose: stop, no move
    max_start_off_mm: float = 20.0   # ... or this far from the measured one (a stale pose; sag is a few mm)
    max_start_jump_deg: float = 5.0
    rcm_tau_s: float = 0.05          # the measured RCM error is low-pass filtered for the feedback (noise)
    rcm_omega: float = 30.0          # rad/s: the feedback shift follows through a critically damped 2nd-order
                                     #   filter, so the commanded pose has no velocity / acceleration steps


def axial_stop(push_n: float) -> float:
    """The force stop along the pen for a set drawing force: 3 N above it, at least 4 N."""
    return max(4.0, float(push_n) + 3.0)


@dataclass
class RunLog:
    t: list = field(default_factory=list)
    plan_t: list = field(default_factory=list)
    tip: list = field(default_factory=list)            # measured tip (base frame, m)
    target: list = field(default_factory=list)         # commanded tip
    rcm_mm: list = field(default_factory=list)
    axial_n: list = field(default_factory=list)
    lateral_n: list = field(default_factory=list)
    lift_offset_mm: list = field(default_factory=list)
    rcm_corr_mm: list = field(default_factory=list)      # shift of the commanded pose by the RCM feedback
    stroke: list = field(default_factory=list)
    events: list = field(default_factory=list)           # "t s: what happened" (a stop and why; at rest)
    late: list = field(default_factory=list)             # (t, period ms) of ticks longer than LATE_S
    limited: list = field(default_factory=list)          # t of ticks where the rate limiter changed the command
    last: deque = field(default_factory=lambda: deque(maxlen=LAST_TICKS))   # every tick at the end: t, period,
                                                         #   commanded tip (3), measured tip (3), commanded R (9),
                                                         #   control_command_success_rate (robot: share of our
                                                         #   commands that arrived in time, last 100 ms),
                                                         #   our computing time (s, readOnce -> writeOnce),
                                                         #   time in readOnce (s; ~0: the robot's message was
                                                         #   already waiting), our work after the previous
                                                         #   writeOnce (s: status, live view, run log),
                                                         #   force control shift dz (m), the robot's own
                                                         #   commanded acceleration O_ddP_EE_c (|lin| m/s^2,
                                                         #   |rot| rad/s^2) and joint accelerations ddq_d (7)

    parts: deque = field(default_factory=lambda: deque(maxlen=LAST_TICKS))   # the work after writeOnce per tick:
                                                         #   t, sensing, run log + finish, status, next pose (s)

    def arrays(self) -> dict:
        return {k: np.asarray(list(v)) for k, v in self.__dict__.items()}

    def summary(self) -> str:
        if not self.t:
            return "no samples"
        a = self.arrays()
        err = np.linalg.norm(a["tip"] - a["target"], axis=1) * 1000
        return ("".join(f"{e} | " for e in self.events) + f"{a['t'][-1]:.1f} s | RCM error mean {a['rcm_mm'].mean():.2f} mm, max "
                f"{a['rcm_mm'].max():.2f} mm | tracking error mean {err.mean():.1f} mm, max {err.max():.1f} mm | "
                f"axial force max {a['axial_n'].max():.1f} N, sideways max {a['lateral_n'].max():.1f} N | RCM feedback "
                f"shifted the pose up to {a['rcm_corr_mm'].max():.2f} mm" + (
                    f" | {len(self.late)} late ticks (> {LATE_S * 1000:g} ms, longest "
                    f"{max(ms for _, ms in self.late):.1f} ms, last at {self.late[-1][0]:.2f} s)" if self.late else "")
                + (f" | rate limiter smoothed {len(self.limited)} ticks (first at {self.limited[0]:.2f} s: the robot "
                   f"had gone on by itself after a lost command)" if self.limited else ""))


def pose_table(plan: RcmPlan) -> np.ndarray:
    """The commanded pose for plan time k * TABLE_DT, k = 0 .. past the end: rows of R (row-major 9) and p (3) --
    the same poses the loop computes without force control and RCM feedback."""
    n = int(np.ceil(plan.duration / TABLE_DT)) + 2
    tab = np.empty((n, 12))
    for k in range(n):
        tau = min(k * TABLE_DT, plan.duration)
        virt = plan.virtual_at(tau)
        if virt is None:
            pos, R, _ = plan(tau)
        else:
            (u, v, lift), _ = virt
            T = plan.geom.pose(u, v, lift)
            pos, R = T[:3, 3], T[:3, :3]
        tab[k, :9] = np.asarray(R, float).ravel()
        tab[k, 9:] = pos
    return tab


def run_rcm_plan(ctrl_start, plan: RcmPlan, stop_requested, push_n: float | None, safety: Safety = None,
                 on_status=None, settle_s: float = 0.5, runlog: RunLog | None = None,
                 force_gain: float | None = None,
                 force_along: str = "pen") -> tuple[str, RunLog, ContactForceLimiter | None]:
    """Execute `plan` through a Cartesian pose control session (ctrl_start() -> libfranka control object; O_T_EE
    must be the pen tip). runlog: fill this RunLog (the caller keeps it if libfranka raises mid-run).
    push_n None: no force control (dry run). force_gain: m/s per N of the force control along the pen (None: the
    limiter's default, for the compliant Cartesian impedance; a stiff joint controller needs less).
    force_along: "pen" (the force along the pen axis is held, the tip moves along the axis: the drawn point stays)
    or "normal" (the force along the board normal is held, the tip moves along the normal and the pen axis is turned
    to keep passing the hole centre: the drawn point moves by depth x tan(tilt), ~0.05 mm). on_status(t, plan_t, T_measured, info) every
    20 ms with info = dict(axial_n, lateral_n, rcm_mm, stroke, stopping).
    At the end, and after a stop, the last pose is held until the arm is at rest (every joint < REST_DQ for REST_S,
    at most HOLD_MAX_S) before the motion is finished: libfranka rejects finishing while the arm still moves ("Motion
    finished commanded, but the robot is still moving", a compliant arm lags the plan by mm).
    Returns (reason, run log, the force limiter or None). reason: "done", "stopped by the user" or "... STOP: ..."."""
    import pylibfranka as plf
    if force_along not in ("pen", "normal"):
        raise ValueError(f"force_along must be 'pen' or 'normal', not {force_along!r}")
    safety = safety or Safety()
    geom = plan.geom
    c, n_board = geom.c, geom.n_board
    clock = TimeScaler(plan.duration + settle_s)
    limiter = None
    if push_n is not None and push_n > 0:
        limiter = ContactForceLimiter(height=lambda lift: float(lift), normal=1.0, target=push_n,
                                      **({} if force_gain is None else {"gain": force_gain}))
    table = pose_table(plan) if limiter is None and safety.rcm_gain <= 0 else None   # before the motion starts
    ctrl = ctrl_start()
    t, i, reason = 0.0, 0, "done"
    first = True
    air_ax, air_lat, base_ax, base_lat = [], [], None, None
    ax_f = lat_f = 0.0                                          # filtered, above the in-air values
    rcm_over = 0.0
    corr = np.zeros(3)                                          # RCM feedback: shift of the commanded pose (m)
    corr_ref, corr_v, d_f = np.zeros(3), np.zeros(3), None      # its target (integral), rate, filtered error
    log = runlog if runlog is not None else RunLog()
    t_hold, rest_s = None, 0.0                                  # holding the last pose until the arm is at rest
    rate = CartesianLimiter()                                   # libfranka's rate limiter (not in pylibfranka's
                                                                # readOnce / writeOnce path)
    t_written = None                                            # when the last command went out
    m = {}                                                      # what the last robot state showed (sense)

    def sense(state, dt):
        """Measured pose, forces, RCM error, the RCM feedback and the safety checks (may start the stop ramp)."""
        nonlocal base_ax, base_lat, ax_f, lat_f, rcm_over, corr, corr_ref, corr_v, d_f, reason
        T = as_T(state.O_T_EE)
        a = T[:3, 2]                                            # pen direction (tool z, towards the tip)
        F = np.asarray(state.O_F_ext_hat_K, float).ravel()[:3]
        f_ax = abs(float(F @ a))
        f_lat = float(np.linalg.norm(F - (F @ n_board) * n_board))
        if base_ax is None:
            air_ax.append(f_ax), air_lat.append(f_lat)
            if t >= BASELINE_S:
                base_ax, base_lat = float(np.median(air_ax)), float(np.median(air_lat))
        ax_rel = f_ax - (base_ax if base_ax is not None else float(np.median(air_ax)))
        lat_rel = f_lat - (base_lat if base_lat is not None else float(np.median(air_lat)))
        k = min(dt / safety.force_tau_s, 1.0)
        ax_f, lat_f = ax_f + k * (ax_rel - ax_f), lat_f + k * (lat_rel - lat_f)
        ax_rel, lat_rel = ax_f, lat_f
        rcm = axis_distance(T, c) * 1000
        through = clock.tau >= plan.approach_s                  # the free approach above the plate is not checked
        if through and safety.rcm_gain > 0 and clock.t_stop is None and t_hold is None:   # frozen when stopping
            d = c - T[:3, 3]
            d = d - (d @ a) * a                                 # the axis offset from c (across the axis)
            d_f = d if d_f is None else d_f + min(dt / safety.rcm_tau_s, 1.0) * (d - d_f)
            corr_ref += safety.rcm_gain * dt * d_f              # integral: move the axis towards c
            n = float(np.linalg.norm(corr_ref))
            if n > safety.rcm_max_corr_mm / 1000:
                corr_ref *= safety.rcm_max_corr_mm / 1000 / n
        if safety.rcm_gain > 0:                                 # smooth: no velocity / acceleration steps
            w = safety.rcm_omega
            corr_v += dt * (w * w * (corr_ref - corr) - 2 * w * corr_v)
            corr += dt * corr_v
        rcm_over = rcm_over + dt if through and rcm > safety.max_rcm_mm else 0.0

        if clock.t_stop is None:
            why = None
            if stop_requested():
                reason = "stopped by the user"
                clock.stop(t)
            elif base_ax is not None and ax_rel > safety.max_axial_n:
                why = f"{ax_rel:.1f} N along the pen > {safety.max_axial_n:g} N"
            elif base_lat is not None and lat_rel > safety.max_lateral_n:
                why = f"{lat_rel:.1f} N sideways > {safety.max_lateral_n:g} N (pen against the hole edge?)"
            elif rcm_over >= safety.rcm_grace_s:
                why = f"pen axis {rcm:.2f} mm from the hole centre > {safety.max_rcm_mm:g} mm"
            if why:
                reason = f"SAFETY STOP: {why}"
                clock.stop(t)
            if clock.t_stop is not None:
                log.events.append(f"{t:.2f} s: {reason}")
        m.update(T=T, F=F, f_ax=f_ax, ax_rel=ax_rel, lat_rel=lat_rel, rcm=rcm, dq=getattr(state, "dq", None))
        ddP, ddq = getattr(state, "O_ddP_EE_c", None), getattr(state, "ddq_d", None)   # what the robot made of it
        m["robot"] = ((*(np.linalg.norm(np.asarray(ddP, float).reshape(2, 3), axis=1)),) if ddP is not None
                      else (np.nan, np.nan)) + (tuple(float(x) for x in ddq) if ddq is not None else (np.nan,) * 7)

    def pose(t_at, dt):
        """The plan time one step on and the pose to command there, with the forces last sensed:
        (p, R row-major, plan time, plan over, dz)."""
        tau, done = clock.step(t_at, dt)
        tau = min(tau, plan.duration)
        dz = 0.0
        if table is not None:                                   # looked up (linear between the ms)
            x = tau / TABLE_DT
            k = min(int(x), len(table) - 2)
            f = min(x - k, 1.0)
            r0, r1 = table[k:k + 2].tolist()
            q = [a + f * (b - a) for a, b in zip(r0, r1)]
            return tuple(q[9:]), tuple(q[:9]), tau, done, dz
        virt = plan.virtual_at(tau)                             # computed: force control / RCM feedback
        if virt is None:                                        # free approach above the plate
            pos, R, _ = plan(tau)
            Tc = np.eye(4)
            Tc[:3, :3], Tc[:3, 3] = R, pos
        else:
            (u, v, lift), _ = virt
            if limiter is not None and force_along == "normal":
                cos_t = float(-geom.direction(u, v) @ n_board)  # the planned tip height above the board: lift * cos
                dz = float(limiter(lift * cos_t, abs(float(m["F"] @ n_board)), dt))   # > 0: further up the normal
                h0, h1 = NORMAL_FADE                            # the shift fades out smoothly with the height
                x = min(max((lift * cos_t - h0) / (h1 - h0), 0.0), 1.0)
                w = 1.0 - x ** 3 * (10 - 15 * x + 6 * x ** 2)
                # the axis from c through the shifted tip; above h1 exactly the planned pose (the same pose: tip
                # below c), so the switch is seamless and never near c
                Tc = (geom.pose_at_tip(geom.tip(u, v, lift) + w * dz * n_board) if w > 0.0
                      else geom.pose(u, v, lift))
            else:
                if limiter is not None:
                    dz = float(limiter(lift, m["f_ax"], dt))    # > 0: retracted further along the axis
                Tc = geom.pose(u, v, lift + dz)
            Tc[:3, 3] += corr
        q = Tc.tolist()
        return (q[0][3], q[1][3], q[2][3]), (*q[0][:3], *q[1][:3], *q[2][:3]), tau, done, dz

    # Each tick: readOnce -> the rate limiter on the pose computed in advance -> writeOnce, nothing else; the robot
    # drops a command that comes ~0.3 ms late (lab: 10-40 % lost at 0.2-0.3 ms of computing in between). Then,
    # while waiting for the next robot message: sensing, safety, logging, and the pose for the next tick (the
    # forces and checks act one ms later). The plan advances one ms per command.
    pending, finish = None, False
    while True:
        t_call = time.perf_counter()
        state, period = ctrl.readOnce()
        t_read = time.perf_counter()
        after = t_call - t_written if t_written is not None else np.nan   # work after the last writeOnce
        wait = t_read - t_call                  # ~0: the robot's message was already waiting (we were late for it)
        dt = period.to_sec()
        t += dt
        sensed = False
        if pending is None:                                     # the first tick: everything now
            T = as_T(state.O_T_EE)
            p0, R0, _ = plan(0.0)                               # never jump: the plan must start where the arm is
            Tc0 = as_T(state.O_T_EE_c) if hasattr(state, "O_T_EE_c") else T
            for ref, lim_mm, what in ((Tc0, safety.max_start_jump_mm, "commanded"),
                                      (T, safety.max_start_off_mm, "measured")):
                jump_mm = float(np.linalg.norm(np.asarray(p0) - ref[:3, 3]) * 1000)
                jump_deg = float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R0).T @ ref[:3, :3]) - 1) / 2,
                                                              -1, 1))))
                if jump_mm > lim_mm or jump_deg > safety.max_start_jump_deg:
                    cmd = plf.CartesianPose(to_flat(Tc0))       # hold the commanded pose, end the motion
                    cmd.motion_finished = True
                    ctrl.writeOnce(cmd)
                    return (f"SAFETY STOP: the plan starts {jump_mm:.0f} mm / {jump_deg:.0f}° away from the {what} pose "
                            f"(> {lim_mm:g} mm / {safety.max_start_jump_deg:g}°): not moved"), log, limiter
            sense(state, dt)
            sensed = True
            pending = pose(t, dt)
        pw, Rw, tau, done, dz = pending
        n_lim = rate.limited
        Ts = rate.limit_pr(pw, Rw, state)                       # continuous for the robot after a lost command
        cmd = plf.CartesianPose(to_flat(Ts))
        cmd.motion_finished = finish
        calc = time.perf_counter() - t_read
        ctrl.writeOnce(cmd)
        t_written = time.perf_counter()

        # ---- after the command: the robot's next message comes in ~1 ms
        if rate.limited > n_lim and len(log.limited) < 1000:
            log.limited.append(t)
        if i == 0:
            log.events.append(f"rate limiter against {rate.source}")
        if dt > LATE_S and len(log.late) < 1000:
            log.late.append((t, dt * 1000))
        if not sensed:
            sense(state, dt)
        t_sensed = time.perf_counter()
        T = m["T"]
        log.last.append((t, dt, *Ts[:3, 3], *T[:3, 3], *Ts[:3, :3].ravel(),
                         float(getattr(state, "control_command_success_rate", np.nan)), calc, wait, after,
                         dz, *m["robot"]))
        if finish:
            break
        if done:                                                # the plan is over: finish only once at rest
            if t_hold is None:
                t_hold = t
            dq = m["dq"]
            rest_s = rest_s + dt if dq is None or np.max(np.abs(np.asarray(dq, float))) < REST_DQ else 0.0
            finish = rest_s >= REST_S or t - t_hold >= HOLD_MAX_S       # sent with the next command
            if finish:
                log.events.append(f"{t:.2f} s: at rest after holding {t - t_hold:.2f} s" if rest_s >= REST_S
                                  else f"{t:.2f} s: finished after {HOLD_MAX_S:g} s, arm still moving")
        if i % LOG_EVERY == 0:
            log.t.append(t), log.plan_t.append(tau)
            log.tip.append(T[:3, 3].copy()), log.target.append(np.array(pw))
            log.rcm_mm.append(m["rcm"]), log.axial_n.append(m["ax_rel"]), log.lateral_n.append(m["lat_rel"])
            log.lift_offset_mm.append(dz * 1000), log.stroke.append(plan.stroke_at(tau))
            log.rcm_corr_mm.append(float(np.linalg.norm(corr)) * 1000)
        t_logged = time.perf_counter()
        if on_status is not None and i % STATUS_EVERY == 0:
            on_status(t, tau, T, dict(axial_n=m["ax_rel"], lateral_n=m["lat_rel"], rcm_mm=m["rcm"],
                                      stroke=plan.stroke_at(tau), stopping=clock.t_stop is not None))
        t_status = time.perf_counter()
        i += 1
        pending = pose(t + DT_CMD, DT_CMD)                      # the next command, before its robot message comes
        log.parts.append((t, t_sensed - t_written, t_logged - t_sensed, t_status - t_logged,
                          time.perf_counter() - t_status))
    return reason, log, limiter
