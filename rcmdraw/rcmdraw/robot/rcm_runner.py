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

Above a limit, or on a stop request, the plan time slows down smoothly to a standstill (no velocity jump), as in
pose_runner. Every 10 ms a sample goes into the run log (measured / commanded tip, RCM error, forces): saved as .npz
for plots, summarised in the log.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pose_runner import BASELINE_S, ContactForceLimiter, TimeScaler, as_T, to_flat
from .rcm import axis_distance
from .rcm_plans import RcmPlan

LOG_EVERY = 10              # ticks between run-log samples (10 ms)
STATUS_EVERY = 20           # ticks between status callbacks


@dataclass
class Safety:
    max_axial_n: float = 12.0        # force along the pen axis above its in-air value
    max_lateral_n: float = 6.0       # force in the board plane above its in-air value (tube against the hole)
    max_rcm_mm: float = 2.0          # measured pen axis this far from the hole centre
    rcm_grace_s: float = 0.05        # the RCM error must stay above the limit this long (one noisy tick is no stop)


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
    stroke: list = field(default_factory=list)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}

    def summary(self) -> str:
        if not self.t:
            return "no samples"
        a = self.arrays()
        err = np.linalg.norm(a["tip"] - a["target"], axis=1) * 1000
        return (f"{a['t'][-1]:.1f} s | RCM error mean {a['rcm_mm'].mean():.2f} mm, max "
                f"{a['rcm_mm'].max():.2f} mm | tracking error mean {err.mean():.1f} mm, max {err.max():.1f} mm | "
                f"axial force max {a['axial_n'].max():.1f} N, lateral max {a['lateral_n'].max():.1f} N")


def run_rcm_plan(ctrl_start, plan: RcmPlan, stop_requested, push_n: float | None, safety: Safety = None,
                 on_status=None, settle_s: float = 0.5) -> tuple[str, RunLog, ContactForceLimiter | None]:
    """Execute `plan` through a Cartesian pose control session (ctrl_start() -> libfranka control object; O_T_EE
    must be the pen tip). push_n None: no force control (dry run). on_status(t, plan_t, T_measured, info) every
    20 ms with info = dict(axial_n, lateral_n, rcm_mm, stroke, stopping).
    Returns (reason, run log, the force limiter or None). reason: "done", "stopped by the user" or "... STOP: ..."."""
    import pylibfranka as plf
    safety = safety or Safety()
    geom = plan.geom
    c, n_board = geom.c, geom.n_board
    clock = TimeScaler(plan.duration + settle_s)
    limiter = None
    if push_n is not None and push_n > 0:
        limiter = ContactForceLimiter(height=lambda lift: float(lift), normal=1.0, target=push_n)
    ctrl = ctrl_start()
    t, i, reason = 0.0, 0, "done"
    air_ax, air_lat, base_ax, base_lat = [], [], None, None
    rcm_over = 0.0
    log = RunLog()
    while True:
        state, period = ctrl.readOnce()
        dt = period.to_sec()
        t += dt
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
        rcm = axis_distance(T, c) * 1000
        through = clock.tau >= plan.approach_s                  # the free approach above the plate is not checked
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

        tau, done = clock.step(t, dt)
        tau = min(tau, plan.duration)
        virt = plan.virtual_at(tau)
        dz = 0.0
        if virt is None:                                        # free approach above the plate
            pos, R, _ = plan(tau)
            Tc = np.eye(4)
            Tc[:3, :3], Tc[:3, 3] = R, pos
        else:
            (u, v, lift), _ = virt
            if limiter is not None:
                dz = float(limiter(lift, f_ax, dt))             # > 0: retracted further along the axis
            Tc = geom.pose(u, v, lift + dz)
        cmd = plf.CartesianPose(to_flat(Tc))
        cmd.motion_finished = done
        ctrl.writeOnce(cmd)

        if i % LOG_EVERY == 0:
            log.t.append(t), log.plan_t.append(tau)
            log.tip.append(T[:3, 3].copy()), log.target.append(Tc[:3, 3].copy())
            log.rcm_mm.append(rcm), log.axial_n.append(ax_rel), log.lateral_n.append(lat_rel)
            log.lift_offset_mm.append(dz * 1000), log.stroke.append(plan.stroke_at(tau))
        if on_status is not None and i % STATUS_EVERY == 0:
            on_status(t, tau, T, dict(axial_n=ax_rel, lateral_n=lat_rel, rcm_mm=rcm, stroke=plan.stroke_at(tau),
                                      stopping=clock.t_stop is not None))
        i += 1
        if done:
            break
    return reason, log, limiter
