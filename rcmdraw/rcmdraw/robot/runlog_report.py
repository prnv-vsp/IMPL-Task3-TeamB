"""What happened in a drawing run: python -m rcmdraw.robot.runlog_report logs/runs/draw-....npz [seconds before the end]

Prints the run log (saved by jobs.run_draw) around its end, every 0.1 s: plan time, stroke, pen axis from the hole
centre, commanded vs measured tip (and whether the lag is along the motion or sideways), forces, RCM feedback.
Tells a controller lag (tracking error along the motion, no sideways force) from the pen touching the hole's edge
(sideways force rising, the pen pushed away from the commanded axis)."""
import sys

import numpy as np

WAITING_MS = 0.05           # readOnce returned faster: the robot's message was waiting for us (we were late)
SLOW_AFTER_MS = 0.8         # work after writeOnce this long leaves too little of the 1 ms cycle


def report(path: str, window_s: float = 3.0) -> str:
    d = np.load(path, allow_pickle=True)
    t, tip, target = d["t"], d["tip"], d["target"]
    lines = [f"{path}", f"reason: {d['reason']}"]
    if "events" in d.files and len(d["events"]):
        lines += [f"event: {e}" for e in d["events"]]
    if not len(t):
        return "\n".join(lines + ["no samples"])
    vel = np.gradient(target, t, axis=0)                     # commanded tip velocity
    err = (tip - target) * 1000
    lines.append(f"{len(t)} samples, {t[-1]:.2f} s; showing the last {window_s:g} s every 0.1 s")
    lines.append("   t    plan_t stroke  rcm_mm  speed_mm/s  lag_mm  along_mm  side_mm  axial_N  side_N  corr_mm")
    k_prev = -1e9
    for k in np.flatnonzero(t >= t[-1] - window_s):
        if t[k] - k_prev < 0.1 - 1e-9 and k != len(t) - 1:
            continue
        k_prev = t[k]
        v = vel[k]
        sp = np.linalg.norm(v)
        along = float(err[k] @ v / sp) if sp > 1e-6 else 0.0
        side = float(np.sqrt(max(np.linalg.norm(err[k]) ** 2 - along ** 2, 0.0)))
        lines.append(f"{t[k]:6.2f} {d['plan_t'][k]:7.2f} {int(d['stroke'][k]):5d} {d['rcm_mm'][k]:7.2f} "
                     f"{sp * 1000:10.1f} {np.linalg.norm(err[k]):7.2f} {along:8.2f} {side:8.2f} "
                     f"{d['axial_n'][k]:8.2f} {d['lateral_n'][k]:7.2f} {d['rcm_corr_mm'][k]:8.2f}")
    lines += ticks(d)
    return "\n".join(lines)


def ticks(d, n: int = 40) -> list[str]:
    """Timing and the command of the last ticks (run logs from 14 Dec on): a lost control packet makes a tick
    2+ ms long; the command then jumps, which the robot sees as an acceleration step (a reflex like
    cartesian_motion_generator_acceleration_discontinuity). Acceleration of the commanded tip per tick (m/s^2,
    Franka's limit 13) and of its rotation (rad/s^2, limit 25), both as the robot computes it: 1 ms per command."""
    out = []
    if "late" in d:
        late = np.asarray(d["late"])
        out.append(f"late ticks (> 1.5 ms): {len(late)}" + (
            f", longest {late[:, 1].max():.1f} ms, at " + ", ".join(f"{t:.2f} s ({ms:.1f} ms)" for t, ms in late[-8:])
            if len(late) else ""))
    if "last" not in d or len(d["last"]) < 4:
        return out
    L = np.asarray(d["last"], float)
    t, per = L[:, 0], L[:, 1] * 1000
    P = L[:, 2:5]
    R = L[:, 8:17].reshape(-1, 3, 3)
    acc = np.r_[np.nan, np.nan, np.linalg.norm(np.diff(P, 2, axis=0), axis=1) / 1e-6]

    def angle(A, B):
        return np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))
    w = np.array([angle(R[k + 1], R[k]) for k in range(len(R) - 1)]) / 1e-3
    alpha = np.r_[np.nan, np.nan, np.abs(np.diff(w)) / 1e-3]
    rate = L[:, 17] if L.shape[1] > 17 else np.full(len(L), np.nan)   # older logs: not recorded
    calc = L[:, 18] * 1000 if L.shape[1] > 18 else np.full(len(L), np.nan)
    wait = L[:, 19] * 1000 if L.shape[1] > 19 else np.full(len(L), np.nan)
    after = L[:, 20] * 1000 if L.shape[1] > 20 else np.full(len(L), np.nan)
    out.append(f"last {len(L)} ticks: period max {per.max():.1f} ms; commanded acceleration max "
               f"{np.nanmax(acc):.2f} m/s^2 (limit 13), rotation max {np.nanmax(alpha):.1f} rad/s^2 (limit 25)"
               + (f"; command success rate min {np.nanmin(rate):.3f} (1 = no packet lost)"
                  if np.isfinite(rate).any() else "")
               + (f"; our computing time per tick max {np.nanmax(calc):.2f} ms, median {np.nanmedian(calc):.3f} ms"
                  if np.isfinite(calc).any() else "")
               + (f"; work after writeOnce max {np.nanmax(after):.2f} ms; the robot's message already waiting "
                  f"(readOnce < {WAITING_MS:g} ms) in {int(np.sum(wait < WAITING_MS))} ticks"
                  if np.isfinite(after).any() else ""))
    has_robot = L.shape[1] > 30
    dz = L[:, 21] * 1e6 if has_robot else np.full(len(L), np.nan)                   # µm
    r_acc = L[:, 22] if has_robot else np.full(len(L), np.nan)
    r_alpha = L[:, 23] if has_robot else np.full(len(L), np.nan)
    ddq = L[:, 24:31] if has_robot else np.full((len(L), 7), np.nan)
    djerk = np.r_[np.zeros((1, 7)), np.abs(np.diff(ddq, axis=0)) / 1e-3]          # rad/s^3 per joint
    jmax = np.nanmax(djerk, axis=1) if np.isfinite(ddq).any() else np.full(len(L), np.nan)
    v = np.r_[np.nan, np.linalg.norm(np.diff(P, axis=0), axis=1) / 1e-3]
    k_acc = int(np.nanargmax(acc))
    out.append(f"largest commanded acceleration (ours) {acc[k_acc]:.3f} m/s^2 at t = {t[k_acc]:.3f} s "
               f"({len(L) - 1 - k_acc} ticks before the end)")
    if np.isfinite(r_acc).any():
        k1, k2 = int(np.nanargmax(r_acc)), int(np.nanargmax(r_alpha))
        out.append(f"ROBOT's commanded acceleration O_ddP_EE_c: max {r_acc[k1]:.3f} m/s^2 at t = {t[k1]:.3f} s "
                   f"({len(L) - 1 - k1} before the end), rotation max {r_alpha[k2]:.3f} rad/s^2 at t = {t[k2]:.3f} s")
    if np.isfinite(jmax).any():
        k3 = int(np.nanargmax(jmax))
        j = int(np.nanargmax(djerk[k3]))
        out.append(f"ROBOT's joint accelerations ddq_d: max |ddq_d| {np.nanmax(np.abs(ddq)):.3f} rad/s^2; largest "
                   f"step {djerk[k3, j] * 1e-3:.4f} rad/s^2 in one tick (joint {j + 1}) at t = {t[k3]:.3f} s "
                   f"({len(L) - 1 - k3} before the end); last tick ddq_d = "
                   + " ".join(f"{x:+.3f}" for x in ddq[-1]))
    if "parts" in d and len(d["parts"]) and np.isfinite(after).any():
        W = np.asarray(d["parts"], float)                    # t, sensing, run log, status, next pose (s)
        idx = {round(float(x), 6): j for j, x in enumerate(W[:, 0])}
        slow = [k for k in range(1, len(L)) if after[k] > SLOW_AFTER_MS]
        out.append(f"work after writeOnce over {SLOW_AFTER_MS:g} ms in {len(slow)} of the last {len(L)} ticks"
                   + (":" if slow else ""))
        for k in sorted(slow, key=lambda k: -after[k])[:6]:
            j = idx.get(round(float(t[k - 1]), 6))           # after[k]: the work after the command of tick k-1
            if j is None:
                continue
            ms = W[j, 1:] * 1000
            out.append(f"  after the command at t = {t[k - 1]:.3f} s: {after[k]:.2f} ms = sensing {ms[0]:.2f}, run log "
                       f"{ms[1]:.2f}, status to the UI {ms[2]:.2f}, next pose {ms[3]:.2f}, outside our code "
                       f"{after[k] - ms.sum():.2f} ms")
    if np.isfinite(dz).any():
        out.append(f"force control shift dz: last 300 ticks {np.nanmin(dz):+.1f} .. {np.nanmax(dz):+.1f} µm, "
                   f"largest step {np.nanmax(np.abs(np.diff(dz))):.3f} µm per tick")
    out.append("     t    per_ms  speed_mm/s  acc_m/s2  rot_acc  lag_mm  success  calc_ms  wait_ms  after_ms   dz_um  "
               "rob_acc  rob_rot  ddq_step")
    def row(k):
        return (f"{t[k]:9.3f} {per[k]:6.2f} {v[k] * 1000:11.3f} {acc[k]:9.3f} {alpha[k]:8.2f} "
                f"{np.linalg.norm(L[k, 5:8] - P[k]) * 1000:7.2f} {rate[k]:8.3f} {calc[k]:8.3f} {wait[k]:8.3f} "
                f"{after[k]:9.3f} {dz[k]:7.1f} {r_acc[k]:8.3f} {r_alpha[k]:8.3f} {jmax[k] * 1e-3:9.4f}")
    shown = set(range(max(len(L) - n, 0), len(L)))
    marks = {k_acc: "our largest acceleration"}
    if np.isfinite(r_acc).any():
        marks.setdefault(int(np.nanargmax(r_acc)), "the robot's largest acceleration")
    if np.isfinite(jmax).any() and np.nanmax(jmax) > 0:
        marks.setdefault(int(np.nanargmax(jmax)), "the robot's largest joint acceleration step")
    for k0, what in sorted(marks.items()):
        ks = [k for k in range(max(k0 - 3, 0), min(k0 + 4, len(L))) if k not in shown]
        if ks:
            out.append(f"  around {what} (t = {t[k0]:.3f} s):")
            out += [row(k) + ("  <--" if k == k0 else "") for k in ks]
            shown.update(ks)
    out.append("  the last ticks:")
    for k in range(max(len(L) - n, 0), len(L)):
        out.append(row(k) + ("  <--" if k in marks else ""))
    return out


if __name__ == "__main__":
    print(report(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0))
