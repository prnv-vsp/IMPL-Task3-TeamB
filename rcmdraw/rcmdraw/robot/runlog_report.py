"""What happened in a drawing run: python -m rcmdraw.robot.runlog_report logs/runs/draw-....npz [seconds before the end]

Prints the run log (saved by jobs.run_draw) around its end, every 0.1 s: plan time, stroke, pen axis from the hole
centre, commanded vs measured tip (and whether the lag is along the motion or sideways), forces, RCM feedback.
Tells a controller lag (tracking error along the motion, no sideways force) from the pen touching the hole's edge
(sideways force rising, the pen pushed away from the commanded axis)."""
import sys

import numpy as np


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
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0))
