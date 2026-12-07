"""TCP (pen tip) calibration by pivoting about a fixed point, as on a UR robot ("4-point TCP"). Read only.

You hand-guide the FR3 so that the pen tip sits on ONE fixed sharp point (e.g. a corner of the board) and record
the pose there several times, each time with the tool tilted a different way. The tip stays on the point, the
flange moves around it, so every recorded flange pose (R_i, p_i) satisfies

    R_i t + p_i = c        t = flange -> tip in the flange frame (what we want), c = the point in the base frame

Stacked for all poses: [R_i  -I] [t; c] = -p_i, solved by least squares. The residual per pose shows how well the
tip stayed on the point.

    .venv/bin/python -m rcmdraw.robot.tcp_pivot 172.16.0.2                  # record poses, then solve
    .venv/bin/python -m rcmdraw.robot.tcp_pivot --resolve config/tcp_pivot_calibration.local.yaml
    .venv/bin/python -m rcmdraw.robot.tcp_pivot --selftest                  # no robot: synthetic poses

Recording (Desk: FCI on; no other FCI program running, e.g. close the UI's robot connection):
  * guide the arm by hand (pilot / wrist guiding buttons), put the pen tip exactly on the corner, let go, hold still
  * Enter = record this pose,  u = undo the last one,  s = solve now,  q = quit (solves if there are enough poses)
  * at least 4 poses, better 6-8: straight down, then tilted ~20-40 deg towards +x, -x, +y, -y (tilts about
    DIFFERENT axes; turning only about the pen axis does not tell the length)
The flange pose comes from the robot state: O_T_F = O_T_EE * inv(F_T_EE), so it does not depend on the end effector
set in Desk. Result: the offset in the flange frame, the pen length along the flange z axis (= the setup's
pen.length_mm, flange face -> tip), its sideways offset, and the corner point. Saved to
config/tcp_pivot_calibration.local.yaml (not tracked); --save-setup also writes pen.length_mm and
pen.tip_offset_mm into this PC's config/rcm_setup.local.yaml. The app does the same in Calibration -> TCP.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

MIN_POSES = 4
STILL_MM = 0.5            # the flange may move at most this much during one recording
SAMPLES = 50              # read_once samples averaged per pose (~0.1-0.3 s)
MIN_SPREAD_DEG = 20.0     # warn if the orientations are closer than this (length badly determined)
OUT = Path(__file__).resolve().parents[2] / "config" / "tcp_pivot_calibration.local.yaml"


# ----------------------------------------------------------------------------- maths
def solve_pivot(R: np.ndarray, p: np.ndarray) -> dict:
    """R (N,3,3), p (N,3): flange poses in the base frame. Returns t (flange -> tip, flange frame), c (base),
    residuals (N,) in m, and the smallest singular value of the system (0: orientations do not determine t)."""
    N = len(R)
    A = np.zeros((3 * N, 6))
    b = np.zeros(3 * N)
    for i in range(N):
        A[3 * i:3 * i + 3, :3] = R[i]
        A[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -p[i]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    t, c = x[:3], x[3:]
    tips = np.einsum("nij,j->ni", R, t) + p
    return {"t": t, "c": c, "residuals": np.linalg.norm(tips - c, axis=1),
            "sigma_min": float(np.linalg.svd(A, compute_uv=False)[-1])}


def orientation_spread_deg(R: np.ndarray) -> float:
    """Largest angle between any two recorded orientations."""
    best = 0.0
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            cos = (np.trace(R[i].T @ R[j]) - 1) / 2
            best = max(best, float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    return best


def warnings(r: dict, R) -> list[str]:
    """What is doubtful about a solution (solve_pivot) from the orientations R."""
    t, res, out = r["t"], r["residuals"], []
    spread = orientation_spread_deg(np.asarray(R))
    if spread < MIN_SPREAD_DEG:
        out.append(f"The orientations are only {spread:.0f} deg apart: tilt more (20-40 deg, different directions), "
                    "the length is badly determined.")
    if r["sigma_min"] < 0.05:
        out.append("The poses do not determine the offset (tilted about one axis only?). Add tilts about another "
                   "axis.")
    far = [i + 1 for i, e in enumerate(res) if e > max(3 * np.median(res), 0.002)]
    if far:
        out.append(f"Pose {', '.join(map(str, far))} far off the point: the tip slipped? Remove it and record again.")
    if np.hypot(t[0], t[1]) > 0.002:
        out.append("The tip is more than 2 mm off the flange axis: check that the pen sits straight in the tool.")
    return out


def report(R, p, names=None) -> dict:
    r = solve_pivot(R, p)
    t, c, res = r["t"], r["c"], r["residuals"]
    spread = orientation_spread_deg(R)
    print("\n================ TCP pivot calibration ================")
    print(f"{len(R)} poses, orientations up to {spread:.0f} deg apart")
    for i, e in enumerate(res):
        flag = "   <- far off: the tip slipped? undo and record again" if e > max(3 * np.median(res), 0.002) else ""
        print(f"  pose {i + 1}{'' if names is None else ' ' + names[i]}: tip {e * 1e3:5.2f} mm from the point{flag}")
    print(f"RMS {np.sqrt(np.mean(res ** 2)) * 1e3:.2f} mm, max {res.max() * 1e3:.2f} mm")
    print(f"\nFlange -> tip (flange frame) [mm]:  x {t[0] * 1e3:+8.2f}   y {t[1] * 1e3:+8.2f}   z {t[2] * 1e3:+8.2f}")
    print(f"  pen length along the flange z axis (setup pen.length_mm): {t[2] * 1e3:.1f} mm")
    print(f"  sideways offset from the flange axis: {np.hypot(t[0], t[1]) * 1e3:.2f} mm, "
          f"distance flange -> tip {np.linalg.norm(t) * 1e3:.1f} mm")
    print(f"Point touched (base frame) [m]: [{c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f}]")
    for w in warnings(r, R):
        print("WARNING:", w)
    return r


# ----------------------------------------------------------------------------- robot (read only)
def _T(x) -> np.ndarray:
    a = np.asarray(x, float).ravel()
    T = a.reshape(4, 4, order="F")                         # libfranka: column-major
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        T = a.reshape(4, 4)
    return T


def flange_pose(state) -> np.ndarray:
    """O_T_F = O_T_EE * inv(F_T_EE): the flange, whatever end effector Desk or set_EE has set."""
    return _T(state.O_T_EE) @ np.linalg.inv(_T(state.F_T_EE))


def _avg_pose(Ts):
    p = np.array([T[:3, 3] for T in Ts])
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt     # closest rotation to the mean
    spread = float(np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    return R, p.mean(axis=0), spread


def pose_from_states(states) -> tuple[np.ndarray, np.ndarray, float]:
    """(R, p, spread m) of the flange averaged over robot states taken while the arm stands still."""
    return _avg_pose([flange_pose(s) for s in states])


def record(ip: str) -> tuple[list, list]:
    import pylibfranka as fr
    print(f"Connecting to the robot at {ip} (read only, it will not move) ...")
    try:
        robot = fr.Robot(ip, fr.RealtimeConfig.kIgnore)
    except Exception as e:
        sys.exit(f"Could not connect to {ip}: {e}\nFCI on in Desk? No other FCI program (UI robot connection) running?")
    Rs, ps = [], []
    print(__doc__.split("Recording")[1].split("The flange pose")[0])
    while True:
        T = flange_pose(robot.read_once())
        key = input(f"[{len(Rs)} poses] flange at {np.round(T[:3, 3], 4).tolist()}  "
                    "Enter = record, u = undo, s = solve, q = quit: ").strip().lower()
        if key == "u":
            if Rs:
                Rs.pop(), ps.pop()
                print("  last pose removed")
            continue
        if key in ("s", "q"):
            if len(Rs) >= MIN_POSES:
                report(np.array(Rs), np.array(ps))
            else:
                print(f"  need at least {MIN_POSES} poses to solve")
            if key == "q":
                return Rs, ps
            continue
        Ts = []
        for _ in range(SAMPLES):
            Ts.append(flange_pose(robot.read_once()))
            time.sleep(0.004)
        R, p, spread = _avg_pose(Ts)
        if spread * 1e3 > STILL_MM:
            print(f"  the arm moved {spread * 1e3:.1f} mm while recording: hold still and press Enter again")
            continue
        if Rs and min(np.degrees(np.arccos(np.clip((np.trace(R.T @ Q) - 1) / 2, -1, 1))) for Q in Rs) < 5:
            print("  note: almost the same orientation as an earlier pose (< 5 deg): tilt it differently")
        Rs.append(R)
        ps.append(p)
        print(f"  pose {len(Rs)} recorded")
        if len(Rs) >= MIN_POSES:
            r = solve_pivot(np.array(Rs), np.array(ps))
            print(f"  so far: pen length {r['t'][2] * 1e3:.1f} mm, RMS {np.sqrt(np.mean(r['residuals'] ** 2)) * 1e3:.2f} mm")


# ----------------------------------------------------------------------------- files
def save(path: Path, Rs, ps, r) -> None:
    import yaml
    t, c = r["t"], r["c"]
    out = {
        "method": "pivot about a fixed point (UR-style TCP calibration), flange poses from O_T_EE * inv(F_T_EE)",
        "flange_to_tip_m": [float(v) for v in t],
        "pen_length_mm": float(t[2] * 1e3),
        "sideways_offset_mm": float(np.hypot(t[0], t[1]) * 1e3),
        "point_base_m": [float(v) for v in c],
        "residuals_mm": [float(e * 1e3) for e in r["residuals"]],
        "rms_mm": float(np.sqrt(np.mean(r["residuals"] ** 2)) * 1e3),
        "orientation_spread_deg": orientation_spread_deg(np.array(Rs)),
        "poses": [{"R": np.asarray(R).tolist(), "p": np.asarray(p).tolist()} for R, p in zip(Rs, ps)],
        "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"\nSaved {path}")


def load_poses(path: Path):
    import yaml
    y = yaml.safe_load(Path(path).read_text())
    return [np.array(q["R"], float) for q in y["poses"]], [np.array(q["p"], float) for q in y["poses"]]


def to_setup(setup: dict, t) -> None:
    """The result into the setup: pen.length_mm (along the flange z axis) and pen.tip_offset_mm (x, y)."""
    pen = setup.setdefault("pen", {})
    pen["length_mm"] = round(float(t[2]) * 1e3, 2)
    pen["tip_offset_mm"] = [round(float(t[0]) * 1e3, 2), round(float(t[1]) * 1e3, 2)]


def save_setup_length(t) -> None:
    from .. import config
    setup = config.load_setup()
    to_setup(setup, t)
    config.save_setup(setup)
    print(f"pen.length_mm = {setup['pen']['length_mm']:.2f}, tip_offset_mm = {setup['pen']['tip_offset_mm']} written "
          f"to {config.SETUP_LOCAL}")


# ----------------------------------------------------------------------------- self-test
def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.radians(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def selftest(seed=0) -> bool:
    rng = np.random.default_rng(seed)
    t_true, c_true = np.array([0.0008, -0.0005, 0.3500]), np.array([0.45, -0.30, 0.02])
    down = np.diag([1.0, -1.0, -1.0])                     # flange z pointing down
    tilts = [(None, 0), ((1, 0, 0), 30), ((1, 0, 0), -30), ((0, 1, 0), 30), ((0, 1, 0), -30), ((1, 1, 0), 25)]
    Rs, ps = [], []
    for axis, deg in tilts:
        R = down if axis is None else _rot(axis, deg) @ down
        R = R @ _rot((0, 0, 1), rng.uniform(-90, 90))       # any turn about the tool axis
        Rs.append(R)
        ps.append(c_true - R @ t_true + rng.normal(0, 0.0003, 3))   # 0.3 mm noise: hand placement
    r = report(np.array(Rs), np.array(ps))
    err_t, err_c = np.linalg.norm(r["t"] - t_true) * 1e3, np.linalg.norm(r["c"] - c_true) * 1e3
    print(f"\nselftest: offset error {err_t:.2f} mm, point error {err_c:.2f} mm (0.3 mm noise per pose)")
    one_axis = solve_pivot(np.array([down @ _rot((0, 0, 1), a) for a in (0, 60, 120, 180)]),
                           np.array([c_true - down @ _rot((0, 0, 1), a) @ t_true for a in (0, 60, 120, 180)]))
    ok = err_t < 1.5 and err_c < 1.5 and one_axis["sigma_min"] < 0.05
    print(f"  turning only about the pen axis is flagged as undetermined: {one_axis['sigma_min'] < 0.05}")
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ip", nargs="?", default="172.16.0.2", help="robot IP (FCI)")
    ap.add_argument("--out", type=Path, default=OUT, help="where to save the poses and the result")
    ap.add_argument("--resolve", type=Path, help="solve again from a saved file, no robot")
    ap.add_argument("--save-setup", action="store_true",
                    help="write the result into this PC's config/rcm_setup.local.yaml (pen.length_mm, tip_offset_mm)")
    ap.add_argument("--selftest", action="store_true", help="no robot: synthetic poses, checks the maths")
    a = ap.parse_args(argv)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    Rs, ps = load_poses(a.resolve) if a.resolve else record(a.ip)
    if len(Rs) < MIN_POSES:
        sys.exit(f"{len(Rs)} poses: need at least {MIN_POSES}, nothing saved")
    r = report(np.array(Rs), np.array(ps)) if a.resolve else solve_pivot(np.array(Rs), np.array(ps))
    if not a.resolve:
        save(a.out, Rs, ps, r)
    if a.save_setup:
        save_setup_length(r["t"])


if __name__ == "__main__":
    main()
