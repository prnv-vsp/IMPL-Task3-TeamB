"""Circle through 3 (or more) points touched with the pen tip: centre, radius and normal in 3D. Read only.

Use it to measure a round feature, e.g. the hole in the plate: hand-guide the pen tip onto 3 points of the hole's
edge, record each, and get the hole centre c and the plate normal. With the pen calibrated (tcp_pivot: flange ->
tip t), each recorded flange pose (R_i, p_i) gives the tip point

    x_i = R_i t + p_i                     (base frame)

3 points: the circle through them (circumcircle). More points: least-squares plane (SVD), then a least-squares
circle in that plane; the residuals show how round / flat the points are.

    .venv/bin/python -m rcmdraw.robot.tip_circle 172.16.0.2                 # pen from the setup (TCP calibration)
    .venv/bin/python -m rcmdraw.robot.tip_circle 172.16.0.2 --pen-length 336.3 --tip-offset -0.56 -1.33
    .venv/bin/python -m rcmdraw.robot.tip_circle --resolve config/tip_circle.local.yaml
    .venv/bin/python -m rcmdraw.robot.tip_circle --selftest                 # no robot: synthetic poses

Recording (Desk: FCI on; no other FCI program running, e.g. the UI's robot connection):
  * guide the arm by hand, put the pen tip on a point of the circle, let go, hold still
  * Enter = record,  u = undo the last one,  s = solve now,  q = quit (solves and saves with 3+ points)
  * spread the points around the circle (about 120 deg apart): 3 points close together give a poor circle
The tip's orientation does not matter (any tilt is fine); only the tip POSITION is used.

The pen: --pen-length (mm, flange face -> tip along the flange z axis) and --tip-offset (x y mm, off that axis),
default from this PC's setup (pen.length_mm, pen.tip_offset_mm, as the TCP calibration saves them).

Result: centre (base frame), radius / diameter, unit normal (pointing up, +z side), per-point residuals. Saved with
the poses to config/tip_circle.local.yaml (not tracked).
The touched circle can be a bigger rim around the hole (e.g. the top of the tripod table): then give the hole's own
diameter with --hole-diameter (the measured diameter is the rim's, it is only written as measured_diameter_mm). --save-hole also writes config/hole_calibration.local.yaml
(format of hole_calibration/README.md) with the centre moved --depth-mm along -normal: the app's c is the centre of
the narrowest section (our plate: its bottom face), so touching the TOP edge needs --depth-mm = plate thickness.
A round tip touching an edge from inside reads the radius smaller by the tip radius; the centre is not affected.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .tcp_pivot import SAMPLES, STILL_MM, _avg_pose, flange_pose, load_poses

MIN_POINTS = 3
OUT = Path(__file__).resolve().parents[2] / "config" / "tip_circle.local.yaml"


# ----------------------------------------------------------------------------- maths
def tip_points(Rs, ps, t) -> np.ndarray:
    """Tip positions (N, 3) in the base frame from flange poses and the flange -> tip offset t."""
    return np.einsum("nij,j->ni", np.asarray(Rs, float), np.asarray(t, float)) + np.asarray(ps, float)


def fit_circle(P) -> dict:
    """Circle through the points P (N >= 3, base frame). 3 points: exact circumcircle. Returns centre, radius,
    normal (unit, +z side), in-plane residuals (distance to the circle, m), out-of-plane residuals (m) and
    `shape` = smallest triangle-height-like measure (m): ~0 means the points are (nearly) on a line."""
    P = np.asarray(P, float)
    if len(P) < 3:
        raise ValueError("need at least 3 points")
    m = P.mean(axis=0)
    U, S, Vt = np.linalg.svd(P - m)
    n = Vt[2] if Vt[2][2] >= 0 else -Vt[2]                 # plane normal, pointing up
    e1 = Vt[0]
    e2 = np.cross(n, e1)
    uv = np.c_[(P - m) @ e1, (P - m) @ e2]
    # circle (u - a)^2 + (v - b)^2 = r^2  <=>  2 a u + 2 b v + k = u^2 + v^2,  k = r^2 - a^2 - b^2  (exact for 3 points)
    A = np.c_[2 * uv, np.ones(len(uv))]
    (a, b, k), *_ = np.linalg.lstsq(A, (uv ** 2).sum(axis=1), rcond=None)
    r = float(np.sqrt(max(k + a * a + b * b, 0.0)))
    c = m + a * e1 + b * e2
    return {"centre": c, "radius": r, "normal": n,
            "residuals": np.linalg.norm(uv - [a, b], axis=1) - r,
            "off_plane": (P - m) @ n,
            "shape": float(S[1] / np.sqrt(len(P)))}       # spread across the best line through the points


def report(P, names=None) -> dict:
    f = fit_circle(P)
    c, r, n = f["centre"], f["radius"], f["normal"]
    print("\n================ Circle through the tip points ================")
    for i, (p, e, z) in enumerate(zip(P, f["residuals"], f["off_plane"])):
        print(f"  point {i + 1}{'' if names is None else ' ' + names[i]}: [{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}] m"
              + ("" if len(P) == 3 else f"   {e * 1e3:+.2f} mm off the circle, {z * 1e3:+.2f} mm off the plane"))
    print(f"Centre (base frame) [m]: [{c[0]:+.5f}, {c[1]:+.5f}, {c[2]:+.5f}]")
    print(f"Radius {r * 1e3:.2f} mm  (diameter {2 * r * 1e3:.2f} mm)")
    print(f"Normal (unit, up): [{n[0]:+.5f}, {n[1]:+.5f}, {n[2]:+.5f}]  "
          f"({np.degrees(np.arccos(np.clip(n[2], -1, 1))):.2f} deg from vertical)")
    if len(P) > 3:
        print(f"RMS {np.sqrt(np.mean(f['residuals'] ** 2)) * 1e3:.2f} mm off the circle, "
              f"{np.sqrt(np.mean(f['off_plane'] ** 2)) * 1e3:.2f} mm off the plane")
    for w in warnings(f, P):
        print("WARNING: " + w)
    return f


def warnings(f, P) -> list[str]:
    out = []
    if f["shape"] < 0.15 * max(f["radius"], 1e-9) or f["radius"] > 10 * np.ptp(P, axis=0).max():
        out.append("the points are nearly on a line: spread them around the circle (~120 deg apart).")
    gaps = _angle_gaps_deg(P, f)
    if gaps.max() > 240:
        out.append(f"all points lie within {360 - gaps.max():.0f} deg of the circle: spread them out, the centre is "
                   "badly determined.")
    if f["radius"] < 0.05:
        out.append(f"small circle: 0.5 mm of placement error tilts the normal by ~"
                   f"{np.degrees(np.arctan(0.0005 / max(f['radius'], 1e-9))):.1f} deg. The centre is fine; for the "
                   "plate normal --board-normal (plate parallel to the board) is more accurate.")
    return out


def _angle_gaps_deg(P, f) -> np.ndarray:
    n, c = f["normal"], f["centre"]
    e1 = (P[0] - c) - n * ((P[0] - c) @ n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = np.sort(np.degrees(np.arctan2((P - c) @ e2, (P - c) @ e1)) % 360)
    return np.diff(np.r_[ang, ang[0] + 360])


# ----------------------------------------------------------------------------- pen + robot (read only)
def pen_offset(length_mm=None, tip_xy_mm=None) -> np.ndarray:
    """Flange -> tip t (m) from the arguments, else from this PC's setup (pen.length_mm, pen.tip_offset_mm)."""
    if length_mm is None or tip_xy_mm is None:
        from .. import config
        pen = config.load_setup().get("pen", {}) or {}
        if length_mm is None:
            length_mm = pen.get("length_mm")
        if tip_xy_mm is None:
            tip_xy_mm = pen.get("tip_offset_mm") or (0.0, 0.0)
    if length_mm is None:
        sys.exit("No pen length: run the TCP calibration (Calibration -> TCP -> Save as pen length) or give "
                 "--pen-length <mm>.")
    return np.array([float(tip_xy_mm[0]), float(tip_xy_mm[1]), float(length_mm)]) / 1000.0


def record(ip: str, t) -> tuple[list, list]:
    import pylibfranka as fr
    print(f"Connecting to the robot at {ip} (read only, it will not move) ...")
    try:
        robot = fr.Robot(ip, fr.RealtimeConfig.kIgnore)
    except Exception as e:
        sys.exit(f"Could not connect to {ip}: {e}\nFCI on in Desk? No other FCI program (UI robot connection) running?")
    print(__doc__.split("Recording")[1].split("The tip's orientation")[0])
    Rs, ps = [], []
    while True:
        T = flange_pose(robot.read_once())
        tip = T[:3, :3] @ t + T[:3, 3]
        key = input(f"[{len(Rs)} points] tip at {np.round(tip, 4).tolist()}  "
                    "Enter = record, u = undo, s = solve, q = quit: ").strip().lower()
        if key == "u":
            if Rs:
                Rs.pop(), ps.pop()
                print("  last point removed")
            continue
        if key in ("s", "q"):
            if len(Rs) >= MIN_POINTS:
                report(tip_points(Rs, ps, t))
            else:
                print(f"  need at least {MIN_POINTS} points")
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
        x = R @ t + p
        if ps and min(np.linalg.norm(x - tip_points([Q], [q], t)[0]) for Q, q in zip(Rs, ps)) < 0.002:
            print("  note: less than 2 mm from an earlier point: is the tip on a new point of the circle?")
        Rs.append(R)
        ps.append(p)
        print(f"  point {len(Rs)} recorded: tip at {np.round(x, 4).tolist()}")
        if len(Rs) >= MIN_POINTS:
            f = fit_circle(tip_points(Rs, ps, t))
            print(f"  so far: centre {np.round(f['centre'], 4).tolist()}, radius {f['radius'] * 1e3:.2f} mm")


# ----------------------------------------------------------------------------- files
def save(path: Path, Rs, ps, t, f) -> None:
    import yaml
    out = {
        "method": "circle through the pen-tip points (tip = R t + p, flange poses from O_T_EE * inv(F_T_EE))",
        "centre_base_m": [float(v) for v in f["centre"]],
        "radius_mm": float(f["radius"] * 1e3),
        "diameter_mm": float(2 * f["radius"] * 1e3),
        "normal_base": [float(v) for v in f["normal"]],
        "points_base_m": [[float(v) for v in x] for x in tip_points(Rs, ps, t)],
        "residuals_mm": [float(e * 1e3) for e in f["residuals"]],
        "flange_to_tip_m": [float(v) for v in t],
        "poses": [{"R": np.asarray(R).tolist(), "p": np.asarray(p).tolist()} for R, p in zip(Rs, ps)],
        "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"\nSaved {path}")


def hole_yaml(f, depth_m: float, uncertainty_mm: float, normal=None, diameter_mm: float | None = None) -> dict:
    """The hole calibration (hole_calibration/README.md): centre moved depth_m along -normal. normal: the plate
    normal to write (default: the circle's). diameter_mm: the hole's diameter to write (the touched circle may be a
    bigger rim around the hole, e.g. a tripod table top); None = not written, the app takes rcm_setup's."""
    n = f["normal"] if normal is None else np.asarray(normal, float) / np.linalg.norm(normal)
    c = f["centre"] - depth_m * n
    out = {"centre_base_m": [float(v) for v in c],
            "plate_normal_base": [float(v) for v in n],
            "uncertainty_mm": float(uncertainty_mm),
            "measured_diameter_mm": round(float(2 * f["radius"] * 1e3), 2),
            "source": f"tip_circle: pen tip on the hole edge, {depth_m * 1e3:.1f} mm down to the narrowest section, "
                      f"normal from the {'circle' if normal is None else 'board calibration'}, "
                      f"{time.strftime('%Y-%m-%d %H:%M:%S')}"}
    if diameter_mm is not None:
        out["diameter_mm"] = float(diameter_mm)
    return out


def board_normal() -> np.ndarray:
    """The board's normal (up) from this PC's board calibration."""
    from .. import config
    b = config.load_board()
    if b is None:
        sys.exit("--board-normal: no board calibration on this PC (Calibration -> Board).")
    n = np.asarray(b.T_base_drawing, float)[:3, 2]
    return n if n[2] >= 0 else -n


def save_hole(f, depth_m: float, uncertainty_mm: float, normal=None, diameter_mm: float | None = None) -> Path:
    import yaml
    from .. import config
    from .rcm import Hole
    d = hole_yaml(f, depth_m, uncertainty_mm, normal, diameter_mm)
    hole = Hole.from_yaml(d, config.load_setup())             # what the app will read: check before writing
    if config.HOLE.exists():
        backup = config.HOLE.with_name(time.strftime("hole_calibration.before_%Y%m%d_%H%M%S.local.yaml"))   # not tracked
        backup.write_text(config.HOLE.read_text())
        print(f"Old hole calibration kept as {backup}")
    config.HOLE.parent.mkdir(parents=True, exist_ok=True)
    config.HOLE.write_text(yaml.safe_dump(d, sort_keys=False))
    c = hole.centre
    print(f"Hole calibration written to {config.HOLE}")
    print(f"  RCM point (base frame) [m]: [{c[0]:+.5f}, {c[1]:+.5f}, {c[2]:+.5f}]   height z = {c[2] * 1e3:.1f} mm")
    print(f"  hole diameter the app uses: {hole.diameter * 1e3:.1f} mm"
          + ("" if diameter_mm is not None else "  (from rcm_setup: give --hole-diameter to set it)"))
    b = None
    try:
        b = config.load_board()
    except Exception as e:                                    # a broken board file must not stop the save
        print(f"  (board calibration not read: {e})")
    if b is not None and b.T_base_drawing is not None:
        x, y, h = b.from_base(c)
        print(f"  height above the board plane: {h * 1e3:.1f} mm, over board point ({x:.1f}, {y:.1f}) mm (UI mm)")
        try:
            mx, my, _ = b.from_base(b.marker_middle_base())
            print(f"  that is {x - mx:+.1f} mm right, {my - y:+.1f} mm up from the middle of the 4 markers")
        except Exception:
            pass
    return config.HOLE


# ----------------------------------------------------------------------------- self-test
def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.radians(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def synthetic(t, c, n, r, angles_deg, rng, noise=0.0):
    """Flange poses whose tips lie on the circle (c, n, r) at the given angles, each with a random tilt."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    e1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    down = np.diag([1.0, -1.0, -1.0])
    Rs, ps = [], []
    for a in np.radians(angles_deg):
        x = c + r * (np.cos(a) * e1 + np.sin(a) * e2) + rng.normal(0, noise, 3)
        R = _rot(rng.normal(size=3), rng.uniform(0, 25)) @ down
        Rs.append(R)
        ps.append(x - R @ t)
    return Rs, ps


def selftest(seed=0) -> bool:
    rng = np.random.default_rng(seed)
    t = np.array([-0.00056, -0.00133, 0.3363])
    c, n, r = np.array([0.42, -0.31, 0.235]), np.array([0.02, -0.015, 1.0]), 0.0105
    n = n / np.linalg.norm(n)
    Rs, ps = synthetic(t, c, n, r, [10, 130, 250], rng)
    f = report(tip_points(Rs, ps, t))
    ok3 = np.linalg.norm(f["centre"] - c) < 1e-6 and abs(f["radius"] - r) < 1e-6 and f["normal"] @ n > 1 - 1e-9
    print(f"\nselftest, 3 exact points: centre error {np.linalg.norm(f['centre'] - c) * 1e3:.4f} mm, "
          f"radius error {abs(f['radius'] - r) * 1e3:.4f} mm -> {'ok' if ok3 else 'FAILED'}")
    Rs, ps = synthetic(t, c, n, r, [0, 60, 120, 180, 240, 300], rng, noise=0.0003)
    f6 = fit_circle(tip_points(Rs, ps, t))
    ok6 = np.linalg.norm(f6["centre"] - c) < 0.0006 and abs(f6["radius"] - r) < 0.0006
    print(f"selftest, 6 points with 0.3 mm noise: centre error {np.linalg.norm(f6['centre'] - c) * 1e3:.2f} mm, "
          f"radius error {abs(f6['radius'] - r) * 1e3:.2f} mm -> {'ok' if ok6 else 'FAILED'}")
    Rs, ps = synthetic(t, c, n, r, [0, 8, 16], rng)
    bunched = warnings(fit_circle(tip_points(Rs, ps, t)), tip_points(Rs, ps, t))
    okw = bool(bunched)
    print(f"selftest, 3 points within 16 deg are flagged: {'ok' if okw else 'FAILED'}")
    h = hole_yaml(f, 0.005, 1.0)
    okh = np.allclose(h["centre_base_m"], c - 0.005 * n, atol=1e-6)
    print(f"selftest, hole centre moved 5 mm down the normal: {'ok' if okh else 'FAILED'}")
    ok = ok3 and ok6 and okw and okh
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ip", nargs="?", default="172.16.0.2", help="robot IP (FCI)")
    ap.add_argument("--pen-length", type=float, help="flange face -> tip along the flange z axis [mm] (default: setup)")
    ap.add_argument("--tip-offset", type=float, nargs=2, metavar=("X", "Y"),
                    help="tip off the flange z axis, flange frame [mm] (default: setup, else 0 0)")
    ap.add_argument("--out", type=Path, default=OUT, help="where to save the points and the result")
    ap.add_argument("--resolve", type=Path, help="solve again from a saved file (its poses), no robot")
    ap.add_argument("--save-hole", action="store_true",
                    help="also write config/hole_calibration.local.yaml (hole centre + plate normal)")
    ap.add_argument("--depth-mm", type=float, default=0.0,
                    help="--save-hole: move the centre this far along -normal (touched the top edge: plate thickness)")
    ap.add_argument("--board-normal", action="store_true",
                    help="--save-hole: use the board calibration's normal as the plate normal (plate parallel to the "
                         "board), not the circle's")
    ap.add_argument("--uncertainty-mm", type=float, default=1.0, help="--save-hole: uncertainty_mm written")
    ap.add_argument("--hole-diameter", type=float, metavar="MM",
                    help="--save-hole: the hole's diameter [mm] to write (the touched circle can be a bigger rim, "
                         "e.g. the tripod table top; default: not written, rcm_setup's is used)")
    ap.add_argument("--selftest", action="store_true", help="no robot: synthetic poses, checks the maths")
    a = ap.parse_args(argv)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    t = pen_offset(a.pen_length, a.tip_offset)
    print(f"Pen: flange -> tip [mm] x {t[0] * 1e3:+.2f}  y {t[1] * 1e3:+.2f}  z {t[2] * 1e3:.2f}")
    Rs, ps = load_poses(a.resolve) if a.resolve else record(a.ip, t)
    if len(Rs) < MIN_POINTS:
        sys.exit(f"{len(Rs)} points: need at least {MIN_POINTS}, nothing saved")
    P = tip_points(Rs, ps, t)
    f = report(P) if a.resolve else fit_circle(P)
    if not a.resolve:
        save(a.out, Rs, ps, t, f)
    if a.save_hole:
        n = None
        if a.board_normal:
            n = board_normal()
            print(f"Plate normal from the board calibration: {np.round(n, 5).tolist()} "
                  f"({np.degrees(np.arccos(np.clip(n @ f['normal'], -1, 1))):.2f} deg from the circle's)")
        save_hole(f, a.depth_mm / 1000.0, a.uncertainty_mm, n, a.hole_diameter)


if __name__ == "__main__":
    main()
