"""Camera vs robot, live: which calibration is wrong?

Two independent ways to the same numbers:

  camera   the board markers' centres from the image alone (pixels + intrinsics + marker size, solvePnP): distance
           from the lens, the markers' spacing, the board plane in the camera frame. No robot, no hand-eye.
  robot    the lens from the joint angles (robot pose) + the hand-eye calibration, the board plane from the board
           calibration in use (touched or camera). For each marker: how far along the same image ray the board is.

If both agree, the camera calibrations are fine. A ruler decides which one is wrong when they do not: the lens's
height above the board, and the markers' spacing (camera only).
"""
from __future__ import annotations

import itertools

import numpy as np


def _plane(P) -> tuple[np.ndarray, float] | None:
    """Plane n . x + d = 0 through 3+ points, n towards the camera (n . 0 + d > 0, i.e. d > 0), or None."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return None
    m = P.mean(axis=0)
    n = np.linalg.svd(P - m)[2][2]
    d = float(-n @ m)
    return (n, d) if d >= 0 else (-n, -d)


def compare(centres_camera: dict, T_base_camera, T_base_board) -> dict:
    """centres_camera: {id: (3,) m} from calibration.marker_centres_camera; T_base_camera: lens pose from the robot +
    hand-eye; T_base_board: the board frame in use (z = board normal). Distances in mm, angles in degrees."""
    T_bc = np.asarray(T_base_camera, float)
    R, c = T_bc[:3, :3], T_bc[:3, 3]
    Tb = np.asarray(T_base_board, float)
    n, o = Tb[:3, 2], Tb[:3, 3]
    out = {"lens_base_mm": c * 1000, "lens_above_board_robot_mm": float(n @ (c - o)) * 1000,
           "optical_axis_vs_board_normal_robot_deg": float(np.degrees(np.arccos(np.clip(abs(R[:, 2] @ n), 0, 1)))),
           "markers": {}, "spacing_mm": {}}
    for i, p in sorted(centres_camera.items()):
        p = np.asarray(p, float)
        dist = float(np.linalg.norm(p))
        ray = R @ (p / dist)                                   # base frame
        denom = float(n @ ray)
        along = float(n @ (o - c)) / denom if abs(denom) > 1e-6 else float("nan")
        out["markers"][int(i)] = {
            "camera_mm": dist * 1000,                          # image only
            "robot_mm": along * 1000,                          # the board along the same ray, from the robot
            "ratio": dist / along if along > 0 else float("nan"),
            "height_mm": float(n @ (c + R @ p - o)) * 1000,     # the camera's marker above the board in use
        }
    for a, b in itertools.combinations(sorted(centres_camera), 2):
        out["spacing_mm"][(int(a), int(b))] = float(np.linalg.norm(np.asarray(centres_camera[a]) -
                                                                  np.asarray(centres_camera[b]))) * 1000
    pl = _plane(list(centres_camera.values()))
    if pl is not None:
        nc, d = pl
        out["lens_above_board_camera_mm"] = d * 1000               # lens -> the markers' plane, image only
        expected = R.T @ n                                         # the board normal in the camera frame (robot)
        out["board_tilt_camera_vs_robot_deg"] = float(np.degrees(np.arccos(np.clip(abs(nc @ expected), 0, 1))))
        out["optical_axis_vs_board_normal_camera_deg"] = float(np.degrees(np.arccos(np.clip(abs(nc[2]), 0, 1))))
    return out


def verdict(r: dict) -> list[str]:
    """Plain-language reading of compare()."""
    out = []
    ratios = [m["ratio"] for m in r["markers"].values() if np.isfinite(m["ratio"])]
    if ratios:
        k = float(np.median(ratios))
        if abs(k - 1) < 0.05:
            out.append(f"Distances agree (camera / robot = {k:.2f}).")
        else:
            out.append(f"The camera sees the markers {k:.2f}× as far as the robot + hand-eye expect the board. "
                       "Measure the lens's height above the board with a ruler: the side that disagrees with it is "
                       "wrong (camera: marker size / intrinsics / wrong markers; robot: pose or hand-eye).")
    t = r.get("board_tilt_camera_vs_robot_deg")
    if t is not None:
        out.append(f"Board tilt: camera and robot differ by {t:.1f}°" + (" (fine)." if t < 2 else
                   ": the hand-eye rotation or the board calibration's plane is off."))
    return out
