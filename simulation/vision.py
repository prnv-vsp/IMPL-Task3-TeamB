"""Find the hole in a flange-camera image and place it in the robot base frame.

The hole's rim is a circle on the plate's top face. Each rim pixel is turned into a ray from the camera and cut with
the plane of the rim (known from the plate's CAD and the hole calibration's height and normal); a circle fitted to
those points in the plane gives the rim centre. Fitting in the plane, not in the image, avoids the bias of an
ellipse fit (the centre of the imaged ellipse is not the image of the circle's centre under perspective). Many pixels
on a ring give a sub-pixel centre: ~0.5 mm per pixel at 40 cm, a few hundredths of a mm for the centre.

In the sim the rim is marked by a red ring (sim_model._add_hole_plate); on the real plate the same fit works on the
pixels of the hole's edge once they are segmented.
"""
from dataclasses import dataclass

import cv2
import numpy as np

RIM_HEIGHT_OFFSET = 0.0003       # the sim's red ring sits this far above the plate's top face


@dataclass
class RimFit:
    centre: np.ndarray           # rim centre in the base frame (m)
    radius: float                # fitted radius (m)
    pixels: int                  # rim pixels used
    rms: float                   # rms distance of the points from the fitted circle (m)
    uv: np.ndarray               # the pixels used (n, 2)


def red_pixels(img_rgb):
    """(n, 2) pixel coordinates (u, v) of strongly red pixels."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (((h <= 8) | (h >= 172)) & (s >= 170) & (v >= 50)).astype(np.uint8)
    return mask


def backproject(uv, K, T_base_cam, plane_point, plane_normal):
    """Pixels (n, 2) -> points (n, 3) on the plane, base frame. Pixel centres are at +0.5 (OpenGL)."""
    uv = np.asarray(uv, float) + 0.5
    rays = np.linalg.solve(K, np.c_[uv, np.ones(len(uv))].T).T         # camera frame (z forward)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    rays = rays @ R.T
    s = ((plane_point - o) @ plane_normal) / (rays @ plane_normal)
    return o + s[:, None] * rays


def plane_basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def fit_circle(P, plane_point, plane_normal):
    """Least-squares circle (Kasa) through points P in the plane: (centre 3D, radius, rms)."""
    e1, e2 = plane_basis(plane_normal)
    x, y = (P - plane_point) @ e1, (P - plane_point) @ e2
    A = np.c_[x, y, np.ones(len(x))]
    a, b, c = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    cx, cy = a / 2, b / 2
    r = float(np.sqrt(c + cx * cx + cy * cy))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return plane_point + cx * e1 + cy * e2, r, rms


def locate_rim(img_rgb, K, T_base_cam, plane_point, plane_normal, r_expected, r_tol=0.002, min_pixels=20):
    """The rim (red ring) in the image -> RimFit, or None. Picks the connected red region that fits a circle of about
    r_expected (other red things, e.g. the cross drawn on the board, do not), then adds every red pixel near that
    circle (the ring may be cut in pieces by the pen in front of it) and fits again."""
    mask = red_pixels(img_rgb)
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    best = None
    for i in range(1, n):
        vs, us = np.nonzero(labels == i)
        if len(us) < min_pixels:
            continue
        P = backproject(np.c_[us, vs], K, T_base_cam, plane_point, plane_normal)
        c, r, rms = fit_circle(P, plane_point, plane_normal)
        if abs(r - r_expected) < r_tol and (best is None or len(us) > best[0]):
            best = (len(us), c)
    if best is None:
        return None
    vs, us = np.nonzero(mask)
    uv = np.c_[us, vs]
    P = backproject(uv, K, T_base_cam, plane_point, plane_normal)
    near = np.abs(np.linalg.norm(P - best[1], axis=1) - r_expected) < r_tol
    c, r, rms = fit_circle(P[near], plane_point, plane_normal)
    return RimFit(c, r, int(near.sum()), rms, uv[near])


@dataclass
class View:
    uv: np.ndarray               # rim pixels
    K: np.ndarray
    T_base_cam: np.ndarray       # camera pose when the photo was taken (from the arm's joint angles)


def estimate_centre(views, c_guess, n, rim_height, solve_height=True):
    """Hole centre c from one or more photos of its rim -> (c, dh, per-view centres).

    Each view's rim pixels are cut with the rim plane at height rim_height + dh above c_guess along n and fitted with
    a circle. With one view the plane's height must be trusted (dh = 0): an error dh in it shifts the centre by about
    dh * tan(viewing angle). With two views from different directions the centres only agree at the right height,
    so dh is solved for as well (triangulation)."""
    e1, e2 = plane_basis(n)
    xy0, g = [], []
    for v in views:
        cs = []
        for dh in (0.0, 0.001):
            pp = c_guess + (rim_height + dh) * n
            P = backproject(v.uv, v.K, v.T_base_cam, pp, n)
            c, _, _ = fit_circle(P, pp, n)
            cs.append(np.array([(c - c_guess) @ e1, (c - c_guess) @ e2]))
        xy0.append(cs[0])
        g.append((cs[1] - cs[0]) / 0.001)                      # in-plane shift per metre of plane height
    xy0, g = np.array(xy0), np.array(g)
    dh = 0.0
    if solve_height and len(views) >= 2:
        # xy0_v + dh g_v = x for every view: unknowns x (2) and dh
        A = np.zeros((2 * len(views), 3))
        A[0::2, 0], A[1::2, 1] = 1, 1
        A[0::2, 2], A[1::2, 2] = -g[:, 0], -g[:, 1]
        sol, *_ = np.linalg.lstsq(A, xy0.ravel(), rcond=None)
        if np.linalg.cond(A) < 1e3:                            # the views differ enough in direction
            dh = float(sol[2])
    xy = xy0 + dh * g
    x = xy.mean(axis=0)
    per_view = [c_guess + dh * n + p[0] * e1 + p[1] * e2 for p in xy]
    return c_guess + dh * n + x[0] * e1 + x[1] * e2, dh, per_view


def project(points, K, T_base_cam):
    """Base-frame points (n, 3) -> pixels (n, 2)."""
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    pc = (np.asarray(points, float) - o) @ R
    uv = (K @ (pc / pc[:, 2:3]).T).T[:, :2]
    return uv - 0.5


def annotate(img_rgb, fit, K, T_base_cam, plane_normal, believed_rim, true_rim=None, label=""):
    """BGR image: rim pixels used (yellow), fitted circle (green), the calibration's hole (red cross), the estimate
    (green cross) and, in the sim, the true centre (blue dot)."""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    e1, e2 = plane_basis(plane_normal)
    if fit is not None:
        for u, v in fit.uv[::3]:
            out[v, u] = (0, 230, 255)
        a = np.linspace(0, 2 * np.pi, 120)
        ring = fit.centre + fit.radius * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        cv2.polylines(out, [np.round(project(ring, K, T_base_cam)).astype(np.int32)], True, (60, 220, 60), 1,
                      cv2.LINE_AA)
        p = tuple(np.round(project([fit.centre], K, T_base_cam)[0]).astype(int))
        cv2.drawMarker(out, p, (60, 220, 60), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
    p = tuple(np.round(project([believed_rim], K, T_base_cam)[0]).astype(int))
    cv2.drawMarker(out, p, (40, 40, 230), cv2.MARKER_TILTED_CROSS, 24, 1, cv2.LINE_AA)
    if true_rim is not None:
        p = tuple(np.round(project([true_rim], K, T_base_cam)[0]).astype(int))
        cv2.circle(out, p, 3, (230, 120, 30), -1, cv2.LINE_AA)
    cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(out, "red x: calibration   green +: vision   blue: true (sim)", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return out
