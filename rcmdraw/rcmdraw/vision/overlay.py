"""Where the drawing will land, drawn into the live camera image: the planned strokes (board mm) go through the board
calibration into the base frame, through the camera pose (robot pose + hand-eye) into the image.

If the calibrations are right, the strokes sit inside the drawing circle on the board, the expected marker centres
(cyan rings) sit on the detected markers, and the hole mark sits on the hole.
"""
from __future__ import annotations

import cv2
import numpy as np

STROKE = (255, 0, 140)       # RGB
CIRCLE = (255, 170, 0)
MARKER = (0, 200, 255)
HOLE = (255, 40, 40)


def project(points_base, K, dist, T_base_camera) -> tuple[np.ndarray, np.ndarray]:
    """(N x 2 pixels, N bool: in front of the camera) for base-frame points."""
    P = np.asarray(points_base, float).reshape(-1, 3)
    T_cb = np.linalg.inv(np.asarray(T_base_camera, float))
    Pc = P @ T_cb[:3, :3].T + T_cb[:3, 3]
    front = Pc[:, 2] > 0.02
    uv = np.zeros((len(P), 2))
    if front.any():
        uv[front] = cv2.projectPoints(Pc[front], np.zeros(3), np.zeros(3), np.asarray(K, float),
                                      None if dist is None else np.asarray(dist, float))[0].reshape(-1, 2)
    return uv, front


def _polyline(img, uv, front, color, th):
    run = []
    for p, f in zip(uv, front):
        if f and np.all(np.abs(p) < 1e5):
            run.append(p)
        elif len(run) > 1:
            cv2.polylines(img, [np.round(run).astype(np.int32).reshape(-1, 1, 2)], False, color, th, cv2.LINE_AA)
            run = []
        else:
            run = []
    if len(run) > 1:
        cv2.polylines(img, [np.round(run).astype(np.int32).reshape(-1, 1, 2)], False, color, th, cv2.LINE_AA)


def draw(image_rgb, K, dist, T_base_camera, board, strokes, circle_centre_mm=None, circle_mm=None,
         hole_centre=None) -> tuple[np.ndarray, int]:
    """Copy of the image with the overlay; returns (image, how many stroke points are inside the image)."""
    out = image_rgb.copy()
    h, w = out.shape[:2]
    th = max(1, round(2 * w / 1280))
    if circle_centre_mm is not None and circle_mm:
        a = np.linspace(0, 2 * np.pi, 97)
        pts = [board.to_base(circle_centre_mm[0] + circle_mm / 2 * np.cos(t),
                             circle_centre_mm[1] + circle_mm / 2 * np.sin(t)) for t in a]
        _polyline(out, *project(pts, K, dist, T_base_camera), CIRCLE, th)
    inside = 0
    for s in strokes:
        pts = [board.to_base(x, y) for x, y in s.points]
        uv, front = project(pts, K, dist, T_base_camera)
        inside += int(np.sum(front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)))
        _polyline(out, uv, front, STROKE, th + 1)
    if getattr(board, "marker_centres_base", None):
        uv, front = project(list(board.marker_centres_base.values()), K, dist, T_base_camera)
        for p, f in zip(uv, front):
            if f:
                cv2.circle(out, tuple(int(v) for v in np.round(p)), 6 * th, MARKER, th, cv2.LINE_AA)
    if hole_centre is not None:
        below = board.to_base(*board.from_base(hole_centre)[:2])
        uv, front = project([hole_centre, below], K, dist, T_base_camera)
        for p, f, size in zip(uv, front, (10 * th, 6 * th)):
            if f:
                c = tuple(int(v) for v in np.round(p))
                cv2.drawMarker(out, c, HOLE, cv2.MARKER_CROSS, size, th, cv2.LINE_AA)
    return out, inside
