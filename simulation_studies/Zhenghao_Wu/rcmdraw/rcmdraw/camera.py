"""The camera of this process, shared by the live view, the board calibration and the hand-eye calibration (one D435:
it can be opened only once). As in EraseBot, the source is chosen in Robot mode:

- "auto": the D435 if it is plugged in and free, else the simulated camera (frame.source says which). While on the
  simulated camera the D435 is tried again every few seconds, so plugging it in switches over by itself.
- "realsense": only the D435.
- "sim": a simulated camera that looks at the ChArUco board (to try the Calibration page without hardware; its
  views do not match the robot pose, so a hand-eye result from it means nothing).

A D435 that stops delivering (unplugged, USB hiccup) is closed and opened again on the next frame.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .contracts import CameraFrame

SOURCES = {"auto": "Auto: D435, else simulated", "realsense": "Intel RealSense D435", "sim": "Simulated camera"}
AUTO_RETRY_S = 5.0              # auto: how often to try the D435 again while on the simulated camera
RETRY_S = 3.0                   # realsense: a failed open is retried after this
SIM_NAME = "Simulated camera (ChArUco board)"

_lock = threading.RLock()
_camera = None                  # the open RealSenseCamera
_sim = None
_failed: tuple[float, str] | None = None
_last_error = ""
log = logging.getLogger("rcmdraw.camera")


class NotAvailable(RuntimeError):
    pass


# ---------------------------------------------------------------- D435
def _hint(error: str) -> str:
    if "No RealSense camera found" in error:
        return ""
    if "busy" in error.lower() or "errno=16" in error:
        return (" Another program has the D435 open: often a second Streamlit app (EraseBot, or rcmdraw on another "
                "port, e.g. this page on 8502 while 8501 still runs). Terminal: fuser -v /dev/video* shows it; "
                "pkill -f 'streamlit run' stops all Streamlit apps, then ./start_rcmdraw.sh.")
    return " Close realsense-viewer or other camera programs."


def get():
    """The open D435 (opened on first use)."""
    global _camera, _failed, _last_error
    with _lock:
        if _camera is not None:
            return _camera
        if _failed and time.time() - _failed[0] < RETRY_S:
            raise NotAvailable(_failed[1])
        try:
            from .vision.realsense import RealSenseCamera
        except ImportError as exc:
            _failed = (time.time(), f"pyrealsense2 is missing ({exc}): run ./setup_pc.sh or ./start_rcmdraw.sh, "
                                    "or .venv/bin/pip install pyrealsense2")
        else:
            try:
                _camera = RealSenseCamera()
                _failed, _last_error = None, ""
                log.info("camera opened: %s, K = %s", _camera.name, _camera.K.round(1).tolist())
                return _camera
            except Exception as exc:           # not plugged in, or another program has it open
                hint = _hint(str(exc))
                _failed = (time.time(), f"{exc}{hint}")
        if _failed[1] != _last_error:          # each new reason once, not every retry
            _last_error = _failed[1]
            log.warning("camera not available: %s", _failed[1])
        raise NotAvailable(_failed[1])


def _realsense_frame(wait_s: float) -> CameraFrame | None:
    global _camera
    cam = get()
    end = time.time() + wait_s
    try:
        f = cam.read()
        while f is None and time.time() < end:
            time.sleep(0.05)
            f = cam.read()
        return f
    except RuntimeError as exc:                # camera lost (unplugged): drop it, open it again next time
        with _lock:
            if _camera is cam:
                _camera = None
        cam.close()
        log.warning("camera lost: %s", exc)
        raise NotAvailable(f"{exc} (unplugged? it is opened again by itself)") from exc


# ---------------------------------------------------------------- simulated camera
class SimCamera:
    """Renders a ChArUco board as the D435 would see it (1280 x 720, its usual intrinsics), from a pose that sways
    slowly, with a little noise."""
    SIZE = (1280, 720)
    K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
    PPS = 80                                   # px per square of the flat board image

    def __init__(self):
        self._target, self._flat, self._rng = None, None, np.random.default_rng(0)

    def _board(self, target):
        if target != self._target:
            import cv2
            margin = self.PPS
            img = target.image(self.PPS, margin)
            self._target, self._flat = target, cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            # flat image px -> board frame (metres): origin at the outer corner of the first square
            s = target.square_mm / 1000 / self.PPS
            self._S = np.array([[s, 0, -margin * s], [0, s, -margin * s], [0, 0, 1]])
        return self._flat

    def read(self, target) -> CameraFrame:
        import cv2
        flat = self._board(target)
        t = time.time()
        w, h = target.squares_x * target.square_mm / 1000, target.squares_y * target.square_mm / 1000
        rvec = np.array([0.25 * np.sin(0.3 * t), 0.25 * np.sin(0.23 * t + 1.0), 0.15 * np.sin(0.17 * t)])
        R = cv2.Rodrigues(rvec)[0]
        dist_m = 0.45 + 0.08 * np.sin(0.11 * t)
        centre = np.array([w / 2, h / 2, 0])
        tvec = np.array([0, 0, dist_m]) - R @ centre        # board centre on the optical axis
        H = self.K @ np.column_stack([R[:, 0], R[:, 1], tvec]) @ self._S
        img = cv2.warpPerspective(flat, H, self.SIZE, flags=cv2.INTER_LINEAR, borderValue=(205, 205, 200))
        noise = self._rng.normal(0, 3, img.shape)
        img = np.clip(img.astype(float) * 0.9 + 15 + noise, 0, 255).astype(np.uint8)
        return CameraFrame(image=img, stamp=t, K=self.K, dist=np.zeros(5), source=SIM_NAME)


def _sim_frame(target) -> CameraFrame:
    global _sim
    if target is None:
        from .handeye import Charuco
        target = Charuco()
    with _lock:
        if _sim is None:
            _sim = SimCamera()
        return _sim.read(target)


# ---------------------------------------------------------------- the one entry point
_auto_failed_at = 0.0


def frame(source: str = "auto", wait_s: float = 3.0, target=None) -> CameraFrame | None:
    """The newest frame from `source` (SOURCES); waits up to wait_s for the D435's first one. target: the ChArUco
    board the simulated camera shows (default: the lab board)."""
    global _auto_failed_at
    if source == "sim":
        return _sim_frame(target)
    if source == "realsense":
        return _realsense_frame(wait_s)
    if source == "auto":
        if time.time() - _auto_failed_at > AUTO_RETRY_S:
            try:
                return _realsense_frame(wait_s)
            except NotAvailable:
                _auto_failed_at = time.time()
        return _sim_frame(target)
    raise NotAvailable(f"Unknown camera {source!r}.")


def is_sim(f: CameraFrame | None) -> bool:
    return f is not None and f.source == SIM_NAME


def close() -> None:
    global _camera
    with _lock:
        if _camera is not None:
            _camera.close()
            _camera = None
