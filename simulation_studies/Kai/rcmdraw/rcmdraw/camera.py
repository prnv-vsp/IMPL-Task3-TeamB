"""The one D435 of this process, shared by the live view, the board calibration and the hand-eye calibration
(the camera can be opened only once). Opened on first use; a failed open is retried after a few seconds."""
from __future__ import annotations

import logging
import threading
import time

from .contracts import CameraFrame

_lock = threading.Lock()
_camera = None
_failed: tuple[float, str] | None = None
RETRY_S = 3.0
log = logging.getLogger("rcmdraw.camera")
_last_error = ""


class NotAvailable(RuntimeError):
    pass


def get():
    global _camera, _failed, _last_error
    with _lock:
        if _camera is not None:
            return _camera
        if _failed and time.time() - _failed[0] < RETRY_S:
            raise NotAvailable(_failed[1])
        try:
            from .vision.realsense import RealSenseCamera
            _camera = RealSenseCamera()
            _failed, _last_error = None, ""
            log.info("camera opened: %s, K = %s", _camera.name, _camera.K.round(1).tolist())
            return _camera
        except ImportError:
            _failed = (time.time(), "pyrealsense2 is not installed (requirements-robot.txt).")
        except Exception as exc:
            _failed = (time.time(), str(exc))
        if _failed[1] != _last_error:                   # each new reason once, not every retry
            _last_error = _failed[1]
            log.warning("camera not available: %s", _failed[1])
        raise NotAvailable(_failed[1])


def frame(wait_s: float = 3.0) -> CameraFrame | None:
    """The newest frame; waits up to wait_s for the first one after opening."""
    cam = get()
    end = time.time() + wait_s
    f = cam.read()
    while f is None and time.time() < end:
        time.sleep(0.05)
        f = cam.read()
    return f


def close() -> None:
    global _camera
    with _lock:
        if _camera is not None:
            _camera.close()
            _camera = None
