"""UI demo: plays an RcmPlan back in a background thread (no robot, no physics), so the preview shows what the
pen tip will do. Same status as a robot runner (contracts.RunStatus)."""
from __future__ import annotations

import copy
import logging
import threading
import time

import numpy as np

from ..board import BoardGeometry
from ..contracts import RunStatus
from .rcm_plans import RcmPlan

TICK_S = 0.03
log = logging.getLogger("rcmdraw.simulate")


class PlaybackRunner:
    backend = "demo"

    def __init__(self):
        self._lock = threading.Lock()
        self._status = RunStatus()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.trace: list[list[tuple[float, float]]] = []     # what the pen has drawn (UI mm), one list per contact

    def start_plan(self, plan: RcmPlan, board: BoardGeometry, speed: float = 1.0, name: str = "") -> None:
        if self.status().running:
            raise RuntimeError("A run is already going.")
        self._stop.clear()
        self.trace = []
        with self._lock:
            self._status = RunStatus(state="running", message="starting", log=[f"simulate {name}"])
        self._thread = threading.Thread(target=self._loop, args=(plan, board, speed), daemon=True)
        self._thread.start()

    def status(self) -> RunStatus:
        with self._lock:
            return copy.deepcopy(self._status)

    def stop(self) -> None:
        self._stop.set()

    def _loop(self, plan: RcmPlan, board: BoardGeometry, speed: float):
        t, t_wall, down_before = 0.0, time.monotonic(), False
        while t < plan.duration and not self._stop.is_set():
            time.sleep(TICK_S)
            now = time.monotonic()
            t = min(t + (now - t_wall) * speed, plan.duration)
            t_wall = now
            at = plan.virtual_at(t)
            if at is None:
                self._update(progress=t / plan.duration, message="moving above the hole", tool_xy_mm=None,
                             tool_down=False, force_n=0.0)
                continue
            (u, v, lift), force = at
            x, y = (float(c) for c in board.from_drawing(u, v))
            down = lift <= 1e-4
            if down:
                if not down_before:
                    self.trace.append([])
                self.trace[-1].append((x, y))
            down_before = down
            i = plan.stroke_at(t)
            tilt = np.degrees(plan.geom.tilt(u, v))
            phase = f"stroke {i + 1}" if i >= 0 else ("through the hole" if lift > plan.geom.height / 2 else
                                                      "below the hole")
            self._update(progress=t / plan.duration, stroke_index=max(i, 0), tool_xy_mm=(x, y), tool_down=down,
                         force_n=float(force),
                         message=f"{phase} · tilt {tilt:.1f}° · lift {lift * 1000:.1f} mm · t {t:.1f} s")
        stopped = self._stop.is_set() and t < plan.duration
        log.info("simulation %s at t = %.1f s of %.1f s", "stopped" if stopped else "done", t, plan.duration)
        self._update(state="stopped" if stopped else "done", progress=t / plan.duration if plan.duration else 1.0,
                     message="stopped" if stopped else f"done in {plan.duration:.1f} s (plan time)")

    def _update(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)
