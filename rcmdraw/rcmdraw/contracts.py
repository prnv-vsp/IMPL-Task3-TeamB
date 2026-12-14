"""Interfaces between the team's parts. The UI only talks to these.

    camera ──CameraFrame──► rectify: ArUco ──► board calibration (T_base_drawing)
    hole calibration ──────────────────────► Hole (RCM point c, plate) ── config/hole_calibration.local.yaml
    SVG ──► drawing pipeline ──StrokeList (tool "pen")──► RCM motion plan ──► Runner (sim / FR3)

All board positions are in the UI frame (mm, origin top-left, y down), see rcmdraw.board.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from .board import BoardGeometry
from .drawing.strokes import StrokeList


# ---------------------------------------------------------------- data
@dataclass
class CameraFrame:
    image: np.ndarray                       # H x W x 3, uint8, RGB
    stamp: float                            # time.time() of the capture
    K: np.ndarray | None = None             # 3x3 intrinsics, if known
    dist: np.ndarray | None = None          # distortion coefficients, if known
    T_base_camera: np.ndarray | None = None  # 4x4 camera pose at capture (FK + flange-camera transform), if known
    source: str = ""


@dataclass
class BoardView:
    """A camera image rectified onto the board raster."""
    image: np.ndarray                       # h x w x 3 uint8 RGB, top-left = board (0, 0)
    px_per_mm: float
    H_img_to_board: np.ndarray              # 3x3: image px -> board mm
    markers_found: tuple[int, ...] = ()
    mask: np.ndarray | None = None          # h x w bool (unused here, kept for rectify)


@dataclass
class JobSettings:
    backend: str = "fake"                   # "fake", "sim", "real" (FR3)
    tool: str = "pen"
    pen: str | None = None
    force_n: float = 3.0                    # along the pen axis while in contact (rigid pen: keep it low)
    speed_mm_s: float = 30.0                # in contact
    travel_mm_s: float = 80.0               # pen retracted
    lift_mm: float = 10.0                   # retraction along the pen axis between strokes
    robot_ip: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class Job:
    strokes: StrokeList
    board: BoardGeometry
    settings: JobSettings
    name: str = ""


@dataclass
class RunStatus:
    state: str = "idle"                     # idle, running, done, stopped, error
    progress: float = 0.0                   # 0..1
    message: str = ""
    stroke_index: int = 0
    tool_xy_mm: tuple[float, float] | None = None   # pen tip on the board (UI frame), for live display
    tool_down: bool = False
    force_n: float | None = None            # along the pen axis
    lateral_force_n: float | None = None    # in the board plane (pen touching the hole edge)
    rcm_error_mm: float | None = None       # distance of the actual pen axis from the hole centre
    log: list[str] = field(default_factory=list)
    forces: list[tuple[float, float]] = field(default_factory=list)   # (robot time s, axial force N)
    trace: list[list[tuple[float, float]]] = field(default_factory=list)   # what the pen drew: board mm, per stroke
    force_target: float | None = None
    force_stop: float | None = None
    touch: dict | None = None               # touch_board job: names, contacts (base m or None), heights_mm, forces_max

    @property
    def running(self) -> bool:
        return self.state == "running"


# ---------------------------------------------------------------- parts
@runtime_checkable
class Camera(Protocol):
    def read(self) -> CameraFrame | None: ...
    def close(self) -> None: ...


@runtime_checkable
class Runner(Protocol):
    """Runs a Job in the background (sim or real). Never blocks the UI."""
    def start(self, job: Job) -> None: ...
    def status(self) -> RunStatus: ...
    def stop(self) -> None: ...
