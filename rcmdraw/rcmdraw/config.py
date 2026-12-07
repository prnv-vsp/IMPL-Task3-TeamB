"""The app's files: setup (config/rcm_setup.yaml), hole calibration, board calibration, sample SVGs.

Without a board or hole calibration the app works on a demo setup (a 450 x 300 mm board with the hole 220 mm
above its middle), so drawings can be placed and previewed on a laptop; the robot needs the real calibrations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .board import BoardGeometry
from .robot.rcm import Hole, Limits, RcmGeometry

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
SETUP = CONFIG_DIR / "rcm_setup.yaml"                  # team values (tracked, with comments)
SETUP_LOCAL = CONFIG_DIR / "rcm_setup.local.yaml"      # what the UI saves on this PC (not tracked), wins over SETUP
HOLE = CONFIG_DIR / "hole_calibration.local.yaml"     # this PC's hole calibration (not tracked)
HOLE_OLD = CONFIG_DIR / "hole_calibration.yaml"       # where it was before (still read if there is no local file)
SVG_DIR = ROOT / "svg"

DEMO_HEIGHT_M = 0.220

SIM_IP = "sim"                                          # robot IP that runs the robot jobs on the MuJoCo sim
SIM_DIR = ROOT.parent / "simulation"
SIM_PEN_LENGTH = 0.350                                  # flange face -> pen tip in the sim (simulation/config.py)


def _mm(v, default=None):
    return default if v is None else float(v) / 1000.0


def _read(path: Path) -> dict:
    return (yaml.safe_load(Path(path).read_text()) or {}) if Path(path).exists() else {}


def load_setup(path: Path | None = None, local: Path | None = None) -> dict:
    """The team setup, overridden value by value by this PC's local file."""
    d = _read(path or SETUP)
    for section, values in _read(local or SETUP_LOCAL).items():
        if isinstance(values, dict) and isinstance(d.get(section), dict):
            d[section].update(values)
        else:
            d[section] = values
    for k in ("draw_circle", "hole", "pen", "camera"):
        d.setdefault(k, {})
        d[k] = d[k] or {}
    d["draw_circle"].setdefault("default_mm", 150.0)
    d["draw_circle"].setdefault("max_mm", 200.0)
    return d


def save_setup(setup: dict, local: Path | None = None, team: Path | None = None) -> None:
    """Save to this PC's local file (the tracked team file keeps its comments; copy values there by hand). Only the
    values that differ from the team file go there (plus what was there before): so the hand-eye calibration and
    the dimensions saved on this PC load on every start, and a later change of another value in the team file
    (git pull) still comes through."""
    base = load_setup(team or SETUP, Path("/nonexistent"))
    old = _read(local or SETUP_LOCAL)
    out: dict = {}
    for section, values in setup.items():
        if isinstance(values, dict) and isinstance(base.get(section), dict):
            prev = old.get(section) if isinstance(old.get(section), dict) else {}
            diff = {k: v for k, v in values.items() if k in prev or base[section].get(k) != v}
            if diff:
                out[section] = diff
        elif section in old or base.get(section) != values:
            out[section] = values
    Path(local or SETUP_LOCAL).write_text(yaml.safe_dump(out, sort_keys=False))


def limits(setup: dict) -> Limits:
    return Limits(circle_diameter=_mm(setup["draw_circle"]["max_mm"]),
                  shaft_diameter=_mm(setup["pen"].get("shaft_diameter_mm")),
                  min_clearance=_mm(setup["hole"].get("min_clearance_mm"), 0.0001),
                  pen_length=_mm(setup["pen"].get("length_mm")),
                  flange_above_plate=_mm(setup["pen"].get("flange_above_plate_mm"), 0.030))


def T_flange_camera(setup: dict):
    """flange -> camera optical frame (4x4) from the setup, or None (not calibrated yet)."""
    T = setup["camera"].get("T_flange_camera")
    return None if T is None else np.asarray(T, float)


# ---------------------------------------------------------------- calibrations
def load_hole(setup: dict, path: Path | None = None) -> Hole | None:
    """The hole calibration, or None if there is none yet."""
    if path is None:
        path = HOLE if HOLE.exists() or not HOLE_OLD.exists() else HOLE_OLD
    if not Path(path).exists():
        return None
    return Hole.from_yaml(path, setup)


def hole_from_text(text: str, setup: dict) -> Hole:
    return Hole.from_yaml(yaml.safe_load(text), setup)


def load_board() -> BoardGeometry | None:
    """This PC's board calibration (local file, else the team standard), or None."""
    from . import calibration
    for p in (calibration.CONFIG, calibration.SHARED_CONFIG):
        if p.exists():
            return BoardGeometry.from_calibration(p)
    return None


def demo_board() -> BoardGeometry:
    T = np.eye(4)
    T[:3, 3] = [0.30, -0.15, 0.0]                         # marker 0 in front of the robot, board flat
    return BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T, source="demo (not calibrated)")


def demo_hole(board: BoardGeometry, setup: dict) -> Hole:
    c = board.to_base(board.width_mm / 2, board.height_mm / 2, DEMO_HEIGHT_M)
    return Hole(centre=c, diameter=_mm(setup["hole"].get("diameter_mm"), 0.021),
                thickness=_mm(setup["hole"].get("plate_thickness_mm"), 0.0),
                fillet=_mm(setup["hole"].get("fillet_mm"), 0.0), source="demo (not calibrated)")


def is_sim(robot_ip: str) -> bool:
    return str(robot_ip or "").strip().lower() == SIM_IP


def sim_board() -> BoardGeometry:
    """The sim's board (simulation/calib/board.yaml, same format as a board calibration)."""
    return BoardGeometry.from_calibration(SIM_DIR / "calib" / "board.yaml")


def sim_hole(setup: dict) -> Hole:
    return Hole.from_yaml(SIM_DIR / "calib" / "hole.yaml", setup)


def pen_length(setup: dict, robot_ip: str = "") -> float | None:
    """Flange face -> pen tip (m): the measured one, the sim's on the sim, else None (not measured yet)."""
    if is_sim(robot_ip):
        return SIM_PEN_LENGTH
    return _mm(setup["pen"].get("length_mm"))


def pen_tip_xy(setup: dict, robot_ip: str = "") -> tuple[float, float]:
    """Pen tip off the flange z axis (m, flange frame x, y), from the TCP calibration; 0 on the sim."""
    xy = setup["pen"].get("tip_offset_mm")
    if is_sim(robot_ip) or not xy:
        return 0.0, 0.0
    return float(xy[0]) / 1000, float(xy[1]) / 1000


def geometry(board: BoardGeometry, hole: Hole, R_start=None) -> RcmGeometry:
    return RcmGeometry.build(board.frame_for("pen"), hole, R_start)


def svg_files() -> list[Path]:
    return sorted(SVG_DIR.glob("*.svg"))
