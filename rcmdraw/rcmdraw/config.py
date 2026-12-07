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
# Records the calibrations write besides the setup: read when the setup has no value (e.g. Yash's tcp_pivot run on
# the command line without --save-setup), so nothing calibrated on this PC has to be done again
HAND_EYE_RECORD = CONFIG_DIR / "hand_eye.local.yaml"
TCP_RECORD = CONFIG_DIR / "tcp_pivot_calibration.local.yaml"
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
    if local is None:
        _from_records(d)
    return d


def _from_records(d: dict) -> None:
    """Hand-eye and TCP from their record files if the setup has none."""
    try:
        if d["camera"].get("T_flange_camera") is None and HAND_EYE_RECORD.exists():
            r = _read(HAND_EYE_RECORD)
            if r.get("T_flange_camera") is not None:
                d["camera"]["T_flange_camera"] = r["T_flange_camera"]
                d["camera"].setdefault("hand_eye", {k: r.get(k) for k in ("stamp", "method", "spread_mm")})
                if isinstance(r.get("target"), dict) and not d["camera"].get("charuco"):
                    d["camera"]["charuco"] = r["target"]
        if d["pen"].get("length_mm") is None and TCP_RECORD.exists():
            r = _read(TCP_RECORD)
            if r.get("pen_length_mm") is not None:
                d["pen"]["length_mm"] = round(float(r["pen_length_mm"]), 2)
                t = r.get("flange_to_tip_m")
                if t is not None:
                    d["pen"]["tip_offset_mm"] = [round(float(t[0]) * 1000, 2), round(float(t[1]) * 1000, 2)]
    except Exception:                                  # a broken record must not stop the app
        pass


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
def load_hole(setup: dict, path: Path | None = None, board: BoardGeometry | None = None) -> Hole | None:
    """The hole calibration, or None if there is none yet."""
    path = path or hole_file()
    if path is None or not Path(path).exists():
        return None
    return Hole.from_yaml(path, setup, board)


def hole_file() -> Path | None:
    """The file the hole calibration comes from: this PC's, else the old name, else None."""
    for p in (HOLE, HOLE_OLD):
        if p.exists():
            return p
    return None


def board_file() -> Path | None:
    """The file the board calibration comes from: this PC's, else the team standard, else None."""
    from . import calibration
    for p in (calibration.CONFIG, calibration.SHARED_CONFIG):
        if p.exists():
            return p
    return None


def setup_origin(section: str, key: str) -> Path | None:
    """Which setup file a value comes from: this PC's (SETUP_LOCAL), the team's (SETUP), or None (not set)."""
    for p in (SETUP_LOCAL, SETUP):
        v = (_read(p).get(section) or {})
        if isinstance(v, dict) and v.get(key) is not None:
            return p
    record = {("camera", "T_flange_camera"): (HAND_EYE_RECORD, "T_flange_camera"),
              ("pen", "length_mm"): (TCP_RECORD, "pen_length_mm")}.get((section, key))
    if record and _read(record[0]).get(record[1]) is not None:
        return record[0]
    return None


def hole_from_text(text: str, setup: dict, board: BoardGeometry | None = None) -> Hole:
    return Hole.from_yaml(yaml.safe_load(text), setup, board)


def load_board() -> BoardGeometry | None:
    """This PC's board calibration (local file, else the team standard), or None."""
    p = board_file()
    return None if p is None else BoardGeometry.from_calibration(p)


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
