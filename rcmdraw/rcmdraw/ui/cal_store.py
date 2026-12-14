"""Where each calibration comes from, and loading / saving it by hand.

By default every calibration is this PC's (the local files, loaded on every start; else the team file). A
calibration loaded by hand from a file is used in THIS SESSION only (st.session_state.cal_manual), on top of the
local one: after a reload of the page the local one is used again, unless "save it on this PC" was chosen.

Kinds: "handeye" (camera.T_flange_camera, hand_eye, charuco), "tcp" (pen.length_mm, tip_offset_mm), "board"
(board calibration file), "hole" (hole calibration file).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import yaml

from .. import calibration, config

KINDS = {"handeye": "Hand-eye", "tcp": "TCP", "board": "Board", "hole": "Hole"}
SETUP_KEYS = {"handeye": ("camera", ("T_flange_camera", "hand_eye", "charuco")),
              "tcp": ("pen", ("length_mm", "tip_offset_mm"))}
FILE_NAMES = {"handeye": "rcmdraw-hand-eye.yaml", "tcp": "rcmdraw-tcp.yaml", "board": "rcmdraw-board.yaml",
              "hole": "rcmdraw-hole.yaml"}


def _ss():
    ss = st.session_state
    ss.setdefault("cal_manual", {})
    return ss


def manual(kind: str) -> dict | None:
    return _ss().cal_manual.get(kind)


# ---------------------------------------------------------------- the setup with the session's manual values
def reload_setup() -> None:
    """ss.setup = the setup files (this PC's over the team's) + what was loaded by hand in this session."""
    ss = _ss()
    ss.setup = config.load_setup()
    for kind, (section, keys) in SETUP_KEYS.items():
        m = ss.cal_manual.get(kind)
        if m:
            ss.setup.setdefault(section, {})
            for k in keys:
                ss.setup[section][k] = m["values"].get(k)


def save_setup_values(updates: dict) -> None:
    """Write only these values into this PC's setup file (a calibration loaded by hand for the session is not
    written along), then reload. updates: {section: {key: value}}."""
    s = config.load_setup()
    for section, values in updates.items():
        s.setdefault(section, {}).update(values)
    config.save_setup(s)
    reload_setup()


# ---------------------------------------------------------------- origin and data
def _rel(p: Path) -> str:
    return f"config/{Path(p).name}"


def origin(kind: str) -> tuple[str, bool]:
    """(where it comes from, loaded at all)."""
    m = manual(kind)
    if m:
        return f"loaded by hand from **{m['name']}** (this session only; after a reload this PC's own is used)", True
    if kind in SETUP_KEYS:
        section, keys = SETUP_KEYS[kind]
        p = config.setup_origin(section, keys[0])
        if p is None:
            return "none", False
        if p == config.SETUP:
            return f"the team file (`{_rel(p)}`)", True
        return f"this PC (`{_rel(p)}`)", True
    p = config.board_file() if kind == "board" else config.hole_file()
    if p is None:
        return "none", False
    if kind == "board" and p == calibration.SHARED_CONFIG:
        return f"the team standard (`{_rel(p)}`)", True
    return f"this PC (`{_rel(p)}`)", True


def text(kind: str) -> str | None:
    """The calibration as YAML (to show and to save to a file), or None."""
    m = manual(kind)
    if kind in SETUP_KEYS:
        section, keys = SETUP_KEYS[kind]
        values = {k: _ss().setup.get(section, {}).get(k) for k in keys}
        if values[keys[0]] is None:
            return None
        return yaml.safe_dump({"rcmdraw_calibration": kind, **values}, sort_keys=False)
    if m:
        return m["text"]
    p = config.board_file() if kind == "board" else config.hole_file()
    return None if p is None else Path(p).read_text()


# ---------------------------------------------------------------- loading by hand
def _rigid(T, name):
    T = np.asarray(T, float)
    R = T[:3, :3] if T.shape == (4, 4) else None
    if R is None or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
        raise ValueError(f"{name} is not a 4x4 rigid transform.")
    return T.tolist()


def parse(kind: str, txt: str) -> dict:
    """Check a file's content; returns the values to use. Also takes the app's own record files
    (hand_eye.local.yaml, tcp_pivot_calibration.local.yaml) and a whole rcm_setup file."""
    if kind == "board":
        from ..board import BoardGeometry
        BoardGeometry.from_calibration(txt)
        return {}
    if kind == "hole":
        config.hole_from_text(txt, _ss().setup, _ss().get("board"))
        return {}
    d = yaml.safe_load(txt)
    if not isinstance(d, dict):
        raise ValueError("Not a YAML mapping.")
    if kind == "handeye":
        d = d.get("camera", d) if isinstance(d.get("camera"), dict) else d
        if d.get("T_flange_camera") is None:
            raise ValueError("No T_flange_camera in the file.")
        charuco = d.get("charuco") or (d["target"] if isinstance(d.get("target"), dict) else None)
        he = d.get("hand_eye") or {k: d[k] for k in ("stamp", "method", "spread_mm") if k in d} or None
        return {"T_flange_camera": _rigid(d["T_flange_camera"], "T_flange_camera"), "hand_eye": he,
                "charuco": charuco}
    d = d.get("pen", d) if isinstance(d.get("pen"), dict) else d
    length = d.get("length_mm", d.get("pen_length_mm"))
    if length is None:
        raise ValueError("No length_mm (or pen_length_mm) in the file.")
    length = float(length)
    if not 50.0 <= length <= 600.0:
        raise ValueError(f"Pen length {length:.1f} mm is not plausible (50-600 mm).")
    xy = d.get("tip_offset_mm")
    if xy is None and d.get("flange_to_tip_m") is not None:
        xy = [float(v) * 1000 for v in d["flange_to_tip_m"][:2]]
    return {"length_mm": round(length, 2), "tip_offset_mm": None if xy is None else [float(v) for v in xy[:2]]}


def use_for_session(kind: str, name: str, txt: str) -> None:
    from . import state
    _ss().cal_manual[kind] = {"name": name, "text": txt, "values": parse(kind, txt)}
    reload_setup()
    state.reload_calibrations()


def save_on_pc(kind: str, txt: str) -> None:
    """Make it this PC's calibration (the local file), used on every start from now on."""
    from . import state
    values = parse(kind, txt)
    if kind == "board":
        calibration.CONFIG.parent.mkdir(parents=True, exist_ok=True)
        if calibration.CONFIG.exists():                     # keep the old one, as calibration.save does
            import time
            calibration.CONFIG.with_name(f"board_calibration.local.{time.strftime('%Y%m%d-%H%M%S')}.bak.yaml") \
                .write_text(calibration.CONFIG.read_text())
        calibration.CONFIG.write_text(txt)
    elif kind == "hole":
        config.HOLE.parent.mkdir(parents=True, exist_ok=True)
        if config.HOLE.exists():                             # keep the old one (not tracked: *.local.yaml)
            import time
            config.HOLE.with_name(time.strftime("hole_calibration.before_%Y%m%d_%H%M%S.local.yaml")) \
                .write_text(config.HOLE.read_text())
        config.HOLE.write_text(txt)
    else:
        section, keys = SETUP_KEYS[kind]
        _ss().cal_manual.pop(kind, None)
        save_setup_values({section: {k: values.get(k) for k in keys}})
    _ss().cal_manual.pop(kind, None)
    reload_setup()
    state.reload_calibrations()


def back_to_pc(kind: str) -> None:
    from . import state
    _ss().cal_manual.pop(kind, None)
    reload_setup()
    state.reload_calibrations()


def apply_manual_board_hole() -> None:
    """After reload_calibrations: a board / hole loaded by hand replaces this PC's for the session."""
    ss = _ss()
    if ss.cal_manual.get("board"):
        from ..board import BoardGeometry
        ss.board = BoardGeometry.from_calibration(ss.cal_manual["board"]["text"])
        ss.board.source = f"loaded by hand: {ss.cal_manual['board']['name']}"
    if ss.cal_manual.get("hole"):
        ss.hole = config.hole_from_text(ss.cal_manual["hole"]["text"], ss.setup, ss.board)
        ss.hole_error = None
