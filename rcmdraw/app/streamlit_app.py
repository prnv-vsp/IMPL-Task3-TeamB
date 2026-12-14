"""RCM-Draw: the UI for drawing an SVG through a fixed hole with the Franka FR3.

Run from the rcmdraw folder:
    .venv/bin/streamlit run app/streamlit_app.py

  Robot        connection and live pose, home pose (go there, take the current pose), dimensions
  Calibration  live camera, hand-eye (flange -> camera), board (camera or file), hole (file)
  Drawing      SVG, size and position in the drawing circle, live board view, simulate (MuJoCo), draw, stop
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcmdraw import logs  # noqa: E402

logs.setup()                             # first: everything printed or logged from here on reaches the log panel

import logging  # noqa: E402

from rcmdraw import config  # noqa: E402
from rcmdraw.robot.pose import MONITOR  # noqa: E402
from rcmdraw.ui import calibration_page, drawing_page, log_panel, robot_page, state  # noqa: E402
from rcmdraw.version import code_version  # noqa: E402

st.set_page_config(page_title="RCM-Draw", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 4rem; }   /* clears Streamlit's fixed header bar */
    .rd-title { font-size: 2rem; font-weight: 700; margin: 0 0 .2rem 0; letter-spacing: .01em; color: inherit;
                line-height: 1.2; }
    .rd-title .accent { color: #e0457b; }
    .status { display: inline-block; font-size: .85rem; color: #6a6f76; border: 1px solid #e3e5e8;
              border-radius: 999px; padding: 2px 10px; white-space: nowrap; margin: 2px 0 2px 4px; }
    .status.ok { color: #16181b; }
    .status.ok::before { content: "● "; color: #2f9e44; }
    .status.off::before { content: "○ "; color: #b0b4b9; }
    .status.err { color: #c92a2a; border-color: #f1b5b5; }
    .status.err::before { content: "● "; color: #c92a2a; }
    .st-key-mode button { min-width: 6rem; padding: .45rem .8rem; }
    .st-key-mode button p { font-size: 1.05rem; font-weight: 600; }
    </style>""",
    unsafe_allow_html=True,
)

ss = st.session_state
state.init()
log_panel.defaults()
drawing_page.defaults()
state.keep_widget_values()
drawing_page.ensure_plan()

MODES = ["Robot", "Calibration", "Drawing"]          # the order of work at the robot
if ss.get("mode") not in MODES:          # clicking the selected mode again deselects it: stay where we were
    ss.mode = ss.get("mode_last", MODES[0])
ss.mode_last = ss.mode
left, mid, right = st.columns([1.3, 2, 2.4], vertical_alignment="center")
left.markdown('<div class="rd-title">RCM<span class="accent">Draw</span></div>', unsafe_allow_html=True)
mid.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed")


def chip(text: str, ok: bool, err: bool = False) -> str:
    return f'<span class="status {"err" if err else "ok" if ok else "off"}">{text}</span>'


@st.fragment(run_every=1.0)
def status_bar():
    """Always on top, refreshed every second: the robot connection's real state, the calibrations, log errors."""
    board = ss.board
    text, kind = state.robot_status()
    chips = [chip(text, kind == "ok", err=kind == "err"),
             chip("Hand-eye" if config.T_flange_camera(ss.setup) is not None else "Hand-eye missing",
                  config.T_flange_camera(ss.setup) is not None),
             chip(f"Board {board.width_mm:.0f} × {board.height_mm:.0f} mm" if board else "Board demo",
                  board is not None),
             chip("Hole" if ss.hole is not None else "Hole demo", ss.hole is not None)]
    errors = log_panel.new_errors()
    if errors:
        chips.append(chip(f"{errors} error{'s' if errors != 1 else ''} in the log", False, err=True))
    st.markdown('<div style="text-align:right">' + "".join(chips) + "</div>", unsafe_allow_html=True)


with right:
    status_bar()

state.show_flash()
PAGES = {"Robot": robot_page.page, "Calibration": calibration_page.page, "Drawing": drawing_page.page}
try:
    PAGES[ss.mode]()
except Exception as exc:                 # into the log with the traceback; Streamlit still shows it on the page
    if type(exc).__name__ not in ("RerunException", "StopException"):
        logging.getLogger("rcmdraw.ui").error("%s page failed", ss.mode, exc_info=exc)
    raise
finally:
    log_panel.panel()
    st.caption(f"Code: {code_version()}")
