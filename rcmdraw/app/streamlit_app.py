"""RCM-Draw: the lean UI. Start: .venv/bin/streamlit run app/streamlit_app.py

Three sections (skeleton, filled in step by step):
  1. Setup   robot IP, connection, home, board calibration (camera), hole calibration file, pen touch calibration
  2. Drawing load an SVG, place it in the drawing circle (default 150 mm, max 200 mm), preview with the tilt
  3. Run     simulate, draw, stop, live axial / lateral force and RCM error
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcmdraw.version import code_version  # noqa: E402

st.set_page_config(page_title="RCM-Draw", layout="wide")
st.title("RCM-Draw")
st.caption(f"Code: {code_version()}")

setup, drawing, run = st.tabs(["1 · Setup", "2 · Drawing", "3 · Run"])
with setup:
    st.info("Coming: robot connection, home pose, board calibration, hole calibration, pen touch calibration.")
with drawing:
    st.info("Coming: SVG, placement in the drawing circle, preview.")
with run:
    st.info("Coming: simulate, draw, stop, live force and RCM error.")
