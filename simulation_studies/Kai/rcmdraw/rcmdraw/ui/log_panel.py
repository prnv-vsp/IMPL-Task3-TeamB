"""The log at the bottom of every page: everything the app and the robot process printed or logged (rcmdraw.logs),
filtered by level and text, following live, downloadable. Opens by itself when a new error comes in."""
from __future__ import annotations

import time

import streamlit as st

from .. import logs

SHOWN = 400                 # lines shown (the download has everything kept in memory)


def defaults() -> None:
    ss = st.session_state
    ss.setdefault("log_level", "INFO")
    ss.setdefault("log_filter", "")
    ss.setdefault("log_follow", True)
    ss.setdefault("log_seen", 0)            # entries up to this number were looked at (errors before don't alarm)


def new_errors() -> int:
    return logs.count("ERROR", since=st.session_state.get("log_seen", 0))


def panel() -> None:
    ss = st.session_state
    errors = new_errors()
    title = f"Log · {logs.last_n()} entries" + (f" · {errors} new error{'s' if errors != 1 else ''}" if errors else "")
    with st.expander(title, expanded=errors > 0, icon=":material/terminal:"):
        c = st.columns([1.2, 2.5, 1, 1, 1.2], vertical_alignment="bottom")
        c[0].selectbox("Level", logs.LEVELS, key="log_level")
        c[1].text_input("Filter", key="log_filter", placeholder="text or source, e.g. robot, camera, Traceback")
        c[2].toggle("Follow", key="log_follow", help="Refresh every second.")

        def clear():
            logs.clear()
            ss.log_seen = logs.last_n()
        c[3].button("Clear", on_click=clear, width="stretch", key="log_clear")
        c[4].download_button("Download", logs.text(), file_name=time.strftime("rcmdraw-log-%Y%m%d-%H%M%S.txt"),
                             width="stretch", key="log_download",
                             help=f"All entries in memory; the full history is in {logs.LOG_FILE}.")

        @st.fragment(run_every=1.0 if ss.log_follow else None)
        def lines():
            shown = logs.entries(ss.log_level, ss.log_filter, limit=SHOWN)
            if not shown:
                st.caption("Nothing logged at this level" + (" with this filter." if ss.log_filter else "."))
                return
            st.code("\n".join(e.line() for e in shown), language=None, height=420)
            st.caption(f"Newest at the bottom · last {len(shown)} matching · file: {logs.LOG_FILE}")
            ss.log_seen = max(ss.get("log_seen", 0), shown[-1].n)
        lines()
