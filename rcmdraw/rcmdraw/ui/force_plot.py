"""Live plot of the force from a robot job (RunStatus.forces: (robot time s, N)), with the set force and the stop."""
from __future__ import annotations

import streamlit as st

from ..contracts import RunStatus


def chart(s: RunStatus, label: str = "Force (N)", height: int = 170):
    """Altair chart of the last seconds of s.forces, the set force (dashed) and the stop force (red); None without
    data."""
    import altair as alt
    if len(s.forces) < 2:
        return None
    t_end = s.forces[-1][0]
    rows = [{"t": round(t - t_end, 3), "f": f} for t, f in s.forces]
    top = max([f for _, f in s.forces] + [s.force_stop or 0.0, s.force_target or 0.0, 1.0]) * 1.1
    x = alt.X("t:Q", title="s (0 = now)")
    y = alt.Y("f:Q", title=label, scale=alt.Scale(domain=[0, top]))
    layers = [alt.Chart(alt.Data(values=rows)).mark_line(color="#4c78a8").encode(x=x, y=y)]
    for value, color, dash in ((s.force_target, "#54a24b", [4, 3]), (s.force_stop, "#e45756", [1, 0])):
        if value:
            layers.append(alt.Chart(alt.Data(values=[{"f": value}])).mark_rule(color=color, strokeDash=dash)
                          .encode(y="f:Q"))
    return alt.layer(*layers).properties(height=height)


def show(s: RunStatus, label: str = "Force (N)") -> None:
    c = chart(s, label)
    if c is not None:
        st.altair_chart(c, width="stretch")
        st.caption("Green dashed: the set force · red: the stop" if s.force_target else "Red: the stop force")
