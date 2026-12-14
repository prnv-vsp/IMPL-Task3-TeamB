"""Plot of a planned drawing (RcmPlan), no robot: where the pen tip and the flange go, the pen every 0.5 s through
the hole, and speeds, height and tilt over the plan time. Used by the Drawing page and draw_cli --plot."""
from __future__ import annotations

import numpy as np


def figure(plan, board, hole, L, title=""):
    """The planned trajectory (no robot): pen tip, flange, the pen every 0.5 s, hole, board; tip and flange
    speed, tip height above the board and pen tilt over time. L: flange -> tip (m). Returns a matplotlib Figure."""
    from matplotlib.figure import Figure
    dt = 0.01
    ts = np.arange(0.0, plan.duration + dt / 2, dt)
    tip, fl, k, tilt = [], [], [], []
    T = np.asarray(board.T_base_drawing, float)
    n, o = T[:3, 2], T[:3, 3] * 1e3
    for t in ts:
        p, R, _ = plan(t)
        z = np.asarray(R)[:, 2]
        tip.append(p), fl.append(p - L * z), tilt.append(np.degrees(np.arccos(np.clip(-(z @ n), -1, 1))))
        k.append(plan.stroke_at(t) if t >= plan.approach_s else -2)
    tip, fl, k = np.array(tip) * 1e3, np.array(fl) * 1e3, np.array(k)
    fig = Figure(figsize=(14, 8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for m, col, lab in ((k == -2, "tab:blue", "tip: free move from the start pose"),
                        (k == -1, "tab:purple", "tip: through the hole / below the plate"),
                        (k >= 0, "tab:green", "tip: strokes")):
        if m.any():
            ax.plot(*tip[m].T, ".", ms=1.5, color=col, label=lab)
    c = np.asarray(hole.centre) * 1e3
    for i in range(0, len(ts), int(round(0.5 / dt))):          # the pen, from the tip to 60 mm past the pivot
        z = (fl[i] - tip[i]) / np.linalg.norm(fl[i] - tip[i])
        ax.plot(*np.c_[tip[i], c + z * 60.0 + (tip[i] + z * ((c - tip[i]) @ z) - c)], color="0.6", lw=0.5)
    ax.scatter(*c, color="k", marker="x", s=60, label=f"hole centre ({(c - o) @ n:.0f} mm above the board)")
    q = c - ((c - o) @ n) * n
    u = np.cross(n, [1.0, 0.0, 0.0]); u /= np.linalg.norm(u); v = np.cross(n, u)
    g = np.linspace(-100, 100, 2)
    U, V = np.meshgrid(g, g)
    P = q[:, None, None] + u[:, None, None] * U + v[:, None, None] * V
    ax.plot_surface(P[0], P[1], P[2], color="tan", alpha=0.25)
    pts = np.vstack([tip[k != -2], c[None]])                   # scale: from the hole down (not the flange)
    mid, half = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2 + 5
    ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=9)
    vt = np.r_[0, np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt]
    vf = np.r_[0, np.linalg.norm(np.diff(fl, axis=0), axis=1) / dt]
    a1 = fig.add_subplot(3, 2, 2)
    a1.plot(ts, vt, label="tip"), a1.plot(ts, vf, label="flange")
    a1.set_ylabel("speed (mm/s)"), a1.legend(fontsize=8), a1.grid(alpha=0.3)
    a2 = fig.add_subplot(3, 2, 4, sharex=a1)
    a2.plot(ts, (tip - o) @ n, color="tab:green", label="tip")
    a2.axhline((c - o) @ n, color="k", lw=0.8, ls="--", label="hole centre")
    a2.set_ylabel("above the board (mm)"), a2.legend(fontsize=8), a2.grid(alpha=0.3)
    a3 = fig.add_subplot(3, 2, 6, sharex=a1)
    a3.plot(ts, tilt, color="tab:red"), a3.set_ylabel("pen tilt (deg)"), a3.set_xlabel("plan time (s)")
    a3.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def png(plan, board, hole, L, title="", dpi=110) -> bytes:
    import io
    buf = io.BytesIO()
    figure(plan, board, hole, L, title).savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()
