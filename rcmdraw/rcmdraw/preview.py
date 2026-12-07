"""Board preview as inline SVG in the look of EraseBot's board view (UI frame, mm, y down): white board on light
grey, 10 mm grid, markers as dashed outlines, axes and dimensions, the area outside the drawing circle shaded,
the strokes in ink with the moves between them dashed; while a run plays, the strokes still to come in light grey,
what is drawn in ink, and the pen tip."""
from __future__ import annotations

import numpy as np

from .board import BoardGeometry
from .drawing.strokes import Stroke
from .robot.rcm import RcmGeometry

STYLE = """
.surface { fill: #ffffff; stroke: #b9bec4; stroke-width: .6; }
.gline { stroke: #eef0f2; stroke-width: .3; }
.gline.major { stroke: #d8dce0; stroke-width: .45; }
.marker { fill: none; stroke: #9aa0a6; stroke-width: .5; stroke-dasharray: 1.5 1.5; }
.outside { fill: #8a9099; fill-opacity: .18; fill-rule: evenodd; stroke: none; }
.limit { fill: none; stroke: #8a9099; stroke-width: .6; stroke-dasharray: 3 2; }
.circle { fill: none; stroke: #b9bec4; stroke-width: .5; }
.hole { stroke: #3a3f45; stroke-width: .5; }
.lbl { fill: #6a6f76; font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.travel { fill: none; stroke: #6b7886; stroke-width: .5; stroke-dasharray: 2 1.6; opacity: .85; }
.ink { fill: none; stroke: #16181b; stroke-width: 1.1; stroke-linecap: round; stroke-linejoin: round; }
.ink.todo { stroke: #c9cdd2; }
.toolmark { fill: #e0457b; stroke: #ffffff; stroke-width: .8; }
.toolmark.up { fill: #ffffff; stroke: #e0457b; }
.reach { stroke: #e0457b; stroke-width: .4; stroke-dasharray: 1.5 1.5; }
"""


def _pts(points) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _txt(x, y, s, anchor, fs, fill=None, extra="") -> str:
    style = f"font-size:{fs:.2f}px" + (f";fill:{fill}" if fill else "")
    return f'<text class="lbl" x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" style="{style}" {extra}>{s}</text>'


def board_svg(board: BoardGeometry, geom: RcmGeometry, strokes: list[Stroke] | None, circle_mm: float,
              max_circle_mm: float, trace=None, tip=None, tip_down: bool = False, width_px: int = 900) -> str:
    W, H, m = board.width_mm, board.height_mm, board.marker_size_mm
    pad = max(W, H) * 0.07
    fs = max(W, H) / 50
    cx, cy = (float(v) for v in board.from_drawing(*geom.centre_uv))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad:.2f} {-pad:.2f} {W + pad * 1.9:.2f} '
           f'{H + pad * 1.9:.2f}" width="100%" style="max-width:{width_px}px;display:block;background:#f6f7f8;'
           f'border-radius:6px"><style>{STYLE}</style>',
           '<defs><clipPath id="boardclip"><rect x="0" y="0" '
           f'width="{W}" height="{H}"/></clipPath></defs>',
           f'<rect class="surface" x="0" y="0" width="{W}" height="{H}"/>']

    # outside the largest drawing circle: shaded, with the dashed limit and a label
    r = max_circle_mm / 2
    circle = f"M {cx - r:.2f} {cy:.2f} a {r:.2f} {r:.2f} 0 1 0 {2 * r:.2f} 0 a {r:.2f} {r:.2f} 0 1 0 {-2 * r:.2f} 0 Z"
    out.append(f'<path class="outside" clip-path="url(#boardclip)" d="M 0 0 H {W} V {H} H 0 Z {circle}"/>')
    out.append(f'<circle class="limit" clip-path="url(#boardclip)" cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}"/>')
    # label in the farthest board corner; on a tie not the top-left one (the axes are there)
    far = max([(W, H), (0, H), (W, 0), (0, 0)], key=lambda p: round(np.hypot(p[0] - cx, p[1] - cy)))
    mg = max(W, H) * 0.05
    lx, ly = (mg if far[0] == 0 else W - mg), (mg + fs if far[1] == 0 else H - mg)
    out.append(_txt(lx, ly, f"outside the {max_circle_mm:.0f} mm drawing circle", "start" if far[0] == 0 else "end",
                    fs * 0.9))

    # grid
    step = 50 if W > 800 or H > 800 else 10
    major = step * 5
    for x in np.arange(0, W + 1e-6, step):
        out.append(f'<line class="gline{" major" if x % major == 0 else ""}" x1="{x}" y1="0" x2="{x}" y2="{H}"/>')
    for y in np.arange(0, H + 1e-6, step):
        out.append(f'<line class="gline{" major" if y % major == 0 else ""}" x1="0" y1="{y}" x2="{W}" y2="{y}"/>')

    # markers as dashed outlines
    for x, y in board.marker_centres_mm().values():
        out.append(f'<rect class="marker" x="{x - m / 2}" y="{y - m / 2}" width="{m}" height="{m}"/>')

    # the default drawing circle and the point below the hole
    out.append(f'<circle class="circle" cx="{cx:.2f}" cy="{cy:.2f}" r="{circle_mm / 2:.2f}"/>')
    h = fs * 0.5
    out.append(f'<path class="hole" d="M{cx - h:.2f},{cy:.2f} h{2 * h:.2f} M{cx:.2f},{cy - h:.2f} v{2 * h:.2f}"/>')

    # labels: scale along the edges, axes at the origin, dimensions
    for x in np.arange(0, W + 1e-6, major):
        out.append(_txt(x, -fs * 0.7, f"{x:.0f}", "middle", fs))
    for y in np.arange(major, H + 1e-6, major):
        out.append(_txt(-fs * 0.6, y + fs * 0.35, f"{y:.0f}", "end", fs))
    a, aw = max(W, H) * 0.08, max(W, H) / 250
    out.append(f'<line x1="0" y1="0" x2="{a}" y2="0" style="stroke:#c0392b;stroke-width:{aw}"/>'
               f'<line x1="0" y1="0" x2="0" y2="{a}" style="stroke:#23864a;stroke-width:{aw}"/>')
    out.append(_txt(a + fs * 0.4, fs * 0.35, "x", "start", fs, "#c0392b"))
    out.append(_txt(fs * 0.4, a + fs * 0.9, "y", "start", fs, "#23864a"))
    out.append(f'<circle cx="0" cy="0" r="{fs * 0.35:.2f}" style="fill:#16181b"/>')
    lw = max(W, H) / 900

    def dl(x1, y1, x2, y2):
        return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" style="stroke:#9aa0a6;stroke-width:{lw:.3f}"/>'
    out += [dl(0, H + fs * 0.9, W, H + fs * 0.9), dl(0, H + fs * 0.6, 0, H + fs * 1.2), dl(W, H + fs * 0.6, W, H + fs * 1.2),
            dl(W + fs * 0.9, 0, W + fs * 0.9, H), dl(W + fs * 0.6, 0, W + fs * 1.2, 0), dl(W + fs * 0.6, H, W + fs * 1.2, H)]
    out.append(_txt(W / 2, H + fs * 1.9, f"{W:.1f} mm", "middle", fs * 1.1, "#3a3f45"))
    out.append(_txt(W + fs * 1.9, H / 2, f"{H:.1f} mm", "middle", fs * 1.1, "#3a3f45",
                    f'transform="rotate(90 {W + fs * 1.9:.2f} {H / 2:.2f})"'))

    # strokes: the moves between them dashed (from and back to below the hole), the ink on top
    drawn = [s for s in strokes or [] if s.points]
    if drawn:
        pos = (cx, cy)
        for s in drawn:
            out.append(f'<polyline class="travel" points="{_pts([pos, s.points[0]])}"/>')
            pos = s.points[-1]
        out.append(f'<polyline class="travel" points="{_pts([pos, (cx, cy)])}"/>')
        cls = "ink todo" if trace is not None else "ink"
        for s in drawn:
            out.append(f'<polyline class="{cls}" points="{_pts(s.points if len(s.points) > 1 else s.points * 2)}"/>')
    for seg in trace or []:
        if len(seg) > 1:
            out.append(f'<polyline class="ink" points="{_pts(seg)}"/>')

    # the pen tip, with a dashed line to the point below the hole (the pen's lean)
    if tip is not None:
        x, y = tip
        out.append(f'<line class="reach" x1="{cx:.2f}" y1="{cy:.2f}" x2="{x:.2f}" y2="{y:.2f}"/>')
        out.append(f'<circle class="toolmark{"" if tip_down else " up"}" cx="{x:.2f}" cy="{y:.2f}" '
                   f'r="{max(W, H) / 110:.2f}"/>')
    out.append("</svg>")
    return "".join(out)
