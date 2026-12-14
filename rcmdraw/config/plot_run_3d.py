"""3D plot of a drawing run log: commanded and measured pen tip, the hole centre, the board, pen axes.

    .venv/bin/python config/plot_run_3d.py [logs/runs/draw-....npz] [--last SECONDS] [--no-show]
default: the newest run log. Saves <npz>.3d.png next to it; opens a window you can rotate (unless --no-show).
"""
import argparse, glob, os
import numpy as np
import matplotlib
ap = argparse.ArgumentParser()
ap.add_argument('npz', nargs='?')
ap.add_argument('--last', type=float, help='only the last SECONDS of the run (e.g. 3: the moment it stopped)')
ap.add_argument('--no-show', action='store_true')
args = ap.parse_args()
if args.no_show or not os.environ.get('DISPLAY'):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = args.npz or max(glob.glob('logs/runs/draw-*.npz'), key=os.path.getmtime)
a = np.load(p, allow_pickle=True)
t, tip, tgt, stroke = a['t'], a['tip'] * 1e3, a['target'] * 1e3, a['stroke']
c = a['c'] * 1e3
T = a['T_board']; n = T[:3, 2]; o = T[:3, 3] * 1e3
err = np.linalg.norm(tip - tgt, axis=1)
sel = t >= t[-1] - args.last if args.last else np.ones(len(t), bool)

fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(projection='3d')
# phases of the commanded path: before the first stroke (approach + insertion) and in the strokes
for m, col, lab in ((sel & (stroke < 0), 'tab:blue', 'commanded: approach / insertion'),
                    (sel & (stroke >= 0), 'tab:green', 'commanded: strokes')):
    if m.any():
        ax.plot(*tgt[m].T, '-', color=col, lw=2, label=lab)
ax.plot(*tip[sel].T, '-', color='tab:red', lw=1, alpha=0.8, label='measured tip')
# pen axis: measured tip -> hole centre (where it should pass), every 0.5 s
step = max(1, int(round(0.5 / np.median(np.diff(t)))))
for k in np.where(sel)[0][::step]:
    ax.plot(*np.c_[tip[k], c + (c - tip[k]) * 0.3], color='0.6', lw=0.6)
ax.scatter(*c, color='k', s=60, marker='x', label=f'hole centre ({(c - o) @ n:.0f} mm above the board)')
# the board plane around the point below the hole
q = c - ((c - o) @ n) * n
u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(n, u)
r = 1.5 * max(60.0, np.max(np.linalg.norm((tgt[sel] - q) - np.outer((tgt[sel] - q) @ n, n), axis=1)))
g = np.linspace(-r, r, 2)
U, V = np.meshgrid(g, g)
P = q[:, None, None] + u[:, None, None] * U + v[:, None, None] * V
ax.plot_surface(P[0], P[1], P[2], color='tan', alpha=0.25)
# where it ended / the worst tracking
ke = np.where(sel)[0][-1]
ax.scatter(*tip[ke], color='m', s=50, label=f'end t {t[ke]:.2f} s')
kw = np.where(sel)[0][np.argmax(err[sel])]
ax.scatter(*tip[kw], color='orange', s=50, label=f'max tracking error {err[kw]:.1f} mm at t {t[kw]:.2f} s')
# equal axes
pts = np.vstack([tgt[sel], tip[sel], c[None]])
mid, half = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2 + 5
ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
ax.set_zlim(mid[2] - half, mid[2] + half)
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)'); ax.set_zlabel('z (mm)')
ax.set_title(f'{os.path.basename(p)}' + (f', last {args.last:g} s' if args.last else '') + f'\n{a["reason"]}', fontsize=9)
ax.legend(loc='upper left', fontsize=8)
out = p[:-4] + ('.3d-last%gs.png' % args.last if args.last else '.3d.png')
fig.savefig(out, dpi=130, bbox_inches='tight')
print('saved', out)
if matplotlib.get_backend().lower() != 'agg':
    plt.show()
