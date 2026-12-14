"""Timeline of a drawing run log:  .venv/bin/python config/run_timeline.py [logs/runs/draw-....npz]  (default: newest)"""
import glob, os, sys
import numpy as np
p = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob('logs/runs/draw-*.npz'), key=os.path.getmtime)
a = np.load(p, allow_pickle=True)
t, tip, tgt = a['t'], a['tip'], a['target']
err = np.linalg.norm(tip - tgt, axis=1) * 1e3
c = a['c']
T = a['T_board']; n = T[:3, 2]
h_tip = (tip - T[:3, 3]) @ n * 1e3                    # tip height above the board (mm)
h_c = (c - T[:3, 3]) @ n * 1e3
print(f'{p}: {t[-1]:.1f} s, reason: {a["reason"]}')
print(f'hole centre {np.round(c, 4).tolist()} m, {h_c:.1f} mm above the board')
print('   t     plan  stroke  tip height  tip xyz (m)                 track err  RCM     axial  lateral  corr')
step = max(1, int(round(0.25 / np.median(np.diff(t)))))
idx = list(range(0, len(t), step))
i_err = int(np.argmax(err > 5)) if (err > 5).any() else None
for k in sorted(set(idx + list(range(max(0, len(t) - 400), len(t), 40)) + ([i_err] if i_err else []))):
    print(f'{t[k]:6.2f} {a["plan_t"][k]:6.2f} {int(a["stroke"][k]):5d}   {h_tip[k]:7.1f} mm  {np.round(tip[k], 4).tolist()!s:27s} '
          f'{err[k]:6.1f} mm {a["rcm_mm"][k]:6.2f} mm {a["axial_n"][k]:5.1f} N {a["lateral_n"][k]:5.1f} N '
          f'{a["rcm_corr_mm"][k]:4.2f}' + ('   <- tracking error first > 5 mm' if k == i_err else ''))
