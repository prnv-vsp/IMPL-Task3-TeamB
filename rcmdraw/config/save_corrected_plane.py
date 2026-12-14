#!/usr/bin/env python3
"""Save the plane the pen touched (tcp_touch.local.yaml) as corrected_plane_pen.yaml, in rcmdraw's
board-calibration format (T_base_drawing, marker_centres_base, plane_normal_form, board, touch).

    cd ~/Desktop/IMPL-Task3-TeamB/rcmdraw/config && python3 save_corrected_plane.py [TOUCH] [OUT]
defaults: TOUCH = tcp_touch.local.yaml, OUT = corrected_plane_pen.yaml (both next to this script).
An existing OUT is kept as OUT.bak-<time>. Valid for drawing with the same pen length as the touch run.
"""
import os, shutil, sys, time
import numpy as np
import yaml

here = os.path.dirname(os.path.realpath(__file__))
src = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, 'tcp_touch.local.yaml')
out = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(here, 'corrected_plane_pen.yaml')
t = yaml.safe_load(open(src))

n = np.array(t['touched_plane']['n'], float)
n /= np.linalg.norm(n)
d = float(t['touched_plane']['d'])
if n[2] < 0:
    n, d = -n, -d                                         # normal up, out of the board
P = np.array([t['board']['corners'][i] for i in range(4)], float)
P = P - np.outer(P @ n + d, n)                            # corners exactly on the plane

# drawing frame as rcmdraw's camera calibration: origin marker 0, x towards marker 1, z = plane normal
x = P[1] - P[0]
x -= (x @ n) * n
x /= np.linalg.norm(x)
y = np.cross(n, x)
T = np.eye(4)
T[:3, :3] = np.column_stack([x, y, n])
T[:3, 3] = P[0]

edges = []
for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
    v = P[b] - P[a]
    edges.append({'from': a, 'to': b, 'length': float(np.linalg.norm(v)), 'vector': v.tolist(),
                  'direction': (v / np.linalg.norm(v)).tolist()})
contacts = t.get('contacts', [])
C = np.array([c['position'] for c in contacts], float) if contacts else np.zeros((0, 3))
res = (C @ n + d) * 1e3
flange = t.get('flange_length_nominal', t['pen_length_nominal'] + 0.1034)
method = f'pen touch, 5 points, pen {flange*1e3:.1f} mm from the flange'
stamp = time.strftime('%Y-%m-%d %H:%M:%S')

data = {
    'board': {'frame': 'robot base, metres', 'corners': {i: P[i].tolist() for i in range(4)}, 'edges': edges,
              'normal': n.tolist(),
              'note': 'corners = camera marker corners moved onto the touched plane; normal points up, out of the board'},
    'marker_centres_base': {i: P[i].tolist() for i in range(4)},
    'plane_normal_form': {'n': n.tolist(), 'd': d, 'equation': 'n . p + d = 0', 'method': method},
    'plane': {'a': float(-n[0] / n[2]), 'b': float(-n[1] / n[2]), 'c': float(-d / n[2]),
              'equation': 'z = a*x + b*y + c'},
    'residuals_mm': res.tolist(),
    'T_base_drawing': T.tolist(),
    'method': method,
    'stamp': stamp,
    'touch': {'source': os.path.abspath(src), 'touch_stamp': str(t.get('stamp', '')),
              'pen_flange_length_mm': float(flange * 1e3),
              'pen_flange_length_estimate_mm': float(t.get('flange_length_estimate', np.nan) * 1e3),
              'plane_normal_form': {'n': n.tolist(), 'd': d},
              'angle_to_camera_plane_deg': t.get('angle_to_camera_plane_deg'),
              'contacts': contacts,
              'note': 'plane where the NOMINAL pen tip touched: draw with the same pen length'},
}
if os.path.exists(out):
    bak = f'{out}.bak-{time.strftime("%Y%m%d-%H%M%S")}'
    shutil.copy2(out, bak)
    print(f'kept the old file as {bak}')
with open(out, 'w') as f:
    yaml.safe_dump(data, f, sort_keys=False)

R = T[:3, :3]
assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0
print(f'wrote {out}')
print(f'  plane  {n[0]:+.6f} x {n[1]:+.6f} y {n[2]:+.6f} z {d:+.6f} = 0   '
      f'(tilt {np.degrees(np.arccos(n[2])):.2f} deg from horizontal)')
print('  corners z ' + ', '.join(f'P{i} {P[i][2]*1e3:+.1f}' for i in range(4)) + ' mm')
if len(res):
    print(f'  touch contacts off this plane: max {np.abs(res).max():.2f} mm')
print('  edges ' + ', '.join(f'P{e["from"]}-P{e["to"]} {e["length"]*1e3:.1f} mm' for e in edges))
