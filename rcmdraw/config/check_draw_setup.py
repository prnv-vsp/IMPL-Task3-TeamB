"""What the rcmdraw UI will draw with: board, hole, pen. Run from ~/Desktop/IMPL-Task3-TeamB/rcmdraw:
    .venv/bin/python config/check_draw_setup.py [BOARD] [HOLE]
"""
import sys
from pathlib import Path
import numpy as np
from rcmdraw import config
from rcmdraw.board import BoardGeometry
from rcmdraw.robot.rcm import Hole

setup = config.load_setup()
bpath = Path(sys.argv[1]) if len(sys.argv) > 1 else config.board_file()
hpath = Path(sys.argv[2]) if len(sys.argv) > 2 else config.hole_file()
board = BoardGeometry.from_calibration(bpath)
T = np.asarray(board.T_base_drawing, float)
n = T[:3, 2]
print(f'BOARD  {bpath}')
print(f'  {board.width_mm:.0f} x {board.height_mm:.0f} mm, normal {np.round(n, 4).tolist()} '
      f'({np.degrees(np.arccos(n[2])):.2f} deg from horizontal), marker 0 at z {T[2, 3]*1e3:+.1f} mm')
for w in getattr(board, 'warnings', []) or []:
    print('  note:', w)
L = config.pen_length(setup)
print(f'PEN    {L*1e3:.1f} mm flange -> tip (from {config.setup_origin("pen", "length_mm")}), '
      f'tip offset {setup["pen"].get("tip_offset_mm")} mm' if L else 'PEN    not set!')
if hpath is None:
    sys.exit('HOLE   no hole calibration file')
hole = Hole.from_yaml(hpath, setup, board)
x, y, h = board.from_base(hole.centre)
print(f'HOLE   {hpath}  ({hole.source})')
print(f'  centre {np.round(hole.centre, 4).tolist()} m = board ({x:.1f}, {y:.1f}) mm, '
      f'{h*1e3:.1f} mm above the board plane, diameter {hole.diameter*1e3:.1f} mm')
mid = board.from_base(board.marker_middle_base())
print(f'  board middle is at ({mid[0]:.1f}, {mid[1]:.1f}) mm: the hole is '
      f'{np.hypot(x - mid[0], y - mid[1]):.1f} mm from it')
if L and h * 1e3 > L * 1e3 - 30:
    print('  WARNING: the hole is higher above the board than the pen can reach through it')
