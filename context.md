# Context: RCM drawing on the FR3 (Task 3) — state on 2026-12-07

Pen through a hole (remote centre of motion), tool directly on the flange, no Franka Hand.
Lab PC: `tum-impl-pc2`, robot `172.16.0.2`, rcmdraw in `~/Desktop/IMPL-Task3-TeamB/rcmdraw`.

## Git rules
- Task 3 (`prnv-vsp/IMPL-Task3-TeamB`): commit and push **only to `Yash`**. `main` only when Yash asks for a
  specific change (done so far: hole circle fit f175908, hand-eye save fix 7758ef7).
- Task 2 (`prnv-vsp/IMPL-task2-TeamB`): touch-calibration work is on `pen-touch-ik-fallback` (not merged to main).
- The lab PC stays on its branch and takes single files: `git fetch && git checkout origin/Yash -- <files>`.

## Calibration in use on the lab PC (`rcmdraw/config/`)
| What | File | Value |
|---|---|---|
| Board | `board_calibration.local.yaml` (copy of `corrected_plane_pen.yaml`) | plane touched by the pen at 5 points: `-0.013343 x +0.013274 y +0.999823 z +0.014220 = 0`, 1.08° tilt, contacts within 0.04 mm |
| Old board | `board_calibration.local.yaml.bak-17deg-*` | camera plane 17:10 today, 17° tilted, 0.42–0.57 m below base: **wrong** |
| Pen | `rcm_setup.local.yaml` | `length_mm: 336.3` (pivot TCP), `tip_offset_mm: [-0.56, -1.33]` |
| Hole | `hole_calibration.local.yaml` | **virtual**: 220 mm above the middle of the 4 markers, Ø30 mm (plate 5 mm, fillet 5 mm from `rcm_setup.yaml`) |
| Touch result | `tcp_touch.local.yaml` | 5 contacts +15…+20 mm above the 30 Nov camera plane; estimate 353.7 mm flange→tip if the camera height were right |

Open on the board: the markers form a trapezoid (P1–P2 266 mm, P3–P0 350 mm, 65 mm skew). Measure the 4 marker
distances with a ruler: if they are a rectangle, the in-plane corner positions (camera) are wrong.

## Tools
- **Draw without the UI** (`rcmdraw/robot/draw_cli.py`, Yash): same plan and robot job as the Draw button.
  ```bash
  .venv/bin/python -m rcmdraw.robot.draw_cli 172.16.0.2 --line 30 --control position --pen-length 350 --plan-only
  .venv/bin/python -m rcmdraw.robot.draw_cli 172.16.0.2 --line 30 --control position --pen-length 350 --home
  .venv/bin/python -m rcmdraw.robot.draw_cli 172.16.0.2 --svg svg/circle-100mm.svg --diameter 50 --home --dry-run 20
  ```
  `--control impedance|position`, `--depth MM`, `--dry-run GAP_MM`, `--pen-length MM` (350 = tip ~13.7 mm in the air),
  `--line MM --angle DEG`, `--diameter` = circle the drawing's bounding box is fitted into (circle SVG comes out at
  0.71×), `--board/--hole` other files. Ctrl-C = smooth stop.
- **Plan plot** `--plot plan.png [--start X,Y,Z]`: written, tested, **not committed yet** (uncommitted in the Yash worktree).
- Helper scripts on the lab PC in `rcmdraw/config/` (pasted by hand, run with `PYTHONPATH=. .venv/bin/python …` if they import rcmdraw):
  `check_draw_setup.py` (board/hole/pen as the UI sees them), `run_timeline.py` (run log every 0.25 s),
  `run_end.py` (last 1.5 s at 10 ms), `plot_run_3d.py [--last S]` (3D plot of a run log), `save_corrected_plane.py`.
- Run logs: `rcmdraw/logs/runs/draw-*.npz` (now also saved when libfranka raises).
- Task 2 touch calibration (`calibration/tcp_calibration.py` on `pen-touch-ik-fallback`): `--flange-length 336.3`
  (subtracts the 103.4 mm Hand TCP), collision board taken from the `--board` corners. Board file for it:
  `calibration/board_calibration.yaml` (written by `make_board_yaml.py`, the 30 Nov plane).

## What we learned
1. **Low hole → huge flange swings.** The planner limits only the tip speed. Hole 50 mm above the board with a 336 mm
   pen: flange up to 339 mm/s, 2.9 m/s² → impedance arm lagged 26 mm → RCM safety stop. Hole 220 mm: flange ≤ 80 mm/s.
2. **Impedance control tracks poorly** (up to 30 mm lag). Position control (joint impedance, `--control position`)
   tracked within 3.9 mm, 0.3 mm mean.
3. **RCM feedback oscillates under position control** (±1.7 mm in the commanded pose) → `cartesian_motion_generator_
   velocity/acceleration_discontinuity`. Now off for position control.
4. **Stroke speed ramps are constant-acceleration** (`a_tan` 0.5 m/s²) → acceleration steps at stroke start/end
   (jerk 358 m/s³, rot 1623 rad/s³). `--line` uses one minimum-jerk move (jerk 2 m/s³). Curves (circle) still use the
   ramps: needs a change in `plans.py` SmoothPath (Timo's code) for S-curve speed.
5. **Status display freezes** on the lab PC during a draw job ("connecting to the robot" until the end): the robot
   process runs SCHED_FIFO 80 on one core; its status thread probably gets no time. Safety checks run in the loop, unaffected. Not fixed.
6. **Force estimate offset −1.3 N** along the pen in the air: tool mass not set in Desk ("no end effector"). Set the real mass.

## Next steps
1. Lab PC: take the 4 files from Yash (`draw_cli.py jobs.py rcm_runner.py rcm_plans.py`), run the 30 mm line with
   position control in the air (`--pen-length 350`), check the log says `RCM feedback off`, plot it.
2. Commit the `--plot` option (draw_cli.py) to Yash.
3. Smooth (S-curve) speed for curved strokes, then the circle with position control.
4. Real drawing: `--depth` from 0 upwards in 0.1–0.2 mm steps (stiff control, 4 N stop).
5. Desk payload; ruler check of the markers; status freeze.
6. Paused: rcmdraw touch-calibration job (`robot/touch.py` changes uncommitted in the Yash worktree, no jobs/UI yet).

## Commits (Yash, beyond main)
3aec7aa dry-run gap in the UI · 6616194 draw_cli · 53bc0c9 position control · 6c15303 run log on libfranka errors ·
58ec9f4 `--line`, min-jerk lines, RCM feedback off under position control.
Task 2 `pen-touch-ik-fallback`: c95aa8e detour over the board · 17c06cd `--flange-length` · b56fd84 board from file.
