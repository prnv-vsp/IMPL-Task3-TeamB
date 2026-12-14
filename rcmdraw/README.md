# rcmdraw

The app for drawing through the hole. Large parts come from EraseBot (erasing assignment), without erasing, ink
detection, tool station and gripper.

Videos of the lab runs and screenshots of the UI: [Results](../README.md#results) in the top-level README.

## Folders

| Path | What | From |
|---|---|---|
| `rcmdraw/drawing/` | SVG pipeline, hatching, stroke order | EraseBot, unchanged |
| `rcmdraw/board.py`, `calibration.py` | Board geometry, board calibration with the ArUco markers | EraseBot |
| `rcmdraw/vision/` | Marker detection, rectification, RealSense camera | EraseBot |
| `rcmdraw/robot/plans.py` | Smooth paths (rounded corners, no velocity jump), minimum jerk | EraseBot |
| `rcmdraw/robot/pose_runner.py`, `pose.py`, `home.py`, `joint_move.py`, `system.py`, `touch.py` | Cartesian pose control with force limiter, home pose, joint moves, real-time setup, touch calibration (`touch.py`: also the 4 corner points and the smooth descents of the automatic board touch, job `touch_board` in `jobs.py`) | EraseBot |
| `rcmdraw/robot/rcm.py` | RCM geometry: (u, v, lift) -> tool-tip pose through the hole centre; hole clearance; workspace check (drawing circle, hole, flange above the plate) | new |
| `rcmdraw/robot/rcm_plans.py` | Strokes -> motion plan through the hole: approach, insert upright, strokes, pull out | new |
| `rcmdraw/robot/rcm_runner.py` | The 1 kHz drawing loop: between readOnce and writeOnce only the rate limiter on a pose computed in advance (position control: all poses computed before the motion); sensing, force control, safety checks, run log and the next pose while waiting for the robot's next message | new |
| `rcmdraw/robot/rate_limit.py` | Rate limiter against the robot's accepted command (as libfranka's, missing in pylibfranka's readOnce / writeOnce path): a lost command does not become a jump; limits far below the FR3's Cartesian maxima (joint jerk) | new |
| `rcmdraw/robot/rt_setup.py`, `loop_bench.py`, `runlog_report.py` | Real-time checks of this PC (Robot page); loop benchmark without the robot; the tick report of a run log (what led to a reflex): `.venv/bin/python -m rcmdraw.robot.runlog_report logs/runs/draw-20261214-165251.npz` (one run) | new |
| `rcmdraw/robot/tcp_pivot.py` | Pen length (flange -> tip) by pivoting the tip about a fixed point, as on a UR ("4-point TCP"): hand-guide, record 4+ tilted poses, least squares. Read only: `.venv/bin/python -m rcmdraw.robot.tcp_pivot 172.16.0.2` (`--selftest`, `--save-setup`) | new |
| `rcmdraw/robot/tip_circle.py` | Circle through 3+ points touched with the pen tip (tip = R t + p with the calibrated pen): centre, radius, normal in 3D, e.g. the hole edge. Read only: `.venv/bin/python -m rcmdraw.robot.tip_circle 172.16.0.2` (`--save-hole --depth-mm 5 --board-normal` writes `hole_calibration.local.yaml`; `--selftest`) | new |
| `rcmdraw/robot/touch_cal.py` | Board plane and hole from points touched with the pen tip (Calibration page): plane through 3+ board points replaces the camera's height and tilt (kept as the board file's `touch` section), circle through 3+ points on the hole edge moved down to the narrowest section | new |
| `rcmdraw/robot/plan_plot.py`, `draw_cli.py` | Plot of a planned drawing (tip, flange, pen through the hole; speeds, height, tilt): Drawing page and `draw_cli --plot`. `draw_cli`: draw without the UI (Yash) | new |
| `rcmdraw/robot/playback.py` | "Simulate" in the UI: plays the plan back (no robot, no physics) | new |
| `rcmdraw/robot/process.py`, `jobs.py` | Robot jobs in their own real-time process (as in EraseBot); job "home": joint move to the home pose (refused while the pen is in the hole); job "pull_out": the pen up along its axis out of the hole; a draw or touch job whose plan finished goes home afterwards (not after a Stop or a reflex: the pen may still be in the hole or on the board) | EraseBot, reworked |
| `rcmdraw/handeye.py` | Hand-eye calibration (flange -> camera) with a ChArUco board as target (Calitar print: 10 x 7 squares, 23.6 mm squares, 17.2 mm markers as printed, DICT_5X5), OpenCV calibrateHandEye | new |
| `rcmdraw/camera.py` | The one D435, shared by the live view and the calibrations | new |
| `rcmdraw/config.py`, `layout.py`, `preview.py` | Setup and calibration files (demo setup without them), placing the SVG in the drawing circle, board preview | new |
| `rcmdraw/ui/` | The three modes and the shared session state | new |
| `rcmdraw/contracts.py` | Data exchanged between the parts | EraseBot, trimmed |
| `app/`, `.streamlit/` | Streamlit entry point and theme (EraseBot's design) | EraseBot, reworked |
| `config/rcm_setup.yaml` | Drawing circle, hole and pen dimensions, flange-camera transform (team values); the UI saves to `rcm_setup.local.yaml` (not tracked), which wins | new |
| `config/robot_home.json` | Home pose (7 joint angles), shared by the team | EraseBot |
| `config/*.local.yaml`, `robot_home.local.json` | This PC's calibrations, not tracked, loaded on every start: `rcm_setup.local.yaml` (dimensions, hand-eye, TCP / pen length), `board_calibration.local.yaml`, `hole_calibration.local.yaml`, `hand_eye.local.yaml` / `tcp_pivot_calibration.local.yaml` (the recorded views / poses), `robot_home.local.json` (home pose; without it the team's `robot_home.json`) | – |
| `svg/` | Sample drawings | EraseBot |

## Start the UI

As in EraseBot: on a fresh PC (e.g. the robot's interface PC) run the setup once. It installs the missing system
packages (`python3-venv`, `python3-pip`, `git`; asks for sudo only then), creates `.venv`, installs everything, checks
camera, simulation, robot library and real-time, and creates the double-click launcher `RCMDraw.desktop`:

```bash
./setup_pc.sh                # again any time; ./setup_pc.sh --fresh rebuilds the .venv
sudo ./tune_realtime.sh      # robot PC, every session (or the Robot page: Tune this PC): core 2 to itself, governor, robot core
                             # never sleeps (others may: no throttling), network card, limits, ping test; undo: sudo ./tune_realtime.sh --undo
sudo ./setup_realtime.sh     # robot PC only, optional, once: real-time permissions, CPU performance, core 2 isolated
                             # (saves the old settings first; undo: sudo ./restore_realtime.sh; then reboot)
./make_offline_bundle.sh 3.10   # PC without internet: on a PC with internet, then copy offline_wheels/ over
```

Then double-click `RCMDraw.desktop` (if Ubuntu asks: right-click, "Allow Launching"), or:

```bash
./start_rcmdraw.sh      # also installs missing optional packages (camera, mujoco, pylibfranka) on every start
./stop_rcmdraw.sh
```

The start script runs Streamlit in the background (headless: no e-mail prompt, no account needed; it only serves
http://localhost:8501 on this computer), opens the browser and logs to `logs/streamlit.log`. Another port:
`RCMDRAW_PORT=8502 ./start_rcmdraw.sh`. By hand:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once
.venv/bin/streamlit run app/streamlit_app.py                           # opens http://localhost:8501
```

| Mode | What |
|---|---|
| Robot | Connection and live pose; home pose: Go to home (refused while the pen is in the hole), Pull out of the hole (after a stop or a reflex: slowly up along the pen until the tip is 30 mm above the plate), Stop, take the current pose or type it; real-time setup of this PC: Tune this PC (this session) / Undo the tuning (`tune_realtime.sh`), what is applied (kernel, limits, governor, robot core free and awake, its interrupts, network card, reboot pending), Communication test (5 s, the robot holds still: are packets lost without our computing?), Loop benchmark (the drawing loop on a simulated arm: our computing time per tick on this PC), and any setup script run as root (pkexec password dialog; `rcmdraw/*.sh` or any path); dimensions (circle, hole, shaft, pen length); camera (Auto: D435, else simulated; D435 only; simulated) |
| Calibration | Live camera with the detected markers; hand-eye calibration with the ChArUco board (board sizes in the expander; guide the arm to 15+ views, Add view, Solve, Save); TCP (pen length): tip on one fixed point, hand-guide 4+ tilted poses, Record pose, Save (Yash's pivot method, reads only); board calibration (camera or YAML), its plane corrected by touching: automatically (the robot touches 4 points a set distance (60 mm) diagonally from the markers' inner corners, position control, the same stop force at every point; hole plate off) or by hand-guiding the pen tip to 3+ points; hole calibration (YAML, or by touching 3+ points on its edge) |
| Drawing | Pick or upload an SVG, size (default 150 mm circle, max 200 mm) and shift, motion settings, board preview (EraseBot look: grid, markers, area outside the drawing circle shaded, moves dashed), check against the limits, Simulate (the drawing job on the MuJoCo sim, viewer + live board view; without mujoco: playback on the board view), Stop, Draw on the robot (or in the MuJoCo sim) with live RCM error and forces, dry run (gap), position control (default: depth, depth tilt), position + force only while drawing (admittance along the pen or along the board normal) or impedance + force, plot of the planned path (from the robot's pose now) |

Every calibration tab (Hand-eye, TCP, Board, Hole) shows on top what is loaded and from where (this PC's file, the
team file, loaded by hand, or none), its data, "Save to a file", and "Load from a file": for this session only (this
PC's own is used again after a reload) or saved on this PC. By default this PC's files are used; calibrations made
before (also `hand_eye.local.yaml` / `tcp_pivot_calibration.local.yaml` alone, an old `hole_calibration.yaml`) load
as they are.

Order at the robot: Robot (connect, home) → Calibration (hand-eye once, then board, hole) → Drawing.

Camera: as in EraseBot, "Auto" uses the D435 when it is plugged in and free, else a simulated camera that shows the
ChArUco board (to try the Calibration page without hardware; calibrations from it are refused). Plugging the D435 in
switches over by itself, and an unplugged D435 is opened again. "No camera: …" says why the D435 does not open
(pyrealsense2 missing, not plugged in, or another program such as realsense-viewer has it).

Without board and hole calibration the app uses a demo setup (hole 220 mm above the middle of a 450 x 300 mm board).

## Try it in the MuJoCo sim

```bash
.venv/bin/pip install -r ../simulation/requirements.txt                # once: mujoco (start_rcmdraw.sh does it)
./start_rcmdraw.sh
```

Drawing → **Simulate**: the drawing job runs on the MuJoCo sim, a viewer window opens (and stays open until you close
it or simulate again) and shows the ink where the pen presses on the board (Pranav's draw.py), and the board view shows the drawn line live, as on the real robot. With the robot IP **`sim`**
(Robot page) Go to home and Draw on the robot run on the sim too. The robot jobs run unchanged on the sim: the robot process gets `simulation/franka_sim/pylibfranka.py` instead of the real
pylibfranka, which emulates the FR3's joint and Cartesian pose controllers on the sim's FR3 with the CAD tool and
hole stand. A viewer opens while a job runs (in real time). Board, hole and pen length (350 mm) are the sim's
(`simulation/calib`). Simulate always starts upright above the hole; with the robot IP `sim` the arm's pose is kept
between jobs (`simulation/.sim_state.json`).

The drawing job inserts the pen upright through the hole, draws (default: position control, the pen a set depth into
the board; with admittance or impedance the force along the pen or the board normal is held, default 1 N, set in
Drawing → Motion; safety stop 3 N above it, at least 4 N), pulls it out, and stops smoothly when the pen axis is more
than 2 mm from the hole centre or a force in the board plane goes above 6 N (the tube against the hole edge). Each run is saved to `logs/runs/draw-*.npz` (measured and commanded tip,
RCM error, forces) for plots.

In the sim a 120 mm drawing runs through; from ~135 mm on the Ø19 tube touches the hole edge (0.17 mm room at
150 mm, the RCM error while landing is up to ~0.6 mm) and the run stops.

## Logs and debugging

Everything the app prints or logs is shown in the **Log** panel at the bottom of every page and written to
`logs/rcmdraw.log` (not tracked, rotates at 5 MB):

- Python logging of all modules (rcmdraw.* at DEBUG), with full tracebacks of errors in the UI
- everything on stdout and stderr (print(), Streamlit's messages, warnings)
- uncaught exceptions in background threads (pose monitor, camera, simulation)
- the robot process: its log lines, its traceback when a job fails, its stderr

The panel filters by level and text, follows live, and downloads the log as a file. It opens by itself when a new
error comes in, and a red chip at the top counts the errors. The terminal shows the same messages as before.

## Robot errors

- **After a stop or a reflex with the pen in the hole**: Robot page → *Pull out of the hole* (slowly up along the
  pen), then *Go to home*. Go to home refuses while the pen is in the hole: a joint move would drag the tube through
  the plate. Without a calibrated pen length this is not checked.
- **Reflex while drawing** (`cartesian_motion_generator_*_discontinuity`, `communication_constraints_violation`): the
  Robot log shows the timing line (CPU clock of the robot core, our computing time per tick, ticks where the robot's
  message was already waiting) and the last ticks: our command, what the robot made of it (its acceleration, its
  joint acceleration steps), the command success rate, and for slow ticks which part of our work took the time. The
  same from the saved run: `runlog_report` above. Before drawing: *Tune this PC* (after every reboot), the checks
  table green.
- Environment variables of the robot process: `RCMDRAW_CPU` (its core, default 2), `RCMDRAW_MLOCK=1` (lock its memory;
  off by default: on the lab PC it made the loop slower).

## Tests

```bash
python -m unittest discover -s tests          # several minutes: the drawing tests run whole plans at 1 kHz
python -m unittest tests.test_rcm_runner      # one file
```

Needs `requirements.txt`; `requirements-robot.txt` for camera, simulation and robot.
