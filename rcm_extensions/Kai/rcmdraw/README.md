# rcmdraw

The app for drawing through the hole. Large parts come from EraseBot (erasing assignment), without erasing, ink
detection, tool station and gripper.

## Folders

| Path | What | From |
|---|---|---|
| `rcmdraw/drawing/` | SVG pipeline, hatching, stroke order | EraseBot, unchanged |
| `rcmdraw/board.py`, `calibration.py` | Board geometry, board calibration with the ArUco markers | EraseBot |
| `rcmdraw/vision/` | Marker detection, rectification, RealSense camera | EraseBot |
| `rcmdraw/robot/plans.py` | Smooth paths (rounded corners, no velocity jump), minimum jerk | EraseBot |
| `rcmdraw/robot/pose_runner.py`, `pose.py`, `home.py`, `joint_move.py`, `system.py`, `touch.py` | Cartesian pose control with force limiter, home pose, joint moves, real-time setup, touch calibration | EraseBot |
| `rcmdraw/robot/rcm.py` | RCM geometry: (u, v, lift) -> tool-tip pose through the hole centre; hole clearance; workspace check (drawing circle, hole, flange above the plate) | new |
| `rcmdraw/robot/rcm_plans.py` | Strokes -> motion plan through the hole: approach, insert upright, strokes, pull out | new |
| `rcmdraw/robot/playback.py` | "Simulate" in the UI: plays the plan back (no robot, no physics) | new |
| `rcmdraw/robot/process.py`, `jobs.py` | Robot jobs in their own real-time process (as in EraseBot); job "home": joint move to the home pose | EraseBot, reworked |
| `rcmdraw/handeye.py` | Hand-eye calibration (flange -> camera) with the board markers as target, OpenCV calibrateHandEye | new |
| `rcmdraw/camera.py` | The one D435, shared by the live view and the calibrations | new |
| `rcmdraw/config.py`, `layout.py`, `preview.py` | Setup and calibration files (demo setup without them), placing the SVG in the drawing circle, board preview | new |
| `rcmdraw/ui/` | The three modes and the shared session state | new |
| `rcmdraw/contracts.py` | Data exchanged between the parts | EraseBot, trimmed |
| `app/`, `.streamlit/` | Streamlit entry point and theme (EraseBot's design) | EraseBot, reworked |
| `config/rcm_setup.yaml` | Drawing circle, hole and pen dimensions, flange-camera transform (team values); the UI saves to `rcm_setup.local.yaml` (not tracked), which wins | new |
| `config/robot_home.json` | Home pose (7 joint angles), shared by the team | EraseBot |
| `config/hole_calibration.yaml` | Hole calibration (from `hole_calibration/`), not there yet | – |
| `svg/` | Sample drawings | EraseBot |

## Start the UI

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once
.venv/bin/streamlit run app/streamlit_app.py                           # opens http://localhost:8501
```

| Mode | What |
|---|---|
| Drawing | Pick or upload an SVG, size (default 150 mm circle, max 200 mm) and shift, motion settings, board preview (EraseBot look: grid, markers, area outside the drawing circle shaded, moves dashed), check against the limits, Simulate (plays the plan back live), Stop; Draw on the robot comes with the robot runner |
| Calibration | Live camera with the detected markers; hand-eye calibration (guide the arm to 15+ views, Add view, Solve, Save); board calibration (camera or YAML); hole calibration (YAML) |
| Robot | Connection and live pose; home pose: Go to home, Stop, take the current pose or type it; dimensions (circle, hole, shaft, pen length) |

Order at the robot: Robot (connect, home) → Calibration (hand-eye once, then board, hole) → Drawing.

Without board and hole calibration the app uses a demo setup (hole 220 mm above the middle of a 450 x 300 mm board).

## Logs and debugging

Everything the app prints or logs is shown in the **Log** panel at the bottom of every page and written to
`logs/rcmdraw.log` (not tracked, rotates at 5 MB):

- Python logging of all modules (rcmdraw.* at DEBUG), with full tracebacks of errors in the UI
- everything on stdout and stderr (print(), Streamlit's messages, warnings)
- uncaught exceptions in background threads (pose monitor, camera, simulation)
- the robot process: its log lines, its traceback when a job fails, its stderr

The panel filters by level and text, follows live, and downloads the log as a file. It opens by itself when a new
error comes in, and a red chip at the top counts the errors. The terminal shows the same messages as before.

## Tests

```bash
python -m unittest discover -s tests
```

Needs `requirements.txt`; `requirements-robot.txt` for camera, simulation and robot.
