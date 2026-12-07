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
| `rcmdraw/contracts.py` | Data exchanged between the parts | EraseBot, trimmed |
| `app/` | Lean Streamlit UI (Setup, Drawing, Run) | new (skeleton) |
| `config/rcm_setup.yaml` | Drawing circle, hole and pen dimensions | new |
| `svg/` | Sample drawings | EraseBot |

## Tests

```bash
python -m unittest discover -s tests
```

Needs `requirements.txt`; `requirements-robot.txt` for camera, simulation and robot.
