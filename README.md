# RCM-Draw: drawing through a fixed hole with the Franka FR3 (Group B)

The FR3 draws an SVG on the whiteboard with a pen fixed in a long extension. The pen passes through a 21 mm hole
in a plate 220 mm above the board, and the plate does not move. So the pen axis must always pass through the
hole centre (a remote centre of motion, RCM). The board is calibrated with 4 ArUco markers, as in the erasing
assignment.

## Folders

| Folder | What | Who |
|---|---|---|
| [`rcmdraw/`](rcmdraw/README.md) | App: lean UI, drawing pipeline, board calibration, RCM motion planning and control | Timo (motion planning, UI) |
| [`hole_calibration/`](hole_calibration/README.md) | Calibration of the hole centre in the robot base frame | TBD |
| [`simulation/`](simulation/README.md) | Simulation of the FR3 with pen extension, hole plate and board | TBD |
| [`docs/`](docs/PLAN.md) | Plan, the assignment ([`assignment.pdf`](docs/assignment.pdf)), the RCM reference paper and figures ([`reference/`](docs/reference/)) | – |
| [`cad/`](cad/) | CAD of the RCM tool (pen extension) and the assembly with the hole plate, STEP and STL | – |

## Drawing area

A circle on the board around the point below the hole: by default a drawing is scaled to 150 mm, 200 mm at most
(`rcmdraw/config/rcm_setup.yaml`).
