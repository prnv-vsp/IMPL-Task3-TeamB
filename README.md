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
| [`docs/`](docs/PLAN.md) | Plan, the assignment ([`assignment.pdf`](docs/assignment.pdf)), the RCM reference paper and figures ([`reference/`](docs/reference/)), videos and screenshots of the lab runs ([`media/`](docs/media/), see [Results](#results)) | – |
| [`cad/`](cad/) | CAD of the RCM tool (pen extension) and the assembly with the hole plate, STEP and STL | – |

## Drawing area

A circle on the board around the point below the hole: by default a drawing is scaled to 150 mm, 200 mm at most
(`rcmdraw/config/rcm_setup.yaml`).

## Results

Lab runs on 14 Dec 2026. Videos: phone recordings, scaled to 720p, without sound. Click a picture to open the video.

| Circle | Bat logo | Robot face |
|---|---|---|
| [![Circle through the hole](docs/media/2026-12-14_1708_circle.jpg)](docs/media/2026-12-14_1708_circle.mp4) | [![Bat logo through the hole](docs/media/2026-12-14_1710_bat.jpg)](docs/media/2026-12-14_1710_bat.mp4) | [![Robot face through the hole](docs/media/2026-12-14_1712_robot-face.jpg)](docs/media/2026-12-14_1712_robot-face.mp4) |
| **Robot face, smaller** | **Robot arm (uploaded SVG)** | **Bat logo, second run** |
| [![Smaller robot face through the hole](docs/media/2026-12-14_1719_robot-face-small.jpg)](docs/media/2026-12-14_1719_robot-face-small.mp4) | [![Robot arm through the hole](docs/media/2026-12-14_1735_robot-arm.jpg)](docs/media/2026-12-14_1735_robot-arm.mp4) | [![Bat logo, second run](docs/media/2026-12-14_1737_bat.jpg)](docs/media/2026-12-14_1737_bat.mp4) |

Before the runs through the hole: the bat logo without the hole plate
([video](docs/media/2026-12-14_1633_bat-without-plate.mp4)).

### The UI (Drawing page)

The drawing in the 200 mm drawing circle around the point below the hole (`+`), with strokes, pen-down length,
duration and the largest pen tilt in the hole. The dashed lines are the pen-up moves between strokes.

| | |
|---|---|
| ![Robot face, 150 mm](docs/media/ui-drawing-robot-face.png) | ![Bat logo, 150 mm](docs/media/ui-drawing-bat.png) |
| ![IMPL heart with the motion settings](docs/media/ui-drawing-impl-heart-motion.png) | ![Uploaded SVG (robot arm), 125 mm](docs/media/ui-drawing-robot-arm.png) |
| ![Uploaded SVG with the motion settings](docs/media/ui-drawing-robot-arm-motion.png) | ![Run log of a run stopped by a reflex](docs/media/runlog-reflex-2026-12-07.png) |

The last picture is the plot of a run log from 7 Dec 2026 (`logs/runs/*.npz`): commanded and measured tip, the run
stopped by a reflex at 19.8 s (velocity / acceleration discontinuity of the Cartesian motion generator). The rate
limiter and the 1 kHz loop in [`rcmdraw/`](rcmdraw/README.md) came from runs like this one.
