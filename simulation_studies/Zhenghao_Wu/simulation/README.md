# TASK3 sim: FR3 drawing on a whiteboard through a hole (MuJoCo)

Franka FR3 **without the Franka Hand**. The CAD tool (flange disc and Ø 19 mm tube) is on the flange, and the pen
sticks out of the tube. The tube passes through the 21 mm funnel hole of the CAD plate on three legs, 220 mm above
the board. The whiteboard is the same as in the TASK2 sim. Tool and hole sizes come from the team's
`rcmdraw/config/rcm_setup.yaml` and the meshes from `cad/`, so the sim follows them. Nothing is downloaded at run time.

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python test_model.py        # headless check -> ALL PASSED
python view.py              # viewer, pen through the hole (keys below)
python view.py --tip-from-flange 0.34   # other pen length: flange face -> tip (m)
python view.py --no-hole    # without the plate: ENTER puts the pen tip on the board <-> 6 cm above it
python draw.py              # draws ../rcmdraw/svg/robot-face.svg through the hole, live (ink on the board)
python draw.py --headless --svg ../rcmdraw/svg/impl-heart.svg   # no window: report + out/<name>_top.png, _3d.png, .mp4
python photo_circle.py      # tip 10 cm above the hole, photo with the flange camera, insert, draw a 100 mm circle
python photo_circle.py --headless   # no window: out/photo_circle_photo.png, _3d.png, _top.png, .mp4 + report
python vision_circle.py     # start 20 cm off the hole, find it with the camera, correct the calibration, insert, circle
python vision_circle.py --headless [--no-vision]   # no window: annotated photos, _3d.png, .mp4 + accuracy report
```

## Finding the hole with the camera (`vision_circle.py`, `vision.py`)

The robot is given a hole calibration that is off by `--hole-error` (default 1.5, −1.0, 1.0 mm: 1.8 mm sideways,
more than the 1 mm per side of the tube), the sim's true hole stays where `calib/hole.yaml` says. The pen starts
20 cm from the believed hole (`--start`, default 14 cm towards +y and 14 cm up), pointing at it. The flange camera
takes a photo; `vision.py` finds the hole's rim (the red ring) in it, cuts each rim pixel's ray with the plate's top
plane and fits a circle there (in the plane, so the perspective does not bias the centre). The arm moves upright
above that estimate and takes another photo: two views from different directions also give the plate's height
(triangulation), which a single view cannot. More photos until the estimate moves less than 0.05 mm. Then the app's
plan runs with the hole at the estimate. The report compares each estimate with the true hole and gives the stand
contacts during insertion and drawing; `--no-vision` runs the same with the calibration as it is.
Limits: the camera pose comes from the arm's joints and `CAMERA_POS`, so a hand-eye calibration error goes straight
into the estimate (the sim's camera is exactly where the model says). On the real plate the rim has to be segmented
from the plate's edge instead of a red ring.

## Photo, then a circle (`photo_circle.py`)

The pen starts upright with its tip 10 cm (`--above`) straight above the hole centre c. The arm holds still, then
the flange camera takes a photo (`out/photo_circle_photo.png`); the board's 4 ArUco markers are found in it with the
app's own detector (`rcmdraw.calibration.marker_centres_camera`) and placed in the base frame with the camera pose.
Then the app's plan runs from that pose (`rcm_strokes_plan`: down to the plate, insert, the circle around the point
below the hole, pull out), tracked by `draw.py`'s torque controller with its monitors. The viewer shows the photo in
its top-right corner; key `]` looks through the flange camera live (`[` or Esc back). It runs in real time by
default (`--speed`; the viewer's own rendering limits it to about x1.5 on a 4-core laptop). The `--headless` video
has the live camera image in its corner. The camera does not collide, so the report gives its closest distance to
the stand instead.

## Drawing through the hole (`draw.py`)

How it draws without touching or moving the stand:

1. **The app's plan.** The SVG goes through the team's pipeline (`rcmdraw`): strokes scaled into the 150 mm circle,
   the app's workspace check (tube clearance, circle, flange above the plate), then `rcm_strokes_plan`: insert upright
   through the hole, per stroke travel retracted / lower / press / draw / lift, pull out. Every pose has the pen axis
   through the hole centre c, so the tube stays centred in the hole.
2. **Stiff tracking with torques only**, as the team's runner does with Franka's Cartesian pose controller: task-space
   control at the pen tip with the arm's mass matrix (15 Hz in all 6 directions), gravity and Coriolis compensation,
   joint friction compensation for the planned joint velocities, a weak posture hold in the null space. Along the pen
   axis, force control as in the team's runner (`rcm_runner.py`): while pressing, the target moves along the axis
   until the push is the planned force (1 N).
3. **Monitors**: every contact with the plate or legs and its force, the tube's distance to the hole edge, the pen
   axis's distance from c, the tracking error, the push on the board, and the ink (where the tip presses the board).

Result for robot-face.svg (6 strokes, 576 mm, 71 s, up to 17.5° tilt): **0 contacts with the stand (0 N)**, tube at
least 0.30 mm from the hole edge, pen axis within 0.15 mm of c, tracking within 0.32 mm, push up to 1.2 N, ink within
0.45 mm (mean) of the planned strokes. The stand is fixed in the sim; 0 N on it means nothing would push it.

Viewer keys: **ENTER** pen on the board <-> lifted 10 mm along its axis; **SPACE** next tip point:
below the hole, then 8 points on the default 150 mm drawing circle (tilt 18.8°). Every pose keeps
the pen axis through the hole centre; the terminal prints the tilt, the axis distance from the centre and
the clearance to the plate (and any contact with it).

## Files

| File | What |
|---|---|
| `config.py` | Every number; tool and hole sizes are read from `rcmdraw/config/rcm_setup.yaml`. **MEASURE** = estimate |
| `sim_model.py` | `build_model(board, hole)` builds the MuJoCo model; `ik(...)` poses the arm (damped least squares) |
| `board.py` | Board frame from `calib/board.yaml` (base <-> board coordinates) |
| `hole.py` | Hole from `calib/hole.yaml`; `rcm_pose(...)`: tip pose with the pen axis through the hole centre (docs/PLAN.md) |
| `view.py` | Viewer (kinematic: the arm is posed by IK, no physics) |
| `draw.py` | Draws an SVG through the hole in the physics sim (the app's plan, torque control, ink, contact monitors) |
| `photo_circle.py` | Tip 10 cm above the hole, photo with the flange camera (markers checked), insert, draw a circle |
| `vision_circle.py` | Start 20 cm off the hole, find the hole with the camera, correct a wrong calibration, insert, draw a circle |
| `vision.py` | Hole rim in an image -> hole centre in the base frame (circle fit in the plate plane, several views) |
| `test_model.py` | Builds the model, checks tool length, reach through the hole (joint limits, clearance against the app's funnel formula, flange height), hole-edge contact and that physics steps |
| `calib/board.yaml` | Board pose in the robot base frame |
| `calib/hole.yaml` | Hole centre c and plate normal in the robot base frame (format of `hole_calibration/README.md`) |
| `../cad/RCM_tool.STL`, `../cad/RCM_assembly.STL` | Tool and hole plate meshes (CAD, mm), used as they are |
| `../../../simulation/models/franka_fr3/` | FR3 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_fr3` (commit 370c439, Apache-2.0, see its LICENSE). Only `fr3.xml` and the meshes it uses |

## Environment

**Robot.** FR3, 7 joints. The base is at the world origin, z points up. Menagerie's position
actuators are turned into **torque motors** with ctrl range ±(87, 87, 87, 87, 12, 12, 12) Nm,
so `data.ctrl[:7]` is the joint torque. Gravity is **not** compensated by the model: add
`data.qfrc_bias[:7]` yourself, as the real FCI does. Timestep 1 ms (1 kHz, like the FCI).

**Tool** (CAD, all along the flange z axis; its first 2.5 mm is a spigot inside the flange):

| From | To | Distance |
|---|---|---|
| link7 origin | flange face | 107 mm |
| flange face | end of the flange disc (Ø 63 mm) | 7.5 mm |
| flange face | tube end (Ø 19 mm, 15.1 mm bore for the pen) | 257.5 mm |
| tube end | pen tip (pen Ø 15 mm, MEASURE) | 92.5 mm |
| **flange face** | **pen tip** | **350 mm** (measured: ~35 cm) |

In every pose the tube is in the hole, and it leaves only 1 mm per side upright, 0.17 mm at the edge of the 150 mm
circle (the sim measures the same as `rcmdraw.robot.rcm.hole_clearance`). About 157 mm is the largest circle
with 0.1 mm left; `draw_circle.max_mm: 200` in the setup cannot be drawn with the Ø 19 tube.

**Names in the model:**

| Name | Kind | What |
|---|---|---|
| `tcp` | site | pen tip, the point to control. Its z axis points out of the tip |
| `pen_tip` | geom | contact sphere at the tip (r 4 mm, friction 0.3, compliant like a felt tip, so the contact stays steady while sliding) |
| `tool_disc`, `tube`, `pen` | geom | tool collision shapes (disc and tube hidden, group 3). `tool_mesh` is the CAD tool (visual) |
| `board` | geom | board box, top face = drawing plane |
| `hole` | site | hole centre c (the RCM point); its z axis is the plate normal |
| `plate*`, `stand*` | geom | hole plate (convex wedges with the funnel profile) and lobes/legs (convex pieces of the CAD): they collide, hidden. `stand_mesh` (the CAD) and `rim` (red ring on the hole) are what you see |
| `tool`, `pen` | body | children of `fr3_link7`; `tool` is at the flange face |
| `flange_cam` | camera | D435 colour camera beside the flange disc, looking along the pen: 1280 x 720, 42.5° vertical field of view (`CAMERA_*` in `config.py`). Render it with `mujoco.Renderer(m, 720, 1280)` and `update_scene(d, camera="flange_cam")`; `camera_intrinsics(m)` gives K |
| `camera_optical` | site | its optical frame (z viewing direction, x right, y down), the frame of the app's `T_flange_camera`. `camera_body`, `camera_lens`, `camera_bracket` are visual geoms |
| `qpos[:7]`, `qvel[:7]`, `ctrl[:7]` | | arm joints, joint velocities, joint torques |

**Board** (`calib/board.yaml`, robot base frame, m). It is flat with its top face 1 cm below the robot base,
on the robot's right (−y). The ArUco markers (DICT_4X4_50, 50 mm, id i at corner i) are 450 × 300 mm apart
centre to centre: 0 (0.15, −0.55), 1 (0.60, −0.55), 2 (0.60, −0.25), 3 (0.15, −0.25).
The board frame has its origin at marker 0, x towards marker 1 and z up out of the board.
The board box covers the markers plus a 5 cm margin. A table plane sits just under it.
To use a real calibration, replace the file: only `T_base_drawing` and `marker_centres_base` are read.
The board texture shows the 150 mm drawing circle (blue) and a cross at the point below the hole.

**Hole plate** (CAD, `calib/hole.yaml`). The hole is a funnel: Ø 21 mm at the plate's bottom face, its top edge
rounded R5 up to the 5 mm top face (Ø 31 mm there). The hole centre c is the centre of the narrowest section,
220 mm above the board centre, at (0.375, −0.40, 0.21). The CAD stand is placed with its hole centre at c.
MuJoCo collides with convex shapes only, so the round part of the plate is 96 convex wedges with the funnel
profile (the hole is exact to ~0.01 mm), and the lobes and legs are small convex pieces of the CAD surface.
`hole_contacts(m, d)` lists the contacts with the stand, `hole_clearance(m, d)` the closest robot or tool part.
A real `hole_calibration.yaml` in the same format can replace the file.

**Reach.** With the pen axis through the hole centre, the IK reaches the point below the hole and 8 points on the
150 mm circle, on the board and lifted 10 mm, with all joints inside their limits, no contact with the stand,
at least 0.17 mm clearance for the tube, and the flange disc ≥ 91 mm from the plate (setup: 30 mm) (`test_model.py`).

## What is not in it (yet)
- `view.py` poses the arm with IK; `draw.py` has the physics and the controller. Neither is the app's runner yet.
- The camera mount is a guess (`CAMERA_POS`, MEASURE): set it from the hand-eye calibration once there is one
  (`rcm_setup.yaml` `camera.T_flange_camera`). The camera is visual only: it does not collide.
- The masses and the pen diameter are estimates (MEASURE in `config.py`).
- No insertion move: the viewer starts with the tube already through the hole (the pen and the Ø 19 tube do pass
  the Ø 21 hole from above, with 1 mm per side).

## Still to add (from the plan)

- A pylibfranka-like interface (as in the erasing assignment), so the app's code runs on the simulator and on the FR3.
- The flange camera as the app's simulated camera (it now exists in the model: `flange_cam`).
