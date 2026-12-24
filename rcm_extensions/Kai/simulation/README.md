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
python view.py --max-circle # shared robot plan for the largest safe circle; press SPACE to run it
python view.py --max-circle --physics # MuJoCo dynamics dry run (5 mm above the board)
python view.py --max-circle --physics --contact # include simulated pen-board contact
python view.py --max-circle --physics --draw-scale 2 # only draw the circle at 2x
python view.py --max-circle --physics --free-space --draw-scale 2 # fixed-orientation circle in free space
python view.py --max-circle --physics --rcm-only --draw-scale 2 # RCM controller on, environment hidden
python view.py --max-circle --physics --rcm-only --draw-scale 5 # live tracking and RCM error markers
python view.py --max-circle --physics --rcm-only --draw-scale 5 --pause-at 3.288 # freeze at measured 5x error peak
python view.py --max-circle --physics --circle-only --draw-scale 5.6666667 # board and hole plate visible, circle only
python view.py --max-circle --physics --hole-scale 2 # only speed up hole passage
python view.py --max-circle --physics --move-scale 2 # only speed up insertion/lifting/travel
python physics_check.py             # one full-circle dry-run at 1x
python physics_check.py --draw-scale 2 # speed up circle drawing only
python physics_check.py --free-space --draw-scale 2 # fixed-orientation circle; no board, plate or RCM control
python physics_check.py --rcm-only --draw-scale 2 # direct RCM circle only; no insertion/travel or plate geometry
python physics_check.py --draw-scale 2 --move-scale 2 --hole-scale 2 # speed up every phase
python physics_check.py --sweep      # full-circle runs at 1x, 1.5x, 2x, 3x, and 5x
python physics_check.py --sweep 0.5 1 2 3 # choose speed scales
python physics_check.py --contact --sweep 0.5 1 # include simulated board contact
python view.py --tip-from-flange 0.34   # other pen length: flange face -> tip (m)
python view.py --no-hole    # without the plate: ENTER puts the pen tip on the board <-> 6 cm above it
```

Viewer keys: normally, **ENTER** toggles the pen between the board and a 10 mm lift, and **SPACE** steps
through the point below the hole and 8 points on the default 150 mm drawing circle. With `--max-circle`,
**SPACE** starts or pauses the shared robot RCM plan for a complete maximum-safe circle. The same `Stroke`
generator and `RcmPlan` are used by the robot application; the viewer executes that plan kinematically with IK.
The terminal prints the circle diameter and, for manual poses, the tilt, axis distance and plate clearance.
With `--max-circle --physics`, an inertia-aware operational-space controller tracks the plan using
gravity-compensated joint torques, task-space acceleration feedforward, and the FR3 torque-rate limit. Its RCM
feedback uses the derivative of the complete axis-to-hole error, including both tool translation and rotation; the
default run is retracted 5 mm from the board at 1x planned speed.
`--hole-scale`, `--move-scale` and `--draw-scale` independently set the speed through the hole, during insertion/
lifting/travel, and while drawing the circle. `--speed-scale` multiplies all three. Speed scales can be swept up to 10x. **SPACE** starts the run.
In physics mode, live markers show the cyan target tip, yellow actual tip, and a light-gray tip-tracking error line.
For RCM plans, a green marker shows the calibrated hole centre, a blue segment extends the actual pen axis to its
closest point to that centre, and the magenta segment shows the RCM miss distance. The upper-left overlay reports
current and maximum tip tracking error and RCM axis miss in millimetres; the maxima can occur at different times.
The hole rim itself is rendered gray, not red. Red markers and normal-direction lines appear only at detected
hole-plate contacts; the overlay names the contact
geometries and changes its heading to `COLLISION WARNING`. No red contact marker is shown when there is no contact.
Connector widths are in screen pixels so sub-millimetre RCM misses remain visible. These are visual diagnostics
only and do not affect the model or controller.
`--pause-at SECONDS` freezes physics-mode playback at the requested plan time while preserving the target pose,
so a measured peak-error frame can be inspected without manually timing the pause.
Contacts are recorded but do not stop the dynamics, so the run can finish and provide diagnostics. At completion the
terminal reports drawing speed, tracking error, RCM-axis error, minimum estimated plate clearance, torque use and
contact statistics, including the first requested joint-torque saturation and torque-rate limiting phases.
`physics_check.py` exits with an error if the trajectory contacts the plate or falls below the configured minimum
clearance; a completed trajectory is not necessarily a safe one. Free-space and RCM-only results do not validate
plate clearance.
Use `--free-space` to omit the board, table, and hole-plate visuals and collision geometry for controller-speed tests.
It follows a planar circle at fixed pen orientation and disables RCM feedback; no obstacle-clearance or collision
conclusion is made in this mode.
Use `--rcm-only` to test only the tilted RCM circle: it omits approach/insertion/travel as well as board and
hole-plate collision geometry. In viewer physics mode this uses the same direct `RcmCirclePlan` as
`physics_check.py --rcm-only`, so playback starts from the same initial pose and does not include approach or
withdrawal. This isolates constrained circle tracking from physical clearance/collision and disables adaptive
trajectory slowdown; position error, RCM error and torque use are reported, not used as speed acceptance
thresholds in this mode.
Use `physics_check.py --circle-only` to run the same direct RCM circle with the board and hole plate collision
geometry enabled. It stays 5 mm above the board, records contacts and estimated plate clearance, and disables
adaptive trajectory slowdown so it can be compared at the requested drawing speed.
The viewer's `--circle-only` mode uses the same direct RCM circle, keeps the board and hole plate visible and
collidable, shows live tip/RCM diagnostics, and also disables adaptive trajectory slowdown.
The physics follower smoothly slows plan-time advancement when tracking error, RCM error, or requested torque grows,
so the commanded path does not run far ahead of the simulated arm.
`physics_check.py --sweep` runs the full circle at several scales and reports the metrics for each;
`--no-torque-rate-limit` disables torque slew limiting for A/B comparisons. This is a comparison, not an automatic
safe-speed decision. Use `--contact` to include contact with the simulated board. This simulated controller is not
the FR3's libfranka controller and does not establish
real-robot safety or speed.

## Files

| File | What |
|---|---|
| `config.py` | Every number; tool and hole sizes are read from `rcmdraw/config/rcm_setup.yaml`. **MEASURE** = estimate |
| `sim_model.py` | `build_model(board, hole)` builds the MuJoCo model; `ik(...)` poses the arm (damped least squares) |
| `board.py` | Board frame from `calib/board.yaml` (base <-> board coordinates) |
| `hole.py` | Hole from `calib/hole.yaml`; `rcm_pose(...)`: tip pose with the pen axis through the hole centre (docs/PLAN.md) |
| `view.py` | Viewer with kinematic preview or torque-controlled MuJoCo physics playback |
| `physics.py` | Cartesian impedance control, torque-rate limiting, and saturation diagnostics |
| `physics_check.py` | Headless full maximum-circle dynamics check with collision/clearance report |
| `test_model.py` | Builds the model, checks tool length, reach through the hole (joint limits, clearance against the app's funnel formula, flange height), hole-edge contact and physics tracking |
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
| `pen_tip` | geom | contact sphere at the tip (r 4 mm, friction 0.3) |
| `tool_disc`, `tube`, `pen` | geom | tool collision shapes (disc and tube hidden, group 3). `tool_mesh` is the CAD tool (visual) |
| `board` | geom | board box, top face = drawing plane |
| `hole` | site | hole centre c (the RCM point); its z axis is the plate normal |
| `plate*`, `stand*` | geom | hole plate (convex wedges with the funnel profile) and lobes/legs (convex pieces of the CAD): they collide, hidden. `stand_mesh` (the CAD) and `rim` (red ring on the hole) are what you see |
| `tool`, `pen` | body | children of `fr3_link7`; `tool` is at the flange face |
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
- The physics mode uses a simple simulated Cartesian impedance controller, not the FR3's libfranka controller. It
  does not certify real-robot tracking or a safe maximum drawing speed.
- No ink on the board, no camera.
- The masses and the pen diameter are estimates (MEASURE in `config.py`).
- No insertion move: the viewer starts with the tube already through the hole (the pen and the Ø 19 tube do pass
  the Ø 21 hole from above, with 1 mm per side).

## Still to add (from the plan)

- A pylibfranka-like interface (as in the erasing assignment), so the app's code runs on the simulator and on the FR3.
- The camera on the flange.
