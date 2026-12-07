# TASK3 sim: FR3 with a rod and pen, drawing on a whiteboard through a hole (MuJoCo)

Franka FR3 **without the Franka Hand**. A rod is mounted on the flange and the pen is
on the end of the rod, pointing straight along it. The pen passes through the 21 mm hole of a
plate on three legs, 220 mm above the board. The whiteboard is the same as in the
TASK2 sim. Everything needed is in this folder: the FR3 model, the pen mesh, the board
and hole calibrations. Nothing is downloaded at run time.

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python test_model.py        # headless check -> ALL PASSED
python view.py              # viewer, pen through the hole (keys below)
python view.py --rod-length 0.20 --rod-diameter 0.010   # other rod sizes (m)
python view.py --no-hole    # without the plate: ENTER puts the pen tip on the board <-> 6 cm above it
```

Viewer keys: **ENTER** pen on the board <-> lifted 10 mm along its axis; **SPACE** next tip point:
below the hole, then 8 points on the edge of the 200 mm max drawing circle (tilt 24°). Every pose keeps
the pen axis through the hole centre; the terminal prints the tilt, the axis distance from the centre and
the clearance to the plate (and any contact with it).

```
```

## Files

| File | What |
|---|---|
| `config.py` | Every number (rod, pen, board, timestep, torque limits). **MEASURE** = estimate, check on the real setup |
| `sim_model.py` | `build_model(board)` builds the MuJoCo model; `ik(...)` poses the arm (damped least squares) |
| `board.py` | Board frame from `calib/board.yaml` (base <-> board coordinates) |
| `hole.py` | Hole from `calib/hole.yaml`; `rcm_pose(...)`: tip pose with the pen axis through the hole centre (docs/PLAN.md) |
| `view.py` | Viewer (kinematic: the arm is posed by IK, no physics) |
| `test_model.py` | Builds the model, checks tip distance, reach through the hole (joint limits, clearance), hole contacts and that physics steps |
| `calib/board.yaml` | Board pose in the robot base frame |
| `calib/hole.yaml` | Hole centre c and plate normal in the robot base frame (format of `hole_calibration/README.md`) |
| `assets/pen_with_attachment.stl` | Pen mesh in mm (from the TASK2 repo, `impedance_sim/assets/`) |
| `models/franka_fr3/` | FR3 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_fr3` (commit 370c439, Apache-2.0, see its LICENSE). Only `fr3.xml` and the meshes it uses |

## Environment

**Robot.** FR3, 7 joints. The base is at the world origin, z points up. Menagerie's position
actuators are turned into **torque motors** with ctrl range ±(87, 87, 87, 87, 12, 12, 12) Nm,
so `data.ctrl[:7]` is the joint torque. Gravity is **not** compensated by the model: add
`data.qfrc_bias[:7]` yourself, as the real FCI does. Timestep 1 ms (1 kHz, like the FCI).

**Tool chain** (all along the flange z axis):

| From | To | Distance |
|---|---|---|
| link7 origin | flange face (start of the rod) | 107 mm |
| flange face | rod end = pen cap face | 191 mm (rod Ø 12 mm, 100 g) |
| pen cap face | pen tip | 159 mm (pen 20 g; holder Ø 28 mm for 59 mm, then shaft Ø 17 mm) |
| **flange face** | **pen tip** | **350 mm** (measured roughly) |

In every pose the **rod** is in the hole (210 to 241 mm from the tip), so the rod diameter sets the room
in the hole: 21 · cos(tilt) − plate thickness · sin(tilt) − rod Ø = 5.0 mm at the max tilt with the Ø 12 mm rod.

**Names in the model:**

| Name | Kind | What |
|---|---|---|
| `tcp` | site | pen tip, the point to control. Its z axis points out of the tip |
| `pen_tip` | geom | contact sphere at the tip (r 4 mm, friction 0.3) |
| `rod`, `pen_mesh` | geom | rod (collides) and pen mesh (visual only) |
| `pen_holder`, `pen_shaft` | geom | pen collision cylinders (hidden, group 3) |
| `hole` | site | hole centre c (the RCM point); its z axis is the plate normal |
| `plate0`..`plate47`, `leg0`..`leg2` | geom | plate (a ring of convex wedges, hidden) and legs: they collide. `plate_visual` and `rim*` are what you see |
| `board` | geom | board box, top face = drawing plane |
| `rod`, `pen` | body | children of `fr3_link7` |
| `qpos[:7]`, `qvel[:7]`, `ctrl[:7]` | | arm joints, joint velocities, joint torques |

**Board** (`calib/board.yaml`, robot base frame, m). It is flat with its top face 1 cm below the robot base,
on the robot's right (−y). The ArUco markers (DICT_4X4_50, 50 mm, id i at corner i) are 450 × 300 mm apart
centre to centre: 0 (0.15, −0.55), 1 (0.60, −0.55), 2 (0.60, −0.25), 3 (0.15, −0.25).
The board frame has its origin at marker 0, x towards marker 1 and z up out of the board.
The board box covers the markers plus a 5 cm margin. A table plane sits just under it.
To use a real calibration, replace the file: only `T_base_drawing` and `marker_centres_base` are read.
The board texture shows the 150 mm (blue) and 200 mm (red) drawing circles around the point below the hole.

**Hole plate** (`calib/hole.yaml`, `config.py`). Hole Ø 21 mm, centre (middle of the plate) 220 mm above the
board centre, at (0.375, −0.40, 0.21). Round plate Ø 120 mm, 5 mm thick, on 3 legs Ø 10 mm slanted outwards to feet
150 mm from the point below the hole (plate size, thickness and legs are MEASURE). MuJoCo collides with convex
shapes only, so the plate is 48 convex wedges around the hole: the pen collides with the hole edge.
`hole_contacts(m, d)` lists the contacts with the plate, `hole_clearance(m, d)` the closest robot or tool part.
A real `hole_calibration.yaml` in the same format can replace the file.

**Reach.** With the pen axis through the hole centre, the IK reaches the point below the hole and 8 points on the edge
of the 200 mm circle, on the board and lifted 10 mm, with all joints inside their limits, no contact with the plate
and at least 2.5 mm clearance (the rod in the hole; the arm stays > 50 mm from the plate) (`test_model.py`).

## What is not in it (yet)
- No controller: the viewer poses the arm with IK. For physics, step `mujoco.mj_step` with torques in `data.ctrl[:7]`.
- No ink on the board, no camera.
- The rod size and the masses are estimates (MEASURE in `config.py`). The pen mesh still includes
  its printed holder part from TASK2.
- The pen holder (Ø 28 mm) and shaft (Ø 17 mm) do not pass the 21 mm hole: inserting the tool from above
  through a fixed plate is not possible with this pen, so the sim starts with the pen already through the hole.

## Still to add (from the plan)

- A pylibfranka-like interface (as in the erasing assignment), so the app's code runs on the simulator and on the FR3.
- The camera on the flange.
