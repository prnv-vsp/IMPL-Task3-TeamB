# Plan: motion planning through the hole (RCM)

Status: draft (Timo), before reading the RCM paper. Steps 1-4 (planning side) done, see below.

## Documents

- `assignment.pdf`: the GitLab README of the course repo. Its text still describes a helix in free space and has
  parts copied from older assignments; our task is drawing through the hole, as described here.
- `reference/Sadeghian2018_RCM_reference_paper.pdf`: RCM reference paper (RCM-constrained Jacobian), with
  `reference/RCM_context.png` and `reference/RCM_graphs.png`.
- `../cad/`: RCM tool (pen extension) and assembly with the hole plate (STEP, STL).

## Setup

- FR3 with a long extension; the pen is rigid in it. The camera is on the flange.
- Plate with a 21 mm hole, 220 mm above the board, on three legs slanted outwards (3D printed, not transparent).
  The ArUco markers are beside it and seen from above.
- Drawing area: a circle on the board around the point below the hole; drawings are scaled to 150 mm by default,
  200 mm at most (tilt at the edge: ~19° / ~24°).

## Core idea

The pen axis must pass through the hole centre c, so a tip position q on the board fixes the pen direction; only
the roll about the axis is free. Paths are planned in board coordinates (x, y) plus a retraction `lift` along the
pen axis, and turned into poses at the end:

```
u = (q - c) / |q - c|            pen direction
p = q - lift * u                 tip (lift > 0: pulled back through the hole, lift * cos(tilt) above the board)
R = Rot_min(z_ref -> u) @ R_ref  smallest rotation from the vertical reference (continuous roll)
O_T_EE = [R | p]                 EE = pen tip
```

So every pose passes through c, and SmoothPath / minimum jerk / rounded corners from EraseBot stay as they are.

## Compared with the paper (Sadeghian et al. 2018)

The paper works at velocity level: the insertion depth is a virtual prismatic joint, the constraint v_RCM = 0
eliminates 3 joint velocities, and the remaining ones follow the RCM-constrained Jacobian Jc with closed-loop
inverse kinematics (q_dot = Jc^+ (x_dot_des + Kp (x_des - x))). It targets surgical tools with an extra wrist and a
possibly moving trocar.

We work at position level: our pen has no wrist and the hole is fixed, so a tip point fixes the whole pose up to
the roll, and the RCM holds exactly in every planned pose. The robot's own controller tracks that pose. Both give the
same motion for a rigid tool; the paper's form becomes Plan B (step 5) if the tracked axis drifts too far from c,
e.g. joint velocity control with Jc and the Jacobian from libfranka, with feedback on the RCM error.

## Steps

1. Repository structure, modules from EraseBot (done).
2. (done) `rcm.py` with unit tests (axis through c, lift = 0 on the board, continuous orientation).
3. (done, except IK) Workspace check: drawing circle, tilt, flange/camera above the plate, room in the hole
   (~ 21 mm · cos θ − plate thickness · sin θ − shaft diameter), IK against joint limits (FR3 URDF).
4. (done) RCM motion plan (`rcm_plans.py`): insert (vertical above c, straight down), travel retracted, lower, stroke, lift, ..., pull out.
5. Control: force control along the pen axis (rigid pen: low force, ~2-5 N, low force stop); every tick the
   distance of the actual axis from c and the lateral force are checked, soft stop above the tolerance.
   Plan A: robot's Cartesian pose controller (as in EraseBot). Plan B: own IK with null space + joint control.
6. Pen length: done as Yash's pivot TCP calibration (Calibration → TCP: tip on a fixed point, tilted poses, least
   squares; set_EE is computed from the flange, so the end effector set in Desk does not matter). Alternative, not built:
   touch calibration through the hole: first straight down below c (gives the pen length), then 3-5 tilted
   touches (board plane as the pen meets it, refined length).
7. Lean UI: Setup / Drawing / Run.
8. Sim with the simulation team, then robot: insert/pull out without contact, a line, a circle, a drawing.

## Interfaces

- Hole calibration -> `rcmdraw/config/hole_calibration.local.yaml` (see `hole_calibration/README.md`).
- Simulation -> pylibfranka-like interface, with the hole plate as a collision object.
- Camera moved to the flange: the flange-camera transform must be calibrated again.

## Open

- Who calibrates the flange-camera transform.
- How far the pen sticks out of the tube (gives the pen length; CAD: flange face -> tube end 257.5 mm).
- The tube (Ø19) in the hole (Ø21) leaves 1 mm per side upright, ~0.2 mm at the edge of a 150 mm circle;
  about 157 mm is the largest circle with 0.1 mm left. The hole calibration uncertainty adds to the clearance.
