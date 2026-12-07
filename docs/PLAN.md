# Plan: motion planning through the hole (RCM)

Status: draft (Timo), before reading the RCM paper. Steps 1-4 (planning side) done, see below.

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

## Steps

1. Repository structure, modules from EraseBot (done).
2. (done) `rcm.py` with unit tests (axis through c, lift = 0 on the board, continuous orientation).
3. (done, except IK) Workspace check: drawing circle, tilt, flange/camera above the plate, room in the hole
   (~ 21 mm · cos θ − plate thickness · sin θ − shaft diameter), IK against joint limits (FR3 URDF).
4. (done) RCM motion plan (`rcm_plans.py`): insert (vertical above c, straight down), travel retracted, lower, stroke, lift, ..., pull out.
5. Control: force control along the pen axis (rigid pen: low force, ~2-5 N, low force stop); every tick the
   distance of the actual axis from c and the lateral force are checked, soft stop above the tolerance.
   Plan A: robot's Cartesian pose controller (as in EraseBot). Plan B: own IK with null space + joint control.
6. Pen touch calibration through the hole: first straight down below c (gives the pen length), then 3-5 tilted
   touches (board plane as the pen meets it, refined length).
7. Lean UI: Setup / Drawing / Run.
8. Sim with the simulation team, then robot: insert/pull out without contact, a line, a circle, a drawing.

## Interfaces

- Hole calibration -> `rcmdraw/config/hole_calibration.yaml` (see `hole_calibration/README.md`).
- Simulation -> pylibfranka-like interface, with the hole plate as a collision object.
- Camera moved to the flange: the flange-camera transform must be calibrated again.

## Open

- Plate thickness, shaft diameter of the extension at the hole.
- Who calibrates the flange-camera transform.
- RCM paper: does it change the pose formula or the control (Plan A / B)?
