# RCM-Draw: drawing through a fixed hole with the Franka FR3 (Team A)

The FR3 draws an SVG on a whiteboard with a pen fixed in a long extension. The pen passes through a 21 mm hole in a
plate 220 mm above the board, and the plate does not move. So the pen axis must always pass through the hole centre:
the remote centre of motion (RCM).

**Trajectory:** we show the RCM constraint with a circle and SVG drawings on the board, drawn through a real hole. A
helix in free space, as in the assignment text, is not part of this submission.

## Team

| Member | Part |
|---|---|
| Timo | Repository and the rcmdraw app (UI, plan preview, hand-eye and touch calibration), RCM motion planning, reliable drawing on the robot (position and force control, 1 kHz loop, rate limiter), README and videos |
| Yash | Calibration of the board plane and the pen's TCP: 3-point method and force-based touch method |
| Pranav | Simulation setup and RCM testing, RCM drawing with position control and calibration on the robot, 3-point method together with Yash |
| Wu | Camera-based hole localisation: finds the hole with the flange camera and corrects its position before the pen goes in ([`rcm_extensions/Zhenghao_Wu/`](rcm_extensions/Zhenghao_Wu/)) |
| Kai | Largest safe circle through the hole and its drawing speed, RCM torque controller, collision and clearance detection ([`rcm_extensions/Kai/`](rcm_extensions/Kai/)) |

## How to start the program

On Ubuntu, from this folder:

```bash
cd rcmdraw
./setup_pc.sh            # once: installs what is missing, creates .venv, makes the launcher RCMDraw.desktop
./start_rcmdraw.sh       # opens the UI at http://localhost:8501
./stop_rcmdraw.sh        # stops it
```

**Without the robot (simulation):** Drawing page → pick an SVG → **Simulate**. The same drawing job runs on the MuJoCo
FR3.

**On the robot:**

1. Once per session on the robot PC: `sudo ./tune_realtime.sh` (real-time tuning of the PC).
2. **Robot** page: connect, go to the home pose.
3. **Calibration** page: hand-eye and pen length (once), then board and hole.
4. **Drawing** page: pick or upload an SVG, set its size, check it against the limits, simulate, then **Draw on the robot**.

If a run stops with the pen in the hole: Robot page → *Pull out of the hole*, then *Go to home*. All settings and
troubleshooting: [`rcmdraw/README.md`](rcmdraw/README.md).

## Strategy

```
SVG -> strokes on the board -> path in (u, v, lift) -> poses with the axis through the hole -> 1 kHz control
                                      ^
             board calibration (ArUco markers, touch), hole centre, pen length
```

**RCM by construction.** The hole centre `c` is fixed and the pen is rigid, so a point `b` on the board fixes the pen
direction; only the roll about the axis is free:

```
a = (b - c) / |b - c|        pen direction
p = b - lift * a             pen tip (lift > 0: pulled back along the pen)
```

Every planned pose has its axis through `c`, whatever the drawing. This is a position-level form of the constraint. The
[reference paper](docs/reference/Sadeghian2018_RCM_reference_paper.pdf) works at velocity level with an RCM-constrained
Jacobian.

## Implementation

1. **Calibration.** Hand-eye with a ChArUco board, pen length by pivoting the tip about a fixed point, the board from 4
   ArUco markers (its plane can be corrected by touching it with the pen), the hole centre from points touched on its edge
   or from a file.
2. **Drawing to strokes.** The SVG is scaled into a circle around the point below the hole (150 mm by default).
3. **Motion plan.** Insert upright through the hole, travel with the pen retracted, lower, draw, lift, pull out.
   Minimum-jerk moves and rounded corners keep the motion smooth.
4. **Control (1 kHz, pylibfranka).** Cartesian poses go through a rate limiter to the robot. Default: position control.
   Optional: force control along the pen while drawing (admittance), or impedance with force control.
5. **Safety.** A smooth stop when the measured pen axis is more than 2 mm from the hole centre, or when the force along
   the pen or sideways is too high.

| Part | File |
|---|---|
| RCM geometry, hole clearance, workspace check | `rcmdraw/rcmdraw/robot/rcm.py` |
| Motion plan through the hole | `rcmdraw/rcmdraw/robot/rcm_plans.py` |
| 1 kHz loop, force control, safety stops | `rcmdraw/rcmdraw/robot/rcm_runner.py` |
| Rate limiter | `rcmdraw/rcmdraw/robot/rate_limit.py` |
| 3D plot of a saved run | `rcmdraw/config/plot_run_3d.py` |

## RCM extensions

Two parts that extend the RCM task ([details and how to run](rcm_extensions/README.md)):

- **Zhenghao Wu, camera-based hole localisation:** the robot finds the hole with its flange camera and corrects a wrong
  hole calibration before inserting the pen.
- **Kai, largest circle and drawing speed:** computes the largest circle the tube can draw without touching the hole edge,
  and tracks it at increasing speed with an RCM torque controller and collision detection.

## Videos

Real robot, lab runs on 14 Dec 2026, without sound. Click a picture to open the video.

| Circle | Bat logo | Robot face |
|---|---|---|
| [![Circle through the hole](media/2026-12-14_1708_circle.jpg)](media/2026-12-14_1708_circle.mp4) | [![Bat logo through the hole](media/2026-12-14_1710_bat.jpg)](media/2026-12-14_1710_bat.mp4) | [![Robot face through the hole](media/2026-12-14_1712_robot-face.jpg)](media/2026-12-14_1712_robot-face.mp4) |
| **Robot face, smaller** | **Robot arm (uploaded SVG)** | **Bat logo, second run** |
| [![Smaller robot face through the hole](media/2026-12-14_1719_robot-face-small.jpg)](media/2026-12-14_1719_robot-face-small.mp4) | [![Robot arm through the hole](media/2026-12-14_1735_robot-arm.jpg)](media/2026-12-14_1735_robot-arm.mp4) | [![Bat logo, second run](media/2026-12-14_1737_bat.jpg)](media/2026-12-14_1737_bat.mp4) |

Before the runs through the hole: the bat logo without the hole plate
([video](media/2026-12-14_1633_bat-without-plate.mp4)).

## Plots: planned and measured trajectory

These plots are from a run in the **MuJoCo simulation** (14 Dec 2026), not from the real robot: a circle of 53 mm radius
at 30 mm/s with position + force control. Full derivation and all figures:
[`position_force_control_report.pdf`](plots/position_force_control_report.pdf).

| Quantity (simulation) | Mean | Max |
|---|---|---|
| Tracking error, measured − commanded tip | 0.12 mm | 0.46 mm |
| RCM error, pen axis to hole centre | 0.07 mm | 0.34 mm |
| Circle radius error of the drawn line | −0.001 mm | 0.104 mm |

**Whole run in 3D: planned, commanded and measured tip.** The grey lines are the pen axis, all through the hole centre.

![3D plot of the planned, commanded and measured tip](plots/fig1-3d-planned-vs-measured.png)

**The circle in 3D, and its radius error**

![Circle in 3D and radius error](plots/fig2-3d-circle-and-radius-error.png)

**Tracking error and RCM error over time**

![Tracking error and RCM error over time](plots/fig6-tracking-and-rcm-error.png)

More: [force](plots/fig3-force.png), [velocity](plots/fig5-velocity.png),
[plan of a 10 mm circle](plots/plan-circle-10mm.png).

**An early run on the real robot (7 Dec 2026)**, stopped by a robot reflex at 19.8 s because of a velocity / acceleration
discontinuity in the commands; the largest tracking error was 3.9 mm, at the stop. The rate limiter and the reworked 1 kHz
loop came from runs like this one; the videos above are from after that.

![3D plot of an early run on the real robot, stopped by a reflex](plots/runlog-reflex-2026-12-07.png)

## The UI (Drawing page)

| | |
|---|---|
| ![Robot face, 150 mm](media/ui/ui-drawing-robot-face.png) | ![Bat logo, 150 mm](media/ui/ui-drawing-bat.png) |
| ![IMPL heart with the motion settings](media/ui/ui-drawing-impl-heart-motion.png) | ![Uploaded SVG (robot arm), 125 mm](media/ui/ui-drawing-robot-arm.png) |
