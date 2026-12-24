# Simulation studies

Two studies in the MuJoCo simulation that go beyond the drawing app: how fast the largest possible circle can be drawn
through the hole, and how the robot can find the hole with its own camera.

| Study | By | Start here |
|---|---|---|
| [Largest circle through the hole, and its speed](Kai/) | Kai | [`Kai/simulation/README.md`](Kai/simulation/README.md) |
| [Finding the hole with the flange camera](Zhenghao_Wu/) | Zhenghao Wu | [`Zhenghao_Wu/simulation/README.md`](Zhenghao_Wu/simulation/README.md) |

## Kai: largest circle through the hole, and its speed

Computes the largest circle that keeps the tube clear of the hole edge, and draws it in a physics simulation with a
torque controller that holds the RCM. The speed can be raised separately for the hole passage, the moves and the circle.
Each run reports tip tracking error, RCM error, plate clearance, collisions and torque use, with live markers in the
viewer.

Main files: `simulation/physics.py`, `physics_check.py`, `free_space.py`, `view.py`, and `maximum_safe_circle_stroke` in
`rcmdraw/rcmdraw/layout.py`.

```bash
cd Kai/simulation
pip install -r requirements.txt
python view.py --max-circle --physics      # viewer; SPACE starts the run
python physics_check.py                    # no window: one full circle, with a report
```

## Zhenghao Wu: finding the hole with the flange camera

Adds a camera on the flange to the simulation. The robot starts 20 cm off the hole with a wrong hole calibration, takes
photos, finds the rim of the hole in them, corrects the hole centre, then inserts the pen and draws a circle. Reported
result in simulation: 0.008 mm axis error before insertion and no contact with the stand. Without the camera correction
the error was 1.8 mm and the tube hit the plate.

Main files: `simulation/vision.py`, `vision_circle.py`, `photo_circle.py`.

```bash
cd Zhenghao_Wu/simulation
pip install -r requirements.txt -r ../rcmdraw/requirements.txt
python vision_circle.py                    # viewer
python vision_circle.py --headless         # no window: photos, video and accuracy report in out/
python photo_circle.py                     # photo from above the hole, then a circle
```

Each folder holds the versions of `simulation/`, `rcmdraw/` and `cad/` that the study was built on. The FR3 model is
shared with [`../simulation/models/`](../simulation/models/), so keep the folder structure as it is.
