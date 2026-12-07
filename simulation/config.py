"""Every number of the TASK3 sim. Units: metres, seconds, newtons, radians.

Values marked MEASURE are estimates: check them on the real setup.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FR3_XML = HERE / "models" / "franka_fr3" / "fr3.xml"     # MuJoCo Menagerie FR3 (Apache-2.0)
PEN_STL = HERE / "assets" / "pen_with_attachment.stl"    # mm, from the TASK2 repo
BOARD_YAML = HERE / "calib" / "board.yaml"               # board frame in the robot base frame
HOLE_YAML = HERE / "calib" / "hole.yaml"                 # hole centre c (RCM point) in the robot base frame

# --- Simulation
DT = 0.001                                               # 1 kHz, same as the real FR3 (FCI)
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], float)  # Nm, FR3 joint torque limits

# --- Tool: rod on the flange, pen on the end of the rod (no Franka Hand)
FLANGE_FROM_LINK7 = 0.107        # flange face along link7 z (Franka's URDF)
ROD_LENGTH = 0.191               # flange -> pen tip is ~350 mm (rod + pen, measured roughly): 350 - 159
ROD_DIAMETER = 0.012             # MEASURE: it passes the hole, so it must stay well under 21 mm (see Hole.room)
ROD_MASS = 0.10                  # MEASURE (kg)
PEN_CAP_TOP_IN_STL = 0.052       # hexagonal cap face in the STL frame (z, m); it sits against the rod end
PEN_LENGTH = 0.159               # cap face -> tip
PEN_TIP_RADIUS = 0.004           # rounded tip; the sim's contact sphere
PEN_MASS = 0.02                  # MEASURE (kg)
# Pen collision shape, measured on the STL (from the cap face towards the tip): holder, shaft, tip taper
PEN_HOLDER = (0.000, 0.059, 0.028)      # (from, to, diameter)
PEN_SHAFT = (0.059, 0.139, 0.017)
TIP_FROM_FLANGE = ROD_LENGTH + PEN_LENGTH                # 0.350

# --- Board
ARUCO_SIZE = 0.050               # corner markers, DICT_4X4_50, id i at corner i
BOARD_MARGIN = 0.05              # board box = the 4 marker centres + this margin
BOARD_THICKNESS = 0.01
BOARD_TEX_PX_PER_MM = 2.0        # board texture resolution

# --- Hole plate (rcmdraw/config/rcm_setup.yaml): the pen axis must pass through the hole centre c
HOLE_DIAMETER = 0.021
HOLE_HEIGHT = 0.220              # hole centre (middle of the plate thickness) above the board
PLATE_THICKNESS = 0.005          # MEASURE
PLATE_RADIUS = 0.060             # MEASURE: round plate
PLATE_SEGMENTS = 48              # the plate is a ring of convex wedges, so the hole is a real hole for collisions
LEG_COUNT = 3                    # legs slanted outwards, from under the plate edge to the board
LEG_FOOT_RADIUS = 0.150          # MEASURE: feet on the board, from the point below the hole
LEG_DIAMETER = 0.010             # MEASURE
LEG_ANGLE0 = -90.0               # deg in the board frame, first leg (then every 360 / LEG_COUNT)
DRAW_CIRCLE_DEFAULT = 0.150      # drawing circle diameters on the board around the point below the hole
DRAW_CIRCLE_MAX = 0.200
LIFT = 0.010                     # pen retraction along its axis between strokes (JobSettings.lift_mm)

# FR3 joint angles q1..q7 with the tool above the board: the IK's starting guess (elbow up)
Q_ABOVE_BOARD = [-0.3963, 0.0976, -0.4581, -2.2466, 0.056, 2.337, -0.1046]
