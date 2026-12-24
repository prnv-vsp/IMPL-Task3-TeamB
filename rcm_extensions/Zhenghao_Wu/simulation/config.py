"""Every number of the TASK3 sim. Units: metres, seconds, newtons, radians.

The tool and hole sizes come from the team's setup, rcmdraw/config/rcm_setup.yaml (CAD dimensions), and the
meshes from cad/. Values marked MEASURE are estimates: check them on the real setup.
"""
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FR3_XML = HERE.parents[2] / "simulation" / "models" / "franka_fr3" / "fr3.xml"     # shared with ../../../simulation; MuJoCo Menagerie FR3 (Apache-2.0)
TOOL_STL = REPO / "cad" / "RCM_tool.STL"                 # pen extension, mm (CAD)
STAND_STL = REPO / "cad" / "RCM_assembly.STL"            # hole plate on its 3 legs, mm (CAD)
SETUP_YAML = REPO / "rcmdraw" / "config" / "rcm_setup.yaml"
BOARD_YAML = HERE / "calib" / "board.yaml"               # board frame in the robot base frame
HOLE_YAML = HERE / "calib" / "hole.yaml"                 # hole centre c (RCM point) in the robot base frame

_setup = yaml.safe_load(SETUP_YAML.read_text())
_mm = lambda v: float(v) / 1000.0

# --- Simulation
DT = 0.001                                               # 1 kHz, same as the real FR3 (FCI)
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], float)  # Nm, FR3 joint torque limits

# --- Tool (CAD): flange disc, tube to 257.5 mm, the pen sticks out of the tube (no Franka Hand)
FLANGE_FROM_LINK7 = 0.107        # flange face along link7 z (Franka's URDF)
TOOL_STL_FLANGE_Z = 0.0025       # flange face in the tool STL (its first 2.5 mm is a spigot inside the flange)
TOOL_STL_AXIS_XY = (0.0315, 0.0315)                      # tool axis in the STL
DISC_DIAMETER, DISC_LENGTH = 0.063, 0.0075               # flange disc, from the flange face
TUBE_DIAMETER = _mm(_setup["pen"]["shaft_diameter_mm"])  # 19 mm where it passes the hole
TUBE_END = 0.2575                                        # flange face -> tube end
TIP_FROM_FLANGE = 0.350                                  # flange face -> pen tip (measured: ~35 cm)
PEN_DIAMETER = 0.015                                     # MEASURE: fits the tube's 15.1 mm bore
PEN_TIP_RADIUS = 0.004                                   # rounded tip; the sim's contact sphere
TOOL_MASS = 0.10                                         # MEASURE (kg)
PEN_MASS = 0.02                                          # MEASURE (kg)

# --- Camera on the flange: Intel RealSense D435 colour camera, looking along the pen (tool z).
#     MEASURE: the mount is not calibrated yet (rcm_setup.yaml camera.T_flange_camera: null); this is a plausible
#     mount beside the flange disc. Optical frame = tool frame axes (z viewing direction, x right, y down).
CAMERA_POS = (0.065, 0.0, 0.027)                         # optical centre in the tool frame (origin = flange face);
                                                         # the 25 mm deep body sits just below the flange face
CAMERA_FOVY = 42.5                                       # deg, D435 colour: 69.4 x 42.5 deg at 16:9
CAMERA_RES = (1280, 720)                                 # width, height (px)
CAMERA_MASS = 0.072                                      # D435 (kg)

# --- Board
ARUCO_SIZE = 0.050               # corner markers, DICT_4X4_50, id i at corner i
BOARD_MARGIN = 0.05              # board box = the 4 marker centres + this margin
BOARD_THICKNESS = 0.01
BOARD_TEX_PX_PER_MM = 2.0        # board texture resolution

# --- Hole plate (CAD): a funnel, 21 mm at the bottom face, top edge rounded R5 up to the 5 mm top face;
#     the hole centre c is the centre of the narrowest section (the bottom face)
HOLE_DIAMETER = _mm(_setup["hole"]["diameter_mm"])
HOLE_HEIGHT = _mm(_setup["hole"]["height_above_board_mm"])        # c above the board
PLATE_THICKNESS = _mm(_setup["hole"]["plate_thickness_mm"])
HOLE_FILLET = _mm(_setup["hole"]["fillet_mm"])
MIN_CLEARANCE = _mm(_setup["hole"]["min_clearance_mm"])           # room to keep between tube and hole edge
FLANGE_ABOVE_PLATE = _mm(_setup["pen"]["flange_above_plate_mm"])
STAND_STL_HOLE = (0.194459, 0.220, 0.205869)             # c in the stand STL (x, y, z; y is up), fitted to the hole
PLATE_CORE_RADIUS = 0.035                                # round part of the plate (the 3 lobes reach 49 mm)
PLATE_SEGMENTS = 96                                      # the plate is a ring of convex wedges: a real hole
STAND_RGBA = (0.80, 0.81, 0.83, 0.6)                     # light grey, see-through so the tube shows in the hole
DRAW_CIRCLE_DEFAULT = _mm(_setup["draw_circle"]["default_mm"])    # drawing circle around the point below c
DRAW_CIRCLE_MAX = _mm(_setup["draw_circle"]["max_mm"])
LIFT = 0.010                     # pen retraction along its axis between strokes (JobSettings.lift_mm)

# FR3 joint angles q1..q7 with the tool above the board: the IK's starting guess (elbow up)
Q_ABOVE_BOARD = [-0.3963, 0.0976, -0.4581, -2.2466, 0.056, 2.337, -0.1046]
