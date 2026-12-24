"""MuJoCo model: FR3 (torque motors) + the CAD tool (flange disc, tube, pen) + whiteboard + the CAD hole plate.

Names to use from code:
  site "tcp"        pen tip (the controlled point); its z axis points along the pen, out of the tip
  geom "pen_tip"    contact sphere at the tip
  geom "board"      the board box (top face = drawing plane)
  geom "tool_disc", "tube", "pen"  tool collision shapes;  "tool_mesh" is the CAD tool (visual only)
  geom "plate*", "stand*"  hole plate (funnel wedges) and lobes/legs (convex pieces of the CAD): they collide;
                    hole_geoms(m) lists them. "stand_mesh" is the CAD stand (visual only)
  site "hole"       hole centre c (the RCM point), plate normal = its z axis
  camera "flange_cam"  D435 colour camera on the flange, looking along the pen (render it with mujoco.Renderer)
  site "camera_optical"  its optical frame (z viewing direction, x right, y down in the image), as the app's
                    T_flange_camera; camera_intrinsics(m) gives K
  qpos[:7], ctrl[:7]  arm joints / joint torques
"""
import struct

import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole, rot_min

_VISUAL = dict(contype=0, conaffinity=0, group=2)
# Pen tip on the board: a compliant felt tip (about 2.7 N at 2 mm pressed in), so the contact stays steady while the pen
# slides under stiff pose tracking; a hard contact chatters (on and off every few ms)
_CONTACT = dict(friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.0], solimp=[0.0, 0.7, 0.008, 0.5, 2], priority=1)
_CYL = mujoco.mjtGeom.mjGEOM_CYLINDER


def build_model(board: Board, hole: Hole | None = None, tip_from_flange=C.TIP_FROM_FLANGE) -> mujoco.MjModel:
    """hole=None: no plate. tip_from_flange: flange face -> pen tip (the pen sticks out of the tube)."""
    spec = mujoco.MjSpec.from_file(str(C.FR3_XML))
    spec.option.timestep = C.DT
    for act, tmax in zip(spec.actuators, C.TAU_MAX):      # Menagerie's position servos -> torque motors
        act.set_to_motor()
        act.ctrlrange = [-tmax, tmax]
        act.forcerange = [-tmax, tmax]

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.4, 2.0], dir=[0, 0, -1])
    world.add_light(pos=[1.5, 0.5, 1.0], dir=[-1, -0.3, -0.6], diffuse=[0.4] * 3)
    _add_board(spec, board, hole)
    if hole is not None:
        _add_hole_plate(spec, board, hole)

    # Tool along the flange z axis (body origin = flange face): CAD mesh to look at, simple shapes to collide
    tool = spec.body("fr3_link7").add_body(name="tool", pos=[0, 0, C.FLANGE_FROM_LINK7])
    spec.add_mesh(name="tool", file=str(C.TOOL_STL), scale=[0.001] * 3)
    tool.add_geom(name="tool_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tool",
                  pos=[-C.TOOL_STL_AXIS_XY[0], -C.TOOL_STL_AXIS_XY[1], -C.TOOL_STL_FLANGE_Z],
                  rgba=[0.75, 0.75, 0.78, 1], mass=C.TOOL_MASS, **_VISUAL)
    tool.add_geom(name="tool_disc", type=_CYL, fromto=[0, 0, 0, 0, 0, C.DISC_LENGTH],
                  size=[C.DISC_DIAMETER / 2, 0, 0], mass=0, density=0, group=3)
    tool.add_geom(name="tube", type=_CYL, fromto=[0, 0, C.DISC_LENGTH, 0, 0, C.TUBE_END],
                  size=[C.TUBE_DIAMETER / 2, 0, 0], mass=0, density=0, group=3)
    pen = tool.add_body(name="pen", pos=[0, 0, C.TUBE_END])
    out = tip_from_flange - C.TUBE_END                    # pen sticking out of the tube
    pen.add_geom(name="pen", type=_CYL, fromto=[0, 0, 0, 0, 0, out - 0.012],
                 size=[C.PEN_DIAMETER / 2, 0, 0], rgba=[0.1, 0.3, 0.9, 1], mass=C.PEN_MASS)
    pen.add_geom(name="pen_cone", type=_CYL, fromto=[0, 0, out - 0.012, 0, 0, out - C.PEN_TIP_RADIUS],
                 size=[0.0045, 0, 0], rgba=[0.1, 0.3, 0.9, 1], mass=0, density=0)
    pen.add_geom(name="pen_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, out - C.PEN_TIP_RADIUS],
                 size=[C.PEN_TIP_RADIUS, 0, 0], rgba=[0.05, 0.1, 0.4, 1], mass=0, **_CONTACT)
    pen.add_site(name="tcp", pos=[0, 0, out], size=[0.002, 0, 0])
    _add_camera(tool)
    m = spec.compile()
    w, h = C.CAMERA_RES                                   # offscreen buffer big enough for the camera image
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    return m


def _add_camera(tool):
    """D435 beside the flange disc, lens towards the board (visual only: it does not collide)."""
    x, y, z = C.CAMERA_POS
    dark = [0.15, 0.15, 0.17, 1]
    cam = tool.add_body(name="camera", pos=[x, y, z - 0.0125])          # body centre; the lens face is at z
    cam.add_geom(name="camera_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0125, 0.045, 0.0125],
                 rgba=dark, mass=C.CAMERA_MASS, **_VISUAL)
    cam.add_geom(name="camera_lens", type=_CYL, fromto=[0, 0, 0.0125, 0, 0, 0.0135], size=[0.006, 0, 0],
                 rgba=[0.05, 0.05, 0.08, 1], mass=0, density=0, **_VISUAL)
    tool.add_geom(name="camera_bracket", type=mujoco.mjtGeom.mjGEOM_BOX,                # flange disc -> camera
                  pos=[(C.DISC_DIAMETER / 2 + x - 0.0125) / 2, y, 0.002],
                  size=[(x - 0.0125 - C.DISC_DIAMETER / 2) / 2 + 0.002, 0.012, 0.002],
                  rgba=[0.55, 0.55, 0.58, 1], mass=0, density=0, **_VISUAL)
    # MuJoCo cameras look along their -z with y up: the optical frame turned 180 deg about x
    tool.add_camera(name="flange_cam", pos=[x, y, z], quat=[0, 1, 0, 0], fovy=C.CAMERA_FOVY)
    tool.add_site(name="camera_optical", pos=[x, y, z], size=[0.003, 0, 0], group=4)


def camera_intrinsics(m, cam="flange_cam"):
    """3x3 K of a MuJoCo camera at C.CAMERA_RES (pinhole, no distortion)."""
    w, h = C.CAMERA_RES
    f = (h / 2) / np.tan(np.radians(m.cam(cam).fovy[0]) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def _add_board(spec, board, hole=None):
    u0, u1, v0, v1 = board.extent(C.BOARD_MARGIN)
    th = C.BOARD_THICKNESS
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, board.R.flatten())
    world = spec.worldbody
    world.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, quat=quat,
                   pos=board.to_base((u0 + u1) / 2, (v0 + v1) / 2, -th / 2),
                   size=[(u1 - u0) / 2, (v1 - v0) / 2, th / 2],
                   rgba=[0.97, 0.97, 0.97, 1], friction=[0.3, 0.005, 0.0001])
    try:
        _add_board_texture(spec, board, quat, (u0, u1, v0, v1), hole)
    except ImportError:                                   # no OpenCV: plain black marker squares
        for i, p in enumerate(board.corners):
            world.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_BOX, quat=quat,
                           pos=board.to_base(*board.to_board(p)[:2], 0.0005),
                           size=[C.ARUCO_SIZE / 2, C.ARUCO_SIZE / 2, 0.0005], rgba=[0.1, 0.1, 0.1, 1],
                           contype=0, conaffinity=0)
    low = min(board.to_base(u, v, -th)[2] for u in (u0, u1) for v in (v0, v1))
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, low - 0.001],
                   size=[2, 2, 0.1], rgba=[0.6, 0.6, 0.62, 1])


def _add_board_texture(spec, board, quat, extent, hole=None):
    """White textured quad on the board's top face with the 4 real ArUco markers (visual only).
    With a hole: the default drawing circle and a cross at the point below the hole centre."""
    import cv2
    u0, u1, v0, v1 = extent
    ppm = C.BOARD_TEX_PX_PER_MM * 1000.0
    img = np.full((round((v1 - v0) * ppm), round((u1 - u0) * ppm), 3), 245, np.uint8)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = round(C.ARUCO_SIZE * ppm)
    for i, p in enumerate(board.corners):                 # texture row 0 = largest v, column 0 = smallest u
        u, v = board.to_board(p)[:2]
        col, row = round((u - u0) * ppm) - side // 2, round((v1 - v) * ppm) - side // 2
        img[row:row + side, col:col + side] = cv2.aruco.generateImageMarker(aruco, i, side)[:, :, None]
    if hole is not None:
        u, v = board.to_board(_below(board, hole))[:2]
        ctr = (round((u - u0) * ppm), round((v1 - v) * ppm))
        cv2.circle(img, ctr, round(C.DRAW_CIRCLE_DEFAULT / 2 * ppm), (150, 190, 230), 2, cv2.LINE_AA)
        cv2.drawMarker(img, ctr, (200, 60, 60), cv2.MARKER_CROSS, round(0.02 * ppm), 2)
    h, w = img.shape[:2]
    spec.add_texture(name="board_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=w, height=h, nchannel=3).data = img.tobytes()
    mat = spec.add_material(name="board_mat", specular=0.0, shininess=0.0, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "board_tex"
    z = 0.0003                                            # just above the top face
    mesh = spec.add_mesh(name="board_surface", uservert=[u0, v0, z, u1, v0, z, u1, v1, z, u0, v1, z],
                         userface=[0, 1, 2, 0, 2, 3], usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0])
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name="board_surface", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="board_surface",
                            material="board_mat", pos=board.origin, quat=quat, contype=0, conaffinity=0)


def _below(board, hole):
    """Point on the board straight below the hole centre (along the plate normal)."""
    return hole.centre - board.height(hole.centre) / (hole.normal @ board.normal) * hole.normal


def _plate_frame(board, hole):
    """Rotation of the plate frame (origin c, z = plate normal, x along the board's x)."""
    return rot_min(board.normal, hole.normal) @ board.R


def _stl_triangles(path):
    """Binary STL -> (n, 3, 3) float array, file units."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    return np.frombuffer(data[84:84 + 50 * n], dtype=rec)["v"].reshape(-1, 3, 3).astype(float)


def _stand_points(step=0.002):
    """Points on the CAD stand's surface, every ~step, in the plate frame (m)."""
    tri = _stl_triangles(C.STAND_STL) / 1000.0
    cx, cy, cz = C.STAND_STL_HOLE
    tri = np.stack([tri[..., 0] - cx, -(tri[..., 2] - cz), tri[..., 1] - cy], -1)   # STL y up -> plate z
    pts = [tri.reshape(-1, 3)]
    for t in tri:                                         # fill large triangles so thin slices are not empty
        k = int(max(np.linalg.norm(t[1] - t[0]), np.linalg.norm(t[2] - t[0])) / step)
        if k > 1:
            a, b = np.meshgrid(np.linspace(0, 1, k + 1), np.linspace(0, 1, k + 1))
            m = a + b <= 1
            pts.append(t[0] + a[m, None] * (t[1] - t[0]) + b[m, None] * (t[2] - t[0]))
    return np.vstack(pts)


def _add_hole_plate(spec, board, hole):
    """The CAD stand: mesh to look at. To collide: the plate around the hole as convex wedges with the funnel profile
    (exact hole), the lobes and legs as small convex pieces of the CAD surface. A red ring marks the hole."""
    world = spec.worldbody
    R = _plate_frame(board, hole)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    t, f, r0 = hole.thickness, hole.fillet, hole.diameter / 2
    grey = list(C.STAND_RGBA)                             # see-through, so the tool shows inside the hole

    # Visual: the CAD stand, placed so its hole centre is c
    Rs = R @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # STL axes (y up) -> base
    qs = np.zeros(4)
    mujoco.mju_mat2Quat(qs, Rs.flatten())
    spec.add_mesh(name="stand", file=str(C.STAND_STL), scale=[0.001] * 3)
    world.add_geom(name="stand_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="stand", quat=qs,
                   pos=hole.centre - Rs @ np.array(C.STAND_STL_HOLE), rgba=grey, contype=0, conaffinity=0)

    # Plate wedges: profile (r, z) of the plate's cross-section: bottom face, outer edge, top face, then the R5 arc
    # down to the narrowest section. It is convex, so each wedge is too.
    arc = [(r0 + f + f * np.cos(a), f * np.sin(a)) for a in np.linspace(np.pi / 2, np.pi, 17)]
    arc = [(r, min(z, t)) for r, z in arc] if f > 0 else [(r0, t), (r0, 0)]
    prof = [(r0, 0.0), (C.PLATE_CORE_RADIUS, 0.0), (C.PLATE_CORE_RADIUS, t)] + arc
    n = C.PLATE_SEGMENTS
    k = 1 / np.cos(np.pi / n)                             # wedge sides at apothem r: the hole is no smaller
    for i in range(n):
        a = 2 * np.pi * np.array([i - 0.5, i + 0.5]) / n
        vert = [(r * k * np.cos(b), r * k * np.sin(b), z) for r, z in prof for b in a]
        spec.add_mesh(name=f"plate{i}", uservert=np.ravel(vert).tolist())
        world.add_geom(name=f"plate{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"plate{i}", pos=hole.centre,
                       quat=quat, rgba=grey, group=3, friction=[0.3, 0.005, 0.0001])

    # Lobes and legs: CAD surface points outside the round plate, in pieces 8 mm high and 20 deg wide
    P = _stand_points()
    r, z = np.hypot(P[:, 0], P[:, 1]), P[:, 2]
    keep = (z < -1e-4) | (r > C.PLATE_CORE_RADIUS - 1e-4)
    P, z = P[keep], z[keep]
    zk = np.floor(z / 0.008).astype(int)
    ak = np.floor(np.degrees(np.arctan2(P[:, 1], P[:, 0])) / 20).astype(int)
    for j, key in enumerate(sorted(set(zip(zk, ak)))):
        Q = P[(zk == key[0]) & (ak == key[1])]
        if len(Q) < 4 or np.linalg.matrix_rank(Q - Q.mean(0), tol=1e-5) < 3:
            continue
        spec.add_mesh(name=f"stand{j}", uservert=Q.ravel().tolist())
        world.add_geom(name=f"stand{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"stand{j}", pos=hole.centre,
                       quat=quat, rgba=grey, group=3)

    _add_ring(spec, "rim", r0 + f, r0 + f + 0.002, t + 0.0003, hole.centre, quat, [0.85, 0.05, 0.05, 1])
    world.add_site(name="hole", pos=hole.centre, quat=quat, size=[0.002, 0, 0], rgba=[1, 0, 0, 1], group=4)


def _add_ring(spec, name, r0, r1, z, pos, quat, rgba, n=96):
    """Flat ring at height z of the plate frame (visual only)."""
    a = 2 * np.pi * np.arange(n) / n
    vert = [(r * np.cos(b), r * np.sin(b), z) for b in a for r in (r0, r1)]
    face = []
    for i in range(n):
        I, J = 2 * i, 2 * ((i + 1) % n)
        face += [(I, I + 1, J + 1), (I, J + 1, J)]
    mesh = spec.add_mesh(name=name, uservert=np.ravel(vert).tolist(), userface=np.ravel(face).tolist())
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=pos, quat=quat,
                            rgba=rgba, contype=0, conaffinity=0)


def hole_geoms(m):
    """Geom ids of the plate and its legs (the colliding ones, not the visual ring)."""
    return [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(("plate", "stand")) and m.geom_contype[i]]


def hole_contacts(m, d):
    """(geom, geom) names of the contacts with the plate or its legs (after mj_forward / mj_step)."""
    hg = set(hole_geoms(m))
    return [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon] if {c.geom1, c.geom2} & hg]


def hole_clearance(m, d, distmax=0.05):
    """(metres, geom name): the robot or tool geom closest to the plate or legs, searched up to distmax.
    distmax stays small: for far-apart mesh pairs mj_geomDistance can wrongly return 0."""
    hg = hole_geoms(m)
    robot = [i for i in range(m.ngeom) if m.geom_bodyid[i] != 0 and m.geom_contype[i]]
    ft, best = np.zeros(6), (distmax, "")
    for g in robot:
        for p in hg:
            best = min(best, (mujoco.mj_geomDistance(m, d, g, p, distmax, ft), m.geom(g).name))
    return best


def ik(m, d, p_des, R_des, site="tcp", iters=300):
    """Damped least squares on the arm joints (poses the model; not a controller)."""
    sid = m.site(site).id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    q, er = np.zeros(4), np.zeros(3)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        mujoco.mju_mat2Quat(q, (R_des @ d.site_xmat[sid].reshape(3, 3).T).ravel())
        mujoco.mju_quat2Vel(er, q, 1.0)
        e = np.r_[p_des - d.site_xpos[sid], er]
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        d.qpos[:7] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    mujoco.mj_forward(m, d)
