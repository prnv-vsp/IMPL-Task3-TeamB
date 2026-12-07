"""MuJoCo model: FR3 (torque motors) + rod on the flange + pen on the rod + whiteboard + hole plate.

Names to use from code:
  site "tcp"        pen tip (the controlled point); its z axis points along the pen, out of the tip
  geom "pen_tip"    contact sphere at the tip
  geom "board"      the board box (top face = drawing plane);  geom "rod", "pen_mesh"
  geom "pen_holder", "pen_shaft"  pen collision cylinders (the mesh is visual only)
  geom "plate0".."plate47", "leg0".."leg2"  hole plate and its legs (collide); hole_geoms(m) lists them
  site "hole"       hole centre c (the RCM point), plate normal = its z axis
  qpos[:7], ctrl[:7]  arm joints / joint torques
"""
import mujoco
import numpy as np

import config as C
from board import Board
from hole import Hole, rot_min

_VISUAL = dict(contype=0, conaffinity=0, group=2)
_CONTACT = dict(friction=[0.3, 0.005, 0.0001], solref=[0.02, 1.5], priority=1)


def build_model(board: Board, hole: Hole | None = None, rod_length=C.ROD_LENGTH,
                rod_diameter=C.ROD_DIAMETER) -> mujoco.MjModel:
    """hole=None: no plate (the TASK3 setup without the hole)."""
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

    # Rod along the flange z axis, then the pen: cap face against the rod's end, tip away from it
    rod = spec.body("fr3_link7").add_body(name="rod", pos=[0, 0, C.FLANGE_FROM_LINK7])
    rod.add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, 0, 0, 0, 0, rod_length],
                 size=[rod_diameter / 2, 0, 0], rgba=[0.75, 0.75, 0.78, 1], mass=C.ROD_MASS)
    pen = rod.add_body(name="pen", pos=[0, 0, rod_length])
    spec.add_mesh(name="pen", file=str(C.PEN_STL), scale=[0.001] * 3)
    pen.add_geom(name="pen_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pen",
                 pos=[0, 0, C.PEN_CAP_TOP_IN_STL], quat=[0, 1, 0, 0],   # STL flipped: tip along +z
                 rgba=[0.1, 0.3, 0.9, 1], mass=C.PEN_MASS, **_VISUAL)
    for name, (z0, z1, dia) in (("pen_holder", C.PEN_HOLDER), ("pen_shaft", C.PEN_SHAFT)):
        pen.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, 0, z0, 0, 0, z1],
                     size=[dia / 2, 0, 0], rgba=[0.1, 0.3, 0.9, 0.3], mass=0, density=0, group=3)
    pen.add_geom(name="pen_tip", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, C.PEN_LENGTH - C.PEN_TIP_RADIUS],
                 size=[C.PEN_TIP_RADIUS, 0, 0], rgba=[0.1, 0.4, 0.9, 0.6], mass=0, group=3, **_CONTACT)
    pen.add_site(name="tcp", pos=[0, 0, C.PEN_LENGTH], size=[0.004, 0, 0])
    return spec.compile()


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
    With a hole: the drawing circles (default, max) and a cross at the point below the hole centre."""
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
        for dia, colour in ((C.DRAW_CIRCLE_DEFAULT, (150, 190, 230)), (C.DRAW_CIRCLE_MAX, (230, 160, 150))):
            cv2.circle(img, ctr, round(dia / 2 * ppm), colour, 2, cv2.LINE_AA)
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


def _add_hole_plate(spec, board, hole):
    """Round plate with the hole, as convex wedges around c, a red rim on the hole, 3 slanted legs."""
    world = spec.worldbody
    R = rot_min(board.normal, hole.normal) @ board.R        # plate frame: origin c, z = plate normal
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    n, t = C.PLATE_SEGMENTS, hole.thickness
    k = 1 / np.cos(np.pi / n)                               # wedge corners: apothem r -> corner radius r * k

    def ring(name, r0, r1, z0, z1, rgba, **kw):
        for i in range(n):
            a = 2 * np.pi * np.array([i - 0.5, i + 0.5]) / n
            xy = [(r * k * np.cos(b), r * k * np.sin(b)) for r in (r0, r1) for b in a]
            mesh = spec.add_mesh(name=f"{name}{i}", uservert=[c for x, y in xy for z in (z0, z1) for c in (x, y, z)])
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            world.add_geom(name=f"{name}{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}{i}",
                           pos=hole.centre, quat=quat, rgba=rgba, **kw)

    r_hole = hole.diameter / 2
    orange = [0.95, 0.6, 0.2, 0.45]                      # see-through, so the pen shows inside the hole
    ring("plate", r_hole, C.PLATE_RADIUS, -t / 2, t / 2, orange, group=3, friction=[0.3, 0.005, 0.0001])
    _add_annulus(spec, "plate_visual", r_hole, C.PLATE_RADIUS, t, hole.centre, quat, orange)
    ring("rim", r_hole, r_hole + 0.0025, t / 2, t / 2 + 0.0004, [0.85, 0.05, 0.05, 1], contype=0, conaffinity=0)
    world.add_site(name="hole", pos=hole.centre, quat=quat, size=[0.002, 0, 0], rgba=[1, 0, 0, 1], group=4)

    below = _below(board, hole)
    for i in range(C.LEG_COUNT):
        a = np.deg2rad(C.LEG_ANGLE0) + 2 * np.pi * i / C.LEG_COUNT
        top = hole.centre + R @ [(C.PLATE_RADIUS - 0.008) * np.cos(a), (C.PLATE_RADIUS - 0.008) * np.sin(a),
                                 -t / 2 - C.LEG_DIAMETER / 2]   # capsule end just under the plate
        foot = below + board.R @ [C.LEG_FOOT_RADIUS * np.cos(a), C.LEG_FOOT_RADIUS * np.sin(a), 0]
        foot += C.LEG_DIAMETER / 2 * board.normal               # capsule end rests on the board
        world.add_geom(name=f"leg{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*top, *foot],
                       size=[C.LEG_DIAMETER / 2, 0, 0], rgba=[0.95, 0.6, 0.2, 1])


def _add_annulus(spec, name, r0, r1, t, pos, quat, rgba, n=96):
    """Smooth flat ring (visual only; its own shape is drawn, not the convex hull)."""
    a = 2 * np.pi * np.arange(n) / n
    vert = [(r * np.cos(b), r * np.sin(b), z) for b in a for r in (r0, r1) for z in (-t / 2, t / 2)]
    face = []
    for i in range(n):                                    # vertex 4i + (0 in-bot, 1 in-top, 2 out-bot, 3 out-top)
        I, J = 4 * i, 4 * ((i + 1) % n)
        face += [(I + 1, I + 3, J + 3), (I + 1, J + 3, J + 1),        # top
                 (I + 0, J + 0, J + 2), (I + 0, J + 2, I + 2),        # bottom
                 (I + 2, J + 2, J + 3), (I + 2, J + 3, I + 3),        # outer wall
                 (I + 0, I + 1, J + 1), (I + 0, J + 1, J + 0)]        # hole wall
    mesh = spec.add_mesh(name=name, uservert=np.ravel(vert).tolist(), userface=np.ravel(face).tolist())
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=pos, quat=quat,
                            rgba=rgba, contype=0, conaffinity=0)


def hole_geoms(m):
    """Geom ids of the plate and its legs (the colliding ones, not the visual ring)."""
    return [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(("plate", "leg")) and m.geom_contype[i]]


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
