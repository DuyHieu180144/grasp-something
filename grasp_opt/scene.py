"""MuJoCo scene + physics task trial for the grasp optimizer.

Scene: table (top at z=0), the object (free joint, gravity) resting at A, a green disc marking
B = A + PLACE_DX (20 cm along +x, visual only), the Inspire hand floating (mocap target + stiff
weld, gravity compensated, finger torque limits).  No other obstacle than the table.

Task (run_task, one demo_grasp plan, ~9 s simulated):
  pre-grasp -> approach -> insert -> thumb -> close -> squeeze -> lift LIFT2 (20 cm) -> turn the
  hand ROT_DEG (360 deg) about the wrist axis (hand z, along the fingers) -> carry PLACE_DX along +x
  -> lower until the object touches the table (guarded) -> open -> retreat -> let it settle.
Measured: success, why it failed, push while closing, slip in the hand (after the turn and the
carry), hand force on the table, smallest hand-table distance over the whole task, final pose of
the object at B, and PLANNED vs ACTUAL contacts per hand link.
(trial() is the older, simpler task of run_grasp_opt.py: lift 5 cm, carry, no turn.)

Drawing helpers (draw_contacts) put the planned contacts (cyan on the object, yellow on the hand)
and the actual contacts (red) into a MjvScene, for the renderer and the interactive viewer.
"""
from __future__ import annotations

import glob
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hands"))
from hand_models import INSPIRE  # noqa: E402

OBJ_DIR = os.path.join(HERE, "objects", "mug")
MASS = 0.35          # kg, real porcelain mug (the file's density would give 1.25 kg)
MU_OBJ = 0.7         # object friction.  MuJoCo uses the MAX of the two geoms' friction:
MU_HAND = 0.3        # palm / hand body (hard plastic): a palm contact gets the object's 0.7
MU_FINGER = 0.9      # finger pads (the real Inspire fingers are covered with textured rubber): 0.9


def mu_contact(link):
    """Friction of a contact between the object and hand link `link` (max of the two geoms)."""
    return max(MU_OBJ, MU_HAND if link in ("hand_base_link", "base") else MU_FINGER)
DT = 0.002
# actuated finger joints, the order used everywhere (optimizer variables u, trial targets)
ACTUATED = ["index_proximal_joint", "middle_proximal_joint", "ring_proximal_joint",
            "pinky_proximal_joint", "thumb_proximal_pitch_joint", "thumb_proximal_yaw_joint"]
KP, TLIM = 2.0, 1.0  # same finger position control as the teleop sim (URDF effort limit 1 N m)
PRE_DIST = 0.08      # pre-grasp distance along the retreat direction

# task: pick the object up at A (where it rests) and put it down on the table at B = A + PLACE_DX
# along +x.  No box: the only obstacle is the table.
PLACE_DX = 0.20      # A -> B [m]
LIFT = 0.05          # object lifted this high while carrying [m]
PLACE_TOL = 0.02     # success: object within this distance of B, standing as it stood at A
LIFT2 = 0.20         # run_task: lift this high, then turn the hand about the wrist axis
ROT_DEG = 360.0      # run_task: full turn about the hand z axis (fingers direction) = holding test
SIM_TABLE_CLEAR = 0.005   # run_task: the hand must never come closer than this to the table

# task schedule [s]
PHASES = [("settle", 0.1), ("approach", 0.4), ("close", 0.6), ("lift", 0.6), ("carry", 0.8),
          ("lower", 0.5), ("open", 0.4), ("retreat", 0.5), ("final", 0.6)]
T_AT = {}
_t = 0.0
for _n, _d in PHASES:
    T_AT[_n] = (_t, _t + _d)
    _t += _d
T_END = _t

OBJ_RGBA = [0.85, 0.85, 0.9, 1.0]   # used when the object has no texture


def configure(obj_name, mass=None):
    """Choose the object (objects/<obj_name>/) and its mass (else objects/<name>/info.json, else
    the mug default).  Call before build()."""
    global OBJ_DIR, MASS, OBJ_RGBA
    import json
    OBJ_DIR = os.path.join(HERE, "objects", obj_name)
    info = {}
    ip = os.path.join(OBJ_DIR, "info.json")
    if os.path.exists(ip):
        with open(ip) as f:
            info = json.load(f)
    MASS = float(mass if mass is not None else info.get("mass", MASS))
    OBJ_RGBA = info.get("rgba", OBJ_RGBA)


COL_PLAN_OBJ = np.array([0.0, 1.0, 1.0, 1.0], np.float32)    # cyan: planned contact on the object
COL_PLAN_HAND = np.array([1.0, 0.9, 0.0, 1.0], np.float32)   # yellow: planned contact on the hand
COL_ACTUAL = np.array([1.0, 0.1, 0.1, 1.0], np.float32)      # red: actual contact
COL_LINE = np.array([1.0, 1.0, 1.0, 1.0], np.float32)        # white: planned -> actual (same link)


def hand_only_model() -> mujoco.MjModel:
    """The Inspire hand alone, base at the origin with identity orientation (= dex frame:
    fingers +z, palm normal +x, thumb side +y).  Used by the torch kinematics."""
    s = INSPIRE.spec("Right")
    r = s.body("base")
    r.pos = [0, 0, 0]
    r.quat = [1, 0, 0, 0]
    return s.compile()


def build():
    spec = mujoco.MjSpec()
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    # light sky gradient behind the scene (rendering only)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.95, 0.98], rgb2=[0.62, 0.70, 0.80], width=256, height=256)
    w = spec.worldbody
    for p, dvec in (([0.3, -0.3, 1.2], [-0.3, 0.3, -1]), ([-0.3, 0.3, 1.2], [0.3, -0.3, -1])):
        w.add_light(pos=p, dir=dvec, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    t = w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.02],
                   pos=[0.1, 0, -0.02], rgba=[0.62, 0.48, 0.34, 1])
    t.friction = [0.5, 0.01, 0.001]
    # place B: a flat disc for the eye only (no collision), radius = success tolerance
    w.add_geom(name="place_B", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLACE_TOL, 0.0005, 0],
               pos=[PLACE_DX, 0, 0.0005], rgba=[0.2, 0.8, 0.3, 0.5], contype=0, conaffinity=0)

    mat = spec.add_material(name="obj_mat", rgba=OBJ_RGBA)
    if os.path.exists(os.path.join(OBJ_DIR, "texture.png")):
        spec.add_texture(name="obj_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         file=os.path.join(OBJ_DIR, "texture.png"))
        mat.rgba = [1, 1, 1, 1]
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "obj_tex"
    ob = w.add_body(name="obj", pos=[0, 0, 0.2])
    ob.add_freejoint(name="obj_free")
    spec.add_mesh(name="obj_vis", file=os.path.join(OBJ_DIR, "model.obj"))
    g = ob.add_geom(name="obj_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj_vis",
                    material="obj_mat", contype=0, conaffinity=0, group=2)
    g.density = 0
    for i, f in enumerate(sorted(glob.glob(os.path.join(OBJ_DIR, "model_collision_*.obj")))):
        spec.add_mesh(name=f"obj_c{i}", file=f)
        g = ob.add_geom(name=f"obj_c{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_c{i}",
                        group=3, rgba=[0.8, 0.3, 0.3, 0.5])
        g.condim = 4
        g.friction = [MU_OBJ, 0.02, 0.001]
        g.solref = [0.004, 1.0]
        g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    hs = INSPIRE.spec("Right")
    root = hs.body("base")
    root.pos = [0, 0, 0.6]
    root.quat = [1, 0, 0, 0]

    def mark(b):
        b.gravcomp = 1.0
        for c in b.bodies:
            mark(c)
    mark(root)
    w.add_frame().attach_body(root, "h_", "")
    w.add_body(name="target", mocap=True, pos=[0, 0, 0.6], quat=[1, 0, 0, 0])
    eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="target", name2="h_base",
                           objtype=mujoco.mjtObj.mjOBJ_BODY)
    eq.solref = [0.004, 1.0]
    eq.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
    m = spec.compile()

    I = {}
    nid = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
    I["obj"] = nid(mujoco.mjtObj.mjOBJ_BODY, "obj")
    I["obj_q"] = m.jnt_qposadr[nid(mujoco.mjtObj.mjOBJ_JOINT, "obj_free")]
    I["base_q"] = m.jnt_qposadr[nid(mujoco.mjtObj.mjOBJ_JOINT, "h_floating_base")]
    I["base"] = nid(mujoco.mjtObj.mjOBJ_BODY, "h_base")
    I["mocap"] = int(m.body_mocapid[nid(mujoco.mjtObj.mjOBJ_BODY, "target")])
    I["hand_bodies"] = {b for b in range(m.nbody) if m.body(b).name.startswith("h_")}
    I["obj_geoms"] = [i for i in range(m.ngeom) if m.geom_bodyid[i] == I["obj"] and m.geom_contype[i]]
    I["env_geoms"] = {nid(mujoco.mjtObj.mjOBJ_GEOM, "table"): "table"}
    I["table"] = nid(mujoco.mjtObj.mjOBJ_GEOM, "table")
    I["hand_geoms"] = [g for g in range(m.ngeom) if m.geom_bodyid[g] in I["hand_bodies"]
                       and (m.geom_contype[g] or m.geom_conaffinity[g])]
    I["obj_mat"] = nid(mujoco.mjtObj.mjOBJ_MATERIAL, "obj_mat")
    I["finger_geoms"] = []
    for i in range(m.ngeom):
        if m.geom_bodyid[i] in I["hand_bodies"]:
            finger = any(f in m.body(m.geom_bodyid[i]).name for f in ("thumb", "index", "middle", "ring", "pinky"))
            m.geom_friction[i, 0] = MU_FINGER if finger else MU_HAND
            if finger:
                I["finger_geoms"].append(i)
    I["act"] = np.array([nid(mujoco.mjtObj.mjOBJ_ACTUATOR, "h_" + j) for j in ACTUATED])
    I["qadr"] = np.array([m.jnt_qposadr[nid(mujoco.mjtObj.mjOBJ_JOINT, "h_" + j)] for j in ACTUATED])
    s = MASS / m.body_mass[I["obj"]]
    m.body_mass[I["obj"]] *= s
    m.body_inertia[I["obj"]] *= s
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    I["mass0"] = m.body_mass[I["obj"]].copy()
    I["inertia0"] = m.body_inertia[I["obj"]].copy()
    return m, d, I


def object_vertices(m, d, I):
    """Collision vertices of each convex part, in the OBJECT body frame (list of (n,3))."""
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    d.qpos[q:q + 3] = 0
    d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    parts = []
    for gi in I["obj_geoms"]:
        mid = m.geom_dataid[gi]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        parts.append(d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T)
    return parts


def analyse_object(m, d, I, handle_to=(-1.0, 0.0)):
    """Settle the object on the table, body axis over the world origin, handle turned towards the
    world direction handle_to (default: left, -x).  Returns its rest qpos and the mug geometry
    (body axis centre, radius, height, handle direction), in the object frame."""
    V = np.vstack(object_vertices(m, d, I))
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    H = zmax - zmin
    band = V[(V[:, 2] > zmin + 0.3 * H) & (V[:, 2] < zmin + 0.7 * H)]
    if len(band) < 12:          # few mid-height vertices (e.g. a plain cylinder): use them all
        band = V
    c = 0.5 * (band[:, :2].min(0) + band[:, :2].max(0))
    hb = np.array([], dtype=int)
    if handle_to is None:   # no handle expected (plain cylinder, box, ...): radius = half the smaller extent
        ext = band[:, :2].max(0) - band[:, :2].min(0)
        R = 0.5 * float(ext.min())
    for _ in range(3 if handle_to is not None else 0):   # the handle biases the box centre: drop it, refit
        rel = band[:, :2] - c
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        r = np.linalg.norm(rel, axis=1)
        bins = np.floor((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        rmax = np.array([r[bins == b].max() if np.any(bins == b) else 0 for b in range(36)])
        R = np.median(rmax)
        hb = np.where(rmax > R + 0.012)[0]
        keep = ~np.isin(bins, hb)
        c = 0.5 * (band[keep, :2].min(0) + band[keep, :2].max(0))
    if len(hb):
        hang = (hb + 0.5) / 36 * 2 * np.pi - np.pi
        hdir = np.array([np.cos(hang).mean(), np.sin(hang).mean()])
        hdir /= np.linalg.norm(hdir)
    else:                                              # no handle
        hdir = np.array(handle_to[:2], dtype=float) if handle_to is not None else np.array([1.0, 0.0])
    ht = handle_to if handle_to is not None else hdir
    yaw = math.atan2(ht[1], ht[0]) - math.atan2(hdir[1], hdir[0])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    xy = -(Rz @ c)                                    # body axis over the world origin
    d.qpos[q:q + 3] = [xy[0], xy[1], -zmin + 0.001]
    d.qpos[q + 3:q + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    for _ in range(int(0.6 / DT)):
        mujoco.mj_step(m, d)
    rest = d.qpos[q:q + 7].copy()
    geo = dict(center=c.tolist(), R=float(R), zmin=float(zmin), H=float(H), handle_dir=hdir.tolist(),
               com=m.body_ipos[I["obj"]].tolist())
    return rest, geo


def obj_frame(d, I):
    return d.xpos[I["obj"]].copy(), d.xmat[I["obj"]].reshape(3, 3).copy()


def minjerk(t):
    t = min(max(t, 0.0), 1.0)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(-1))
    return q


def mimic_full(u):
    """6 actuated values -> dict joint name -> angle for all 12 finger joints (MJCF equalities)."""
    i, mi, r, p, tp, ty = u
    f = lambda x: -0.04545 + 1.06399 * x  # noqa: E731
    return {"thumb_proximal_yaw_joint": ty, "thumb_proximal_pitch_joint": tp,
            "thumb_intermediate_joint": 1.334 * tp, "thumb_distal_joint": 0.667 * tp,
            "index_proximal_joint": i, "index_intermediate_joint": f(i),
            "middle_proximal_joint": mi, "middle_intermediate_joint": f(mi),
            "ring_proximal_joint": r, "ring_intermediate_joint": f(r),
            "pinky_proximal_joint": p, "pinky_intermediate_joint": f(p)}


def set_hand(m, d, I, R, pos, u):
    b = I["base_q"]
    d.qpos[b:b + 3] = pos
    d.qpos[b + 3:b + 7] = quat_of(R)
    d.mocap_pos[I["mocap"]] = pos
    d.mocap_quat[I["mocap"]] = quat_of(R)
    for name, v in mimic_full(u).items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "h_" + name)
        d.qpos[m.jnt_qposadr[j]] = v


def contacts(m, d, I):
    """Hand-object contacts as (hand link, point in object frame, normal force, world point), and
    the total hand normal force on the environment (the table)."""
    x, R = obj_frame(d, I)
    out, env = [], 0.0
    f = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        h1, h2 = b1 in I["hand_bodies"], b2 in I["hand_bodies"]
        if h1 == h2:
            continue
        other = c.geom2 if h1 else c.geom1
        hb = b1 if h1 else b2
        mujoco.mj_contactForce(m, d, i, f)
        if m.geom_bodyid[other] == I["obj"]:
            out.append((m.body(hb).name[2:], R.T @ (c.pos - x), float(f[0]), c.pos.copy()))
        elif other in I["env_geoms"]:
            env += f[0]
    return out, env


def align_contacts(planned, actual, tol=0.01):
    """Planned contacts (list of dict link, p_obj) vs actual contacts (from contacts()).
    Per planned link: force-weighted mean of that link's actual contact points (object frame) and
    its distance to the planned point.  Also the links that touch without being planned."""
    by_link = {}
    for link, p, fN, _ in actual:
        by_link.setdefault(link, []).append((p, max(fN, 1e-6)))
    per = {}
    for c in planned:
        lst = by_link.get(c["link"])
        if not lst:
            per[c["link"]] = None
            continue
        P = np.array([p for p, _ in lst])
        w = np.array([f for _, f in lst])
        mean = (w[:, None] * P).sum(0) / w.sum()
        per[c["link"]] = float(np.linalg.norm(mean - np.asarray(c["p_obj"])))
    planned_links = {c["link"] for c in planned}
    unplanned = sorted(k for k in by_link if k not in planned_links)
    hit = [e for e in per.values() if e is not None]
    return dict(per_link=per, unplanned=unplanned, n_planned=len(per),
                n_touch=len(hit), n_match=sum(e < tol for e in hit),
                mean_err=float(np.mean(hit)) if hit else None)


# ----------------------------------------------------------------------------- drawing
def _add(scn, typ, size, pos, rgba):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, typ, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                        np.eye(3).reshape(-1), rgba)
    g.emission = 0.8
    scn.ngeom += 1
    return g


COL_PRED = np.array([1.0, 0.5, 0.0, 1.0], np.float32)       # orange: contact predicted by the closing sweep
COL_HUMAN = np.array([0.7, 0.2, 1.0, 1.0], np.float32)      # purple: where the human touched


def draw_contacts(m, d, I, scn, planned, show_actual=True, predicted=None, human=None):
    """Planned contacts: cyan dot on the object, yellow dot on the hand link (both follow their
    body).  predicted / human: lists of object-frame points (orange / purple).  Actual contacts:
    red dots; white line from each planned object point to the mean actual contact of the same link."""
    xo, Ro = obj_frame(d, I)
    sph = mujoco.mjtGeom.mjGEOM_SPHERE
    for pts, col, r in ((human, COL_HUMAN, 0.005), (predicted, COL_PRED, 0.0045)):
        for p in pts or []:
            _add(scn, sph, [r, 0, 0], xo + Ro @ np.asarray(p), col)
    pw = {}
    for c in planned or []:
        p = xo + Ro @ np.asarray(c["p_obj"])
        pw[c["link"]] = p
        _add(scn, sph, [0.006, 0, 0], p, COL_PLAN_OBJ)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "h_" + c["link"])
        ph = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(c["p_link"])
        _add(scn, sph, [0.005, 0, 0], ph, COL_PLAN_HAND)
    if not show_actual:
        return
    act, _ = contacts(m, d, I)
    by_link = {}
    for link, _, fN, pwld in act:
        _add(scn, sph, [0.004, 0, 0], pwld, COL_ACTUAL)
        by_link.setdefault(link, []).append(pwld)
    for link, p in pw.items():
        if link in by_link:
            g = _add(scn, mujoco.mjtGeom.mjGEOM_LINE, [1, 1, 1], [0, 0, 0], COL_LINE)
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 4.0, p, np.mean(by_link[link], 0))


# ----------------------------------------------------------------------------- task
def pregrasp_pos(plan):
    """Pre-grasp position: PRE_DIST back from the grasp along plan['retreat'] (unit vector,
    world), default = back along the palm normal."""
    R, pg = np.asarray(plan["R"]), np.asarray(plan["pos"])
    ret = np.asarray(plan.get("retreat", -R[:, 0]))
    return pg + ret * PRE_DIST


def path_collides(m, d, I, rest, plan, depth=0.002):
    """Kinematic check of the approach path with the hand in preshape (no physics)."""
    q = I["obj_q"]
    R, pg = np.asarray(plan["R"]), np.asarray(plan["pos"])
    pp = pregrasp_pos(plan)
    for s in (0.0, 0.25, 0.5, 0.75, 0.9):
        mujoco.mj_resetData(m, d)
        d.qpos[q:q + 7] = rest
        set_hand(m, d, I, R, pp + s * (pg - pp), plan["u_pre"])
        mujoco.mj_forward(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in I["hand_bodies"]) != (b2 in I["hand_bodies"]) and c.dist < -depth:
                return True
    return False


def preview(m, d, I, rest, plan):
    """Put the hand at the PLANNED grasp pose (kinematic, no physics) for the plan image."""
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    d.qpos[q:q + 7] = rest
    set_hand(m, d, I, np.asarray(plan["R"]), np.asarray(plan["pos"]), plan["u_opt"])
    mujoco.mj_forward(m, d)


def _phase(t, name):
    a, b = T_AT[name]
    return minjerk((t - a) / (b - a))


def trial(m, d, I, rest, plan, noise=None, frame_cb=None, frame_every=0.04):
    """Run the whole task for one plan.  plan: R (3x3 base rotation), pos (base position at the
    grasp), u_pre / u_close (6 actuated targets), optional retreat (unit vector) and
    contacts_planned.  noise: seed for perception/physics noise or None.
    frame_cb(d, t) is called every frame_every seconds (rendering)."""
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    m.body_mass[I["obj"]] = I["mass0"]
    m.body_inertia[I["obj"]] = I["inertia0"]
    for gi in I["obj_geoms"]:
        m.geom_friction[gi, 0] = MU_OBJ
    objq = np.array(rest, dtype=np.float64)
    if noise is not None:
        rng = np.random.default_rng(noise)
        objq[0:2] += np.clip(rng.normal(0, 0.003, 2), -0.006, 0.006)
        dyaw = np.clip(rng.normal(0, math.radians(3)), -math.radians(6), math.radians(6))
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, np.array([math.cos(dyaw / 2), 0, 0, math.sin(dyaw / 2)]), objq[3:7])
        objq[3:7] = out
        fs, ms = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2)
        for gi in I["obj_geoms"]:
            m.geom_friction[gi, 0] = MU_OBJ * fs
        m.body_mass[I["obj"]] = I["mass0"] * ms
        m.body_inertia[I["obj"]] = I["inertia0"] * ms
    mujoco.mj_setConst(m, d)          # NB: resets d.qpos to qpos0 -> set the poses after it
    d.qpos[q:q + 7] = objq
    R, pg = np.asarray(plan["R"]), np.asarray(plan["pos"])
    pp = pregrasp_pos(plan)
    ret = (pp - pg) / np.linalg.norm(pp - pg)
    u_pre, u_close = np.asarray(plan["u_pre"]), np.asarray(plan["u_close"])
    set_hand(m, d, I, R, pp, u_pre)
    mujoco.mj_forward(m, d)
    obj0 = d.xpos[I["obj"]].copy()
    # carry: lift LIFT, move PLACE_DX along +x, put it down at B
    Ro0 = obj_frame(d, I)[1]
    lift = LIFT
    carry = np.array([PLACE_DX, 0.0, 0.0])
    lower = -(LIFT - 0.003)
    place_B = obj0[:2] + carry[:2]
    res = dict(env_force_grasp=0.0, env_force_place=0.0)
    rel_close = None
    nsteps = int(round(T_END / DT))
    every = max(1, int(round(frame_every / DT)))
    k_close, k_carry = int(round(T_AT["close"][1] / DT)), int(round(T_AT["carry"][1] / DT))
    for k in range(nsteps + 1):
        t = k * DT
        pos = pp + _phase(t, "approach") * (pg - pp)
        pos = pos + np.array([0, 0, lift]) * _phase(t, "lift") + carry * _phase(t, "carry")
        pos = pos + np.array([0, 0, lower]) * _phase(t, "lower")
        pos = pos + (ret * PRE_DIST + np.array([0, 0, 0.05])) * _phase(t, "retreat")
        d.mocap_pos[I["mocap"]] = pos
        if t < T_AT["open"][0]:
            tgt = u_pre + _phase(t, "close") * (u_close - u_pre)
        else:
            tgt = u_close + _phase(t, "open") * (u_pre - u_close)
        d.ctrl[I["act"]] = np.clip(KP * (tgt - d.qpos[I["qadr"]]), -TLIM, TLIM)
        if frame_cb is not None and k % every == 0:
            frame_cb(d, t)
        if k == k_close:
            xo, Ro = obj_frame(d, I)
            xb, Rb = d.xpos[I["base"]], d.xmat[I["base"]].reshape(3, 3)
            rel_close = (Rb.T @ (xo - xb), Rb.T @ Ro)
            res["push_mm"] = float(np.linalg.norm((xo - obj0)[:2]) * 1000)
            act, _ = contacts(m, d, I)
            res["align"] = align_contacts(plan.get("contacts_planned", []), act)
            res["contacts_closed"] = [(l_, p.round(4).tolist(), round(f_, 2)) for l_, p, f_, _ in act]
        if k == k_carry:
            xo, Ro = obj_frame(d, I)
            xb, Rb = d.xpos[I["base"]], d.xmat[I["base"]].reshape(3, 3)
            res["slip_mm"] = float(np.linalg.norm(Rb.T @ (xo - xb) - rel_close[0]) * 1000)
            cosang = (np.trace(rel_close[1].T @ (Rb.T @ Ro)) - 1) / 2
            res["slip_deg"] = float(math.degrees(math.acos(np.clip(cosang, -1, 1))))
            res["carry_lift_mm"] = float((xo[2] - obj0[2]) * 1000)
        if k % 10 == 0:
            if T_AT["approach"][0] <= t <= T_AT["close"][1]:
                _, e = contacts(m, d, I)
                res["env_force_grasp"] = max(res["env_force_grasp"], e)
            elif T_AT["lower"][0] <= t:
                _, e = contacts(m, d, I)
                res["env_force_place"] = max(res["env_force_place"], e)
        mujoco.mj_step(m, d)
    # final state: is the object standing at B as it stood at A?
    xo, Ro = obj_frame(d, I)
    res["final_dz_mm"] = float((xo[2] - obj0[2]) * 1000)
    rel = xo[:2] - place_B
    res["final_off_mm"] = float(np.linalg.norm(rel) * 1000)
    res["final_tilt_deg"] = float(math.degrees(math.acos(np.clip(Ro0[:, 2] @ Ro[:, 2], -1, 1))))
    res["obj_speed"] = float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.body_jntadr[I["obj"]]]:][:3]))
    carried = res["carry_lift_mm"] > lift * 1000 - 30 and res["slip_mm"] < 20 and res["slip_deg"] < 15
    placed = abs(res["final_dz_mm"]) < 10 and np.linalg.norm(rel) < PLACE_TOL and res["final_tilt_deg"] < 10
    res["success"] = bool(carried and placed and res["env_force_grasp"] < 5.0)
    if not res["success"]:
        res["why"] = ("hit the table while grasping" if res["env_force_grasp"] >= 5 else
                      "dropped while carrying" if res["carry_lift_mm"] <= lift * 1000 - 30 else
                      "slipped in the hand" if not carried else
                      "put down off B / tipped over")
    return res


# ============================================================================= task v2: planned closing
# A plan from demo_grasp.py: two-segment approach (pre-grasp -> insertion start -> grasp) with the
# thumb turned out to the side, then the thumb swings round (yaw) to the far side of the object,
# then every planned finger closes so that all reach their predicted contact angle at the same
# time, and as soon as a finger touches the object it switches to force mode (torque ramped to its
# planned value) instead of pushing on to a fixed angle.
FINGER_ACT = {"index": 0, "middle": 1, "ring": 2, "pinky": 3, "thumb": 4}
FINGER_BODIES = {"index": ["index_proximal", "index_intermediate"],
                 "middle": ["middle_proximal", "middle_intermediate"],
                 "ring": ["ring_proximal", "ring_intermediate"],
                 "pinky": ["pinky_proximal", "pinky_intermediate"],
                 "thumb": ["thumb_proximal", "thumb_intermediate", "thumb_distal"]}
U_HI = np.array([1.47, 1.47, 1.47, 1.47, 0.6, 1.308])
PHASES2 = [("settle", 0.1), ("approach", 0.5), ("insert", 0.3), ("thumb", 0.3), ("close", 0.5), ("squeeze", 0.3),
           ("lift", 1.0), ("rotate", 2.5), ("carry", 0.8), ("lower", 1.0), ("open", 0.4), ("retreat", 0.6),
           ("final", 0.6)]
T2 = {}
_t = 0.0
for _n, _d in PHASES2:
    T2[_n] = (_t, _t + _d)
    _t += _d
T2_END = _t
KP2 = 4.0
INSERT_DIST = 0.03   # last straight insertion along plan["insert"]
PRE2 = 0.10          # pre-grasp: this far from the insertion start along plan["retreat"]
SQUEEZE_RAMP = 0.2   # s to ramp a finger's torque to its planned value after it touches


def plan_points(plan):
    """World positions of the hand base: pre-grasp P, insertion start Ip, grasp G (1 mm short)."""
    R, G = np.asarray(plan["R"]), np.asarray(plan["pos"])
    ins, ret = np.asarray(plan["insert"]), np.asarray(plan["retreat"])
    Ip = G - ins * INSERT_DIST
    return R, Ip + ret * PRE2, Ip, G - ins * 0.001


def _ph2(t, name):
    a, b = T2[name]
    return minjerk((t - a) / (b - a))


def finger_body_ids(m):
    return {f: {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "h_" + b) for b in bl}
            for f, bl in FINGER_BODIES.items()}


def _touching_bodies(m, d, I):
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b2 == I["obj"]:
            out.add(b1)
        elif b1 == I["obj"]:
            out.add(b2)
    return out


def table_clearance(m, d, I, distmax=0.03):
    """Smallest distance between any hand geom and the table (MuJoCo's exact geom distance)."""
    ft = np.zeros(6)
    return min(mujoco.mj_geomDistance(m, d, g, I["table"], distmax, ft) for g in I["hand_geoms"])


def _obj_on_table(m, d, I):
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 == I["table"] and c.geom2 in I["obj_geoms"]) or (c.geom2 == I["table"] and c.geom1 in I["obj_geoms"]):
            return True
    return False


def link_forces(actual):
    f = {}
    for link, _, fN, _ in actual:
        f[link] = f.get(link, 0.0) + fN
    return f


def run_task(m, d, I, rest, plan, noise=None, frame_cb=None, frame_every=0.04):
    """Execute a demo_grasp plan: approach, insert, synchronised guarded closing, squeeze with the
    planned finger torques, lift LIFT2, turn ROT_DEG about the wrist axis, carry to B, lower until
    the object touches the table, open, retreat, settle."""
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    m.body_mass[I["obj"]] = I["mass0"]
    m.body_inertia[I["obj"]] = I["inertia0"]
    for gi in I["obj_geoms"]:
        m.geom_friction[gi, 0] = MU_OBJ
    for gi in I["finger_geoms"]:
        m.geom_friction[gi, 0] = MU_FINGER
    objq = np.array(rest, dtype=np.float64)
    if noise is not None:
        rng = np.random.default_rng(noise)
        objq[0:2] += np.clip(rng.normal(0, 0.003, 2), -0.006, 0.006)
        dyaw = np.clip(rng.normal(0, math.radians(3)), -math.radians(6), math.radians(6))
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, np.array([math.cos(dyaw / 2), 0, 0, math.sin(dyaw / 2)]), objq[3:7])
        objq[3:7] = out
        fs, ms = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2)
        for gi in I["obj_geoms"]:
            m.geom_friction[gi, 0] = MU_OBJ * fs          # dusty / smooth object: every contact
        for gi in I["finger_geoms"]:
            m.geom_friction[gi, 0] = MU_FINGER * fs
        m.body_mass[I["obj"]] = I["mass0"] * ms
        m.body_inertia[I["obj"]] = I["inertia0"] * ms
    mujoco.mj_setConst(m, d)          # NB: resets d.qpos to qpos0 -> set the poses after it
    d.qpos[q:q + 7] = objq
    R, P, Ip, G = plan_points(plan)
    ins = np.asarray(plan["insert"])
    u_pre, u_c, tau = (np.asarray(plan[k], dtype=np.float64) for k in ("u_pre", "u_contact", "tau"))
    active = list(plan["fingers"])
    act_of = dict(FINGER_ACT)
    yaw_thumb = plan.get("thumb_close") == "yaw"
    if yaw_thumb:
        act_of["thumb"] = 5           # the thumb closes by turning in (yaw); its pitch stays open
    set_hand(m, d, I, R, P, u_pre)
    mujoco.mj_forward(m, d)
    obj0 = d.xpos[I["obj"]].copy()
    Ro0 = obj_frame(d, I)[1]
    lift = LIFT2
    carry = np.array([PLACE_DX, 0.0, 0.0])
    lower = -(LIFT2 + 0.002)          # guarded: stops as soon as the object touches the table
    place_B = obj0[:2] + carry[:2]
    rot_axis = R[:, 2]                # wrist axis = hand z (along the fingers), through the wrist
    z_stop = None
    table_min = np.inf
    slip_rot = 0.0
    FB = finger_body_ids(m)
    touched = {f: None for f in active}
    q_touch = {}
    target, lim = u_pre.copy(), np.full(6, TLIM)
    res = dict(env_force_grasp=0.0, env_force_place=0.0)
    rel_sq = None
    nsteps = int(round(T2_END / DT))
    every = max(1, int(round(frame_every / DT)))
    k_sq, k_carry = int(round(T2["squeeze"][1] / DT)), int(round(T2["carry"][1] / DT))
    k_rot = int(round(T2["rotate"][1] / DT))
    for k in range(nsteps + 1):
        t = k * DT
        pos = P + (Ip - P) * _ph2(t, "approach") + (G - Ip) * _ph2(t, "insert")
        pos = pos + np.array([0, 0, lift]) * _ph2(t, "lift") + carry * _ph2(t, "carry")
        pos = pos + np.array([0, 0, lower]) * _ph2(t, "lower")
        if T2["lower"][0] <= t and z_stop is None and _obj_on_table(m, d, I):
            z_stop = d.mocap_pos[I["mocap"]][2]       # placed: stop going down
        if z_stop is not None:
            pos[2] = max(pos[2], z_stop)
        pos = pos + (-ins * 0.06 + np.array([0, 0, 0.06])) * _ph2(t, "retreat")
        d.mocap_pos[I["mocap"]] = pos
        if T2["rotate"][0] <= t <= T2["rotate"][1] + DT:
            ang = math.radians(ROT_DEG) * _ph2(t, "rotate")
            q_rot = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q_rot, rot_axis, ang)
            q_out = np.zeros(4)
            mujoco.mju_mulQuat(q_out, q_rot, quat_of(R))
            d.mocap_quat[I["mocap"]] = q_out
        if t < T2["open"][0]:
            tb = _touching_bodies(m, d, I) if t >= T2["insert"][0] else set()
            s = _ph2(t, "close")
            for f, j in act_of.items():
                if f not in active:
                    target[j], lim[j] = u_pre[j], TLIM
                    continue
                if touched[f] is None and FB[f] & tb:
                    touched[f], q_touch[f] = t, d.qpos[I["qadr"][j]]
                if touched[f] is None:
                    if t <= T2["close"][1]:
                        target[j] = u_pre[j] + s * (u_c[j] - u_pre[j])
                    else:   # not touching yet: keep closing slowly until it does
                        target[j] = min(U_HI[j], target[j] + 0.5 * DT)
                    lim[j] = TLIM
                else:       # force mode: push past the contact, torque limited to the plan
                    target[j] = min(U_HI[j], q_touch[f] + 0.4)
                    lim[j] = max(0.02, tau[j] * min(1.0, (t - touched[f]) / SQUEEZE_RAMP))
            if not yaw_thumb:
                target[5], lim[5] = u_pre[5] + _ph2(t, "thumb") * (u_c[5] - u_pre[5]), TLIM
            elif "thumb" not in active:
                target[5], lim[5] = u_pre[5], TLIM
            target[4] = u_pre[4] if yaw_thumb else target[4]
        else:
            target = np.array([0, 0, 0, 0, 0, u_c[5]])
            lim = np.full(6, TLIM)
        d.ctrl[I["act"]] = np.clip(KP2 * (target - d.qpos[I["qadr"]]), -lim, lim)
        if frame_cb is not None and k % every == 0:
            frame_cb(d, t)
        if k == k_sq:
            xo, Ro = obj_frame(d, I)
            xb, Rb = d.xpos[I["base"]], d.xmat[I["base"]].reshape(3, 3)
            rel_sq = (Rb.T @ (xo - xb), Rb.T @ Ro)
            res["push_mm"] = float(np.linalg.norm(xo - obj0) * 1000)
            act, _ = contacts(m, d, I)
            res["align_plan"] = align_contacts(plan.get("contacts_planned", []), act)
            res["align_aim"] = align_contacts(plan.get("contacts_aimed", []), act)
            res["link_force"] = link_forces(act)
            res["contacts_sq"] = [(l_, p.round(4).tolist(), round(f_, 2)) for l_, p, f_, _ in act]
            tt = [v for v in touched.values() if v is not None]
            res["touch_t"] = {f: v for f, v in touched.items()}
            res["n_touched"] = len(tt)
            res["arrival_spread_ms"] = float((max(tt) - min(tt)) * 1000) if len(tt) > 1 else 0.0
        if rel_sq is not None and T2["rotate"][0] <= t <= T2["rotate"][1] and k % 25 == 0:
            xo, _ = obj_frame(d, I)
            xb, Rb = d.xpos[I["base"]], d.xmat[I["base"]].reshape(3, 3)
            slip_rot = max(slip_rot, float(np.linalg.norm(Rb.T @ (xo - xb) - rel_sq[0]) * 1000))
        if k == k_rot:
            res["slip_rot_mm"] = slip_rot
        if k == k_carry:
            xo, Ro = obj_frame(d, I)
            xb, Rb = d.xpos[I["base"]], d.xmat[I["base"]].reshape(3, 3)
            res["slip_mm"] = float(np.linalg.norm(Rb.T @ (xo - xb) - rel_sq[0]) * 1000)
            cosang = (np.trace(rel_sq[1].T @ (Rb.T @ Ro)) - 1) / 2
            res["slip_deg"] = float(math.degrees(math.acos(np.clip(cosang, -1, 1))))
            res["carry_lift_mm"] = float((xo[2] - obj0[2]) * 1000)
        if k % 10 == 0 and t >= T2["approach"][0] and not (T2["lift"][1] < t < T2["lower"][0]):
            table_min = min(table_min, table_clearance(m, d, I))     # high up (turn, carry): far away anyway
        if k % 10 == 0:
            if T2["approach"][0] <= t <= T2["squeeze"][1]:
                _, e = contacts(m, d, I)
                res["env_force_grasp"] = max(res["env_force_grasp"], e)
            elif T2["lower"][0] <= t:
                _, e = contacts(m, d, I)
                res["env_force_place"] = max(res["env_force_place"], e)
        mujoco.mj_step(m, d)
    xo, Ro = obj_frame(d, I)
    res["final_dz_mm"] = float((xo[2] - obj0[2]) * 1000)
    rel = xo[:2] - place_B
    res["final_off_mm"] = float(np.linalg.norm(rel) * 1000)
    res["final_tilt_deg"] = float(math.degrees(math.acos(np.clip(Ro0[:, 2] @ Ro[:, 2], -1, 1))))
    res["table_clear_mm"] = float(table_min * 1000)
    carried = res["carry_lift_mm"] > lift * 1000 - 30 and res["slip_mm"] < 20 and res["slip_deg"] < 15
    placed = abs(res["final_dz_mm"]) < 10 and np.linalg.norm(rel) < PLACE_TOL and res["final_tilt_deg"] < 10
    table_ok = table_min >= SIM_TABLE_CLEAR - 1e-4 and res["env_force_grasp"] < 5.0
    res["success"] = bool(carried and placed and table_ok)
    if not res["success"]:
        res["why"] = (f"hand within {SIM_TABLE_CLEAR * 1000:.0f} mm of the table" if not table_ok else
                      "dropped while lifting / turning / carrying" if res["carry_lift_mm"] <= lift * 1000 - 30 else
                      "slipped in the hand" if not carried else
                      "put down off B / tipped over")
    return res
