"""RobotEra STAR1 in MuJoCo, standing still in front of a table: legs and neck locked, waist (3 joints,
limited), both 7-joint arms and both 12-joint hands driven by position servos.

    python box_sort/star1.py              # viewer (Control sliders move every joint)
    python box_sort/star1.py --check      # standing / servo-hold / hand-frame checks, no window
    python box_sort/star1.py --render out.png

The model is made from RobotEra's own URDF (assets/robots/star1/star1/urdf/l3_with_hand_fixedpin_xml.urdf,
not edited).  The URDF is rewritten in memory before MuJoCo reads it:
  - Re-rooted at the pelvis.  In the URDF the root is the torso (base_link) and the legs hang off the
    waist joints, so fixing the root would fix the torso and swing the legs.  Here the pelvis
    (waist_yaw_link) is the root, fixed to the world, and the waist chain is turned round: pelvis -yaw->
    roll -pitch-> torso, about the same pivot point.  Every waist joint keeps the URDF's sign (a joint
    angle q means the same pose as in the URDF), only its range is narrowed (WAIST_RANGE).
  - Legs locked straight (README "upright": hip pitch 30, knee -60, ankle pitch 30 deg) and the neck
    locked looking down at the table: these joints become fixed joints.
  - Collision geometry = the URDF meshes (MuJoCo uses their convex hulls); visual copies are dropped.
Moving bodies are gravity compensated, so the servos only work against motion and contact: a servo
target placed slightly inside an object presses on it with a bounded force (stiffness x depth).
"""
from __future__ import annotations

import argparse
import math
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
URDF = os.path.join(ROOT, "assets", "robots", "star1", "star1", "urdf", "l3_with_hand_fixedpin_xml.urdf")
MESHDIR = os.path.join(os.path.dirname(os.path.dirname(URDF)), "meshes")

# ---------------------------------------------------------------- joints
LEG_LOCK = {"hip_pitch_joint": 30.0, "knee_joint": -60.0, "ankle_pitch_joint": 30.0}   # deg, upright
NECK_LOCK = {"neck_yaw_joint": 0.0, "neck_pitch_joint": 30.0}                           # deg, looking down
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
WAIST_LOCKED = True       # user 2026-11-27: hips locked (no turn, no bend), only the two arms move
# rad, URDF sign: pitch < 0 bends the torso forward
WAIST_RANGE = {"waist_yaw_joint": (-0.5, 0.5), "waist_roll_joint": (-0.15, 0.15), "waist_pitch_joint": (-0.45, 0.08)}
ARM = ["shoulder_pitch_joint", "shoulder_roll_joint", "arm_yaw_joint", "elbow_pitch_joint",
       "elbow_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint"]
HAND = ["hand_thumb_bend_joint", "hand_thumb_rota_joint1", "hand_thumb_rota_joint2",
        "hand_index_bend_joint", "hand_index_joint1", "hand_index_joint2",
        "hand_mid_joint1", "hand_mid_joint2", "hand_ring_joint1", "hand_ring_joint2",
        "hand_pinky_joint1", "hand_pinky_joint2"]
SIDES = ("left", "right")


def active_waist():
    """Waist joints that move (none while WAIST_LOCKED)."""
    return [] if WAIST_LOCKED else list(WAIST)


def arm_joints(side):
    return [f"{side}_{j}" for j in ARM]


def hand_joints(side):
    return [f"{side}_{j}" for j in HAND]


# servos: kp [N m / rad], kv [N m s / rad]
WAIST_KP, WAIST_KV = 1500.0, 80.0
ARM_KP = [400.0, 400.0, 250.0, 250.0, 60.0, 50.0, 50.0]
ARM_KV = [25.0, 25.0, 15.0, 15.0, 3.0, 2.5, 2.5]
FINGER_KP, FINGER_KV = 4.0, 0.08

# ---------------------------------------------------------------- scene
TABLE_TOP = 0.90          # m, table height (table_study.py, waist locked, flick: best of 0.70..1.05)
TABLE_FRONT = 0.15        # m, x of the table's front edge (pelvis at x = 0, facing +x; body front <= 0.14)
TABLE_SIZE = (1.6, 2.0)   # m, depth (x) and width (y): room for 50 cm boxes rolled away or sideways

# contact groups: robot geoms touch the environment but not each other; the environment touches itself
ROBOT_CONTYPE, ROBOT_CONAFF = 2, 1
ENV_CONTYPE, ENV_CONAFF = 1, 1

ROBOT_RGBA = [0.86, 0.87, 0.89, 1.0]
HAND_RGBA = [0.36, 0.38, 0.42, 1.0]
SKY_TOP, SKY_BOTTOM = [0.45, 0.70, 0.95], [0.86, 0.93, 1.0]
FLOOR_RGB = ([0.93, 0.92, 0.88], [0.88, 0.87, 0.83])
TABLE_RGBA = [0.86, 0.74, 0.56, 1.0]       # light wood


def _rot_rpy(rpy):
    return Rotation.from_euler("xyz", rpy)        # URDF rpy: fixed axes x, y, z


def _lock(j, angle):
    """Turn a revolute URDF joint into a fixed one at `angle` (rad)."""
    o = j.find("origin")
    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
    axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
    r = _rot_rpy(rpy) * Rotation.from_rotvec(axis * angle)
    o.set("rpy", " ".join(f"{v:.10g}" for v in r.as_euler("xyz")))
    j.set("type", "fixed")
    for tag in ("axis", "limit", "dynamics"):
        e = j.find(tag)
        if e is not None:
            j.remove(e)


def urdf_text(mount_z=0.0):
    """The rewritten URDF (see module doc).  mount_z: height of the pelvis frame above the floor."""
    tree = ET.parse(URDF)
    r = tree.getroot()
    comp = r.find("mujoco/compiler")
    comp.set("meshdir", MESHDIR)
    comp.set("discardvisual", "true")
    comp.set("fusestatic", "true")
    joints = {j.get("name"): j for j in r.findall("joint")}

    for name, j in joints.items():
        for k, deg in LEG_LOCK.items():
            if name.endswith(k):
                _lock(j, math.radians(deg))
        if name in NECK_LOCK:
            _lock(j, math.radians(NECK_LOCK[name]))
        if name.endswith(("hip_roll_joint", "hip_yaw_joint", "ankle_roll_joint")):
            _lock(j, 0.0)

    # waist chain turned round: pelvis(waist_yaw_link) -yaw-> waist_roll_link -roll-> waist_pitch_link
    # -pitch-> torso_pivot -fixed(0,0,+0.1015)-> waist_base_link -fixed-> base_link
    wp = joints["waist_pitch_joint"]
    d = [float(v) for v in wp.find("origin").get("xyz").split()]
    assert d[0] == 0 and d[1] == 0 and d[2] < 0
    for name, parent, child in (("waist_yaw_joint", "waist_yaw_link", "waist_roll_link"),
                                ("waist_roll_joint", "waist_roll_link", "waist_pitch_link"),
                                ("waist_pitch_joint", "waist_pitch_link", "torso_pivot")):
        j = joints[name]
        j.find("parent").set("link", parent)
        j.find("child").set("link", child)
        j.find("origin").set("xyz", "0 0 0")
        assert j.find("origin").get("rpy", "0 0 0").split() == ["0", "0", "0"]
        ax = -np.array([float(v) for v in j.find("axis").get("xyz").split()])
        j.find("axis").set("xyz", " ".join(f"{v:g}" for v in ax))
        lim = j.find("limit")
        lo, hi = WAIST_RANGE[name]
        lim.set("lower", str(lo))
        lim.set("upper", str(hi))
        if WAIST_LOCKED:
            _lock(j, 0.0)
    wb = joints["waist_base_joint"]
    wb.find("parent").set("link", "torso_pivot")
    wb.find("child").set("link", "waist_base_link")
    wb.find("origin").set("xyz", f"0 0 {-d[2]}")
    tb = ET.SubElement(r, "joint", name="torso_base_joint", type="fixed")
    ET.SubElement(tb, "parent", link="waist_base_link")
    ET.SubElement(tb, "child", link="base_link")
    ET.SubElement(tb, "origin", xyz="0 0 0", rpy="0 0 0")
    # waist_base_link -> base_link was base_link -> waist_base_link (identity), so it is simply reversed
    ET.SubElement(r, "link", name="torso_pivot")
    # root: a mount link, fixed to the pelvis at the standing height
    ET.SubElement(r, "link", name="mount")
    mj = ET.SubElement(r, "joint", name="mount_joint", type="fixed")
    ET.SubElement(mj, "parent", link="mount")
    ET.SubElement(mj, "child", link="waist_yaw_link")
    ET.SubElement(mj, "origin", xyz=f"0 0 {mount_z}", rpy="0 0 0")
    return ET.tostring(r, encoding="unicode")


def _robot_spec(mount_z):
    spec = mujoco.MjSpec.from_string(urdf_text(mount_z))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.timestep = 0.002
    spec.compiler.discardvisual = False      # (the URDF parse already dropped visual meshes; keep our textures)
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    return spec


def _min_z(m, d):
    z = np.inf
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        z = min(z, v[:, 2].min())
    return z


_MOUNT_Z = None


def mount_z():
    """Pelvis height that puts the feet on the floor (computed once)."""
    global _MOUNT_Z
    if _MOUNT_Z is None:
        m = _robot_spec(0.0).compile()
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        _MOUNT_Z = -_min_z(m, d)
    return _MOUNT_Z


# ---------------------------------------------------------------- hand frames
# Frames on the hand (in the hand_link frame of the URDF, which is the wrist_roll_link frame shifted
# 0.04 m down its z).  hand_link: fingers point along -z, index finger on +x, pinky on -x, the palm
# faces -y on the left hand and +y on the right hand (fingers curl that way).
HAND_LINK_OFFSET = np.array([0.0, 0.0, -0.04])


def build(table=True, extra=None):
    """Return (model, data, info).  extra(spec) adds objects (boxes ...) to the scene."""
    spec = _robot_spec(mount_z())
    for g in spec.geoms:
        g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
        g.rgba = HAND_RGBA if "hand" in g.parent.name else ROBOT_RGBA
        g.friction = [1.0, 0.01, 0.001]          # rubber-like finger pads
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    for j in spec.joints:
        hand = "hand" in j.name
        j.armature = 0.002 if hand else 0.05
        j.damping = [0.02 if hand else 1.0, 0.0, 0.0]

    wb = spec.worldbody
    # bright room: sky-blue gradient background, light floor, strong soft light
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=SKY_TOP, rgb2=SKY_BOTTOM, width=512, height=3072)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=FLOOR_RGB[0], rgb2=FLOOR_RGB[1], width=512, height=512)
    spec.add_material(name="grid", texrepeat=[8, 8], reflectance=0.0).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="grid",
                contype=ENV_CONTYPE, conaffinity=ENV_CONAFF)
    wb.add_light(pos=[0.6, 0.0, 3.0], dir=[0, 0, -1], diffuse=[0.45, 0.45, 0.45], castshadow=True)
    wb.add_light(pos=[1.5, -1.5, 2.5], dir=[-0.5, 0.5, -0.6], diffuse=[0.25, 0.25, 0.25], castshadow=False)
    if table:
        dx, wy = TABLE_SIZE
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[dx / 2, wy / 2, 0.02],
                    pos=[TABLE_FRONT + dx / 2, 0.0, TABLE_TOP - 0.02], rgba=TABLE_RGBA,
                    friction=[0.4, 0.005, 0.0001], contype=ENV_CONTYPE, conaffinity=ENV_CONAFF)
    wb.add_camera(name="front", pos=[1.9, -0.9, 1.75], xyaxes=[0.43, 0.9, 0, -0.35, 0.17, 0.92], fovy=45)
    wb.add_camera(name="top", pos=[0.45, 0.0, 2.3], xyaxes=[0, -1, 0, 1, 0, 0], fovy=50)
    # looks along +y from the robot's right: the flip turns the box in this view's plane
    wb.add_camera(name="side", pos=[0.45, -1.55, TABLE_TOP + 0.45], xyaxes=[1, 0, 0, 0, 0.27, 0.96], fovy=45)

    for side in SIDES:
        hl = spec.body(f"{side}_wrist_roll_link")
        s = 1.0 if side == "right" else -1.0
        # palm: centre of the palm surface; tip_*: finger pads (set by the --check probe)
        hl.add_site(name=f"{side}_palm", pos=HAND_LINK_OFFSET + [0.0, s * 0.02, -0.075], size=[0.006, 0, 0],
                    rgba=[1, 0.3, 0.1, 1], group=4)

    for j in active_waist():
        _servo(spec, j, WAIST_KP, WAIST_KV)
    for side in SIDES:
        for j, kp, kv in zip(arm_joints(side), ARM_KP, ARM_KV):
            _servo(spec, j, kp, kv)
        for j in hand_joints(side):
            _servo(spec, j, FINGER_KP, FINGER_KV)

    if extra is not None:
        extra(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    info = _info(m)
    mujoco.mj_forward(m, d)
    return m, d, info


def _servo(spec, joint, kp, kv):
    j = spec.joint(joint)
    a = spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp, kv=kv, inheritrange=True)


def _info(m):
    q = lambda names: np.array([m.jnt_qposadr[m.joint(n).id] for n in names], dtype=int)
    v = lambda names: np.array([m.jnt_dofadr[m.joint(n).id] for n in names], dtype=int)
    a = lambda names: np.array([m.actuator(n).id for n in names], dtype=int)
    W = active_waist()
    info = dict(waist_q=q(W), waist_v=v(W), waist_act=a(W))
    for side in SIDES:
        info[f"{side}_arm_q"] = q(arm_joints(side))
        info[f"{side}_arm_v"] = v(arm_joints(side))
        info[f"{side}_arm_act"] = a(arm_joints(side))
        info[f"{side}_hand_q"] = q(hand_joints(side))
        info[f"{side}_hand_act"] = a(hand_joints(side))
        info[f"{side}_hand_body"] = m.body(f"{side}_wrist_roll_link").id
    return info


def hold(m, d):
    """Servo targets = current joint angles (so nothing moves when the sim starts)."""
    for i in range(m.nu):
        d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]


# ---------------------------------------------------------------- checks / tools
def render(m, d, path, cams=("front",), w=800, h=600):
    from PIL import Image
    r = mujoco.Renderer(m, h, w)
    imgs = []
    for c in cams:
        r.update_scene(d, camera=c)
        imgs.append(r.render())
    Image.fromarray(np.hstack(imgs)).save(path)
    r.close()


def check():
    m, d, info = build()
    print(f"model: nq {m.nq}  nu {m.nu}  nbody {m.nbody}  ngeom {m.ngeom}")
    print("joints:", [m.joint(i).name for i in range(m.njnt)][:20], "...")
    mujoco.mj_kinematics(m, d)
    print(f"pelvis mount z {mount_z():.3f}  lowest point {_min_z(m, d):+.4f}")
    for side in SIDES:
        print(side, "shoulder", d.xpos[m.body(f'{side}_shoulder_pitch_link').id].round(3),
              "palm", d.site_xpos[m.site(f'{side}_palm').id].round(3))
    # hold test: 2 s with servo targets = start pose
    hold(m, d)
    q0 = d.qpos.copy()
    for _ in range(1000):
        mujoco.mj_step(m, d)
    print(f"hold 2 s: max joint drift {np.abs(d.qpos - q0).max():.2e} rad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render")
    args = ap.parse_args()
    if args.check:
        check()
        return
    m, d, info = build()
    hold(m, d)
    if args.render:
        mujoco.mj_forward(m, d)
        render(m, d, args.render, cams=("front", "top"))
        return
    from mujoco import viewer
    viewer.launch(m, d)


if __name__ == "__main__":
    main()
