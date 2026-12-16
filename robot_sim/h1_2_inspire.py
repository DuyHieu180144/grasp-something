"""Unitree H1-2 with the grasp planner's Inspire right hand, in MuJoCo.

    python robot_sim/h1_2_inspire.py              # viewer: both arms hanging; move the right arm / hand with the Control sliders
    python robot_sim/h1_2_inspire.py --ready      # viewer, right hand held in front of the body
    python robot_sim/h1_2_inspire.py --check      # joints, actuators, eye, hand-mount and hold checks (no window)
    python robot_sim/h1_2_inspire.py --render out.png

The model is built with MjSpec from Unitree's own files (assets/robots/humanoids/h1_2/h1_2.xml, not
edited):
  - The whole body is fixed upright.  The pelvis free joint and every joint except the 7 of the right
    arm and those of the right hand are removed, so the other links stay welded: standing straight
    (zero pose), left arm hanging down (LOCK_POSE), left hand open.  The feet rest on the floor.
  - Unitree's right Inspire hand is removed.  The grasp planner's hand (hands/inspire/
    inspire_hand_right.xml) is attached at the same hand base frame: right_wrist_yaw_link +
    (0.054, 0, 0), rpy (pi, 0, -pi/2), i.e. R_base_link_joint of h1_2.urdf.  Both hands have
    identical kinematics, so the hand base frame is the same.  Its names get the prefix "rh_".
  - Actuators:
      * 7 position servos on the right arm.  The arm bodies are gravity compensated, so the servo
        only has to hold against motion.  Forces are capped by Unitree's per-joint limits.
      * 6 position servos on the driven hand joints, with the same law as grasp_opt/scene.py
        (kp 2, |torque| <= 1 N m).  The other 6 finger joints follow through equality constraints.
  - Eye: site "eye" and camera "eye_cam" on torso_link.  The head has no joints, so this is a fixed
    point.  It sits at the depth camera under the brow of the head, estimated from the head mesh
    (h1_2.urdf has no camera link).  Later the photo's camera pose will be matched to this point.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
H1_2_XML = os.path.join(ROOT, "assets", "robots", "humanoids", "h1_2", "h1_2.xml")
sys.path.insert(0, os.path.join(ROOT, "hands"))
from hand_models import INSPIRE  # noqa: E402

RIGHT_ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
             "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
HAND_PREFIX = "rh_"
# driven hand joints, same order as grasp_opt/scene.ACTUATED (u = [index, middle, ring, pinky, thumb pitch, thumb yaw])
HAND_DRIVEN = ["index_proximal_joint", "middle_proximal_joint", "ring_proximal_joint",
               "pinky_proximal_joint", "thumb_proximal_pitch_joint", "thumb_proximal_yaw_joint"]
HAND_KP, HAND_TLIM = 2.0, 1.0                       # grasp_opt/scene.py KP, TLIM
# hand base frame on right_wrist_yaw_link (h1_2.urdf R_base_link_joint: xyz 0.054 0 0, rpy pi 0 -pi/2)
HAND_MOUNT_POS = [0.054, 0.0, 0.0]
HAND_MOUNT_QUAT = [0.0, 0.7071067811865476, -0.7071067811865476, 0.0]
# arm servos [N m / rad], [N m s / rad]: stiff enough to track a planned trajectory, damped (no overshoot)
ARM_KP = [150.0, 150.0, 100.0, 100.0, 40.0, 40.0, 40.0]
ARM_KV = [12.0, 12.0, 8.0, 8.0, 2.0, 2.0, 2.0]

# eye: in torso_link, = world (0.105, 0, 1.705) with the robot standing (torso origin 1.03 m up),
# the front of the depth camera under the head's brow
EYE_POS = [0.105, 0.0, 0.675]
EYE_PITCH_DEG = 35.0      # eye_cam looks forward and this much down (only a default view; the photo sets it later)

# NB Unitree's zero pose has the elbows bent 90 deg (forearms pointing forwards); elbow = +pi/2 hangs
# the forearm straight down.
# locked joints are welded at these angles (every other locked joint at 0): left arm hanging down,
# shoulder rolled out 0.1 rad so the hand clears the hip (at 0.07 the right hand still touches it)
LOCK_POSE = {"left_elbow_joint": math.pi / 2, "left_shoulder_roll_joint": 0.10}
# right arm start poses (rad): HANG (default) = hanging down like the left arm; READY = hand in front of the body
READY = {"right_shoulder_pitch_joint": -0.25, "right_shoulder_roll_joint": -0.1, "right_shoulder_yaw_joint": 0.0,
         "right_elbow_joint": 0.25, "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0,
         "right_wrist_yaw_joint": 0.0}
HANG = {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.10, "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": math.pi / 2, "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0}


def _eye_quat(pitch_deg):
    """Camera frame (x right, y up, looks along -z) looking along +x of the torso, pitched down."""
    p = math.radians(pitch_deg)
    look = np.array([math.cos(p), 0.0, -math.sin(p)])
    x = np.array([0.0, -1.0, 0.0])                 # image right = robot's right (-y)
    z = -look
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


def build(start=None, extra=None):
    """Return (model, data, info), the right arm at `start` ({joint: rad}, default HANG).
    info: joint / actuator ids and the eye site / camera ids.
    extra(spec): adds things to the scene (a table, objects ...) once the robot stands on the floor."""
    spec = mujoco.MjSpec.from_file(H1_2_XML)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10

    # Unitree's motors (all 51 joints) go: new servos are added below for the joints that stay
    for a in list(spec.actuators):
        spec.delete(a)

    # Unitree's right Inspire hand goes: its child bodies and the hand-base meshes fused into the wrist
    wy = spec.body("right_wrist_yaw_link")
    for g in list(wy.geoms):
        if g.meshname == "R_hand_base_link":
            spec.delete(g)
    for b in list(wy.bodies):
        if b.name.startswith("R_"):
            spec.delete(b)
    for msh in list(spec.meshes):
        if msh.name == "R_hand_base_link" or msh.name.endswith("_R"):
            spec.delete(msh)

    # the grasp planner's Inspire hand, at the same hand base frame
    hs = INSPIRE.spec("Right")
    for a in list(hs.actuators):
        hs.delete(a)
    hb = hs.body("hand_base_link")
    hb.pos = [0.0, 0.0, 0.0]
    hb.quat = [1.0, 0.0, 0.0, 0.0]
    wy.add_frame(pos=HAND_MOUNT_POS, quat=HAND_MOUNT_QUAT).attach_body(hb, HAND_PREFIX, "")

    # lock: only the right arm and the right hand keep their joints (the pelvis free joint goes too);
    # a locked hinge welds its body at LOCK_POSE (else 0): the body frame is turned about the joint axis
    keep = set(RIGHT_ARM)
    for b in list(spec.bodies):
        for j in list(b.joints):
            if j.name in keep or j.name.startswith(HAND_PREFIX):
                continue
            ang = LOCK_POSE.get(j.name, 0.0)
            if ang:
                assert j.type == mujoco.mjtJoint.mjJNT_HINGE and not np.any(j.pos), j.name
                qr, q = np.zeros(4), np.zeros(4)
                mujoco.mju_axisAngle2Quat(qr, np.asarray(j.axis, dtype=float), ang)
                mujoco.mju_mulQuat(q, np.asarray(b.quat, dtype=float), qr)
                b.quat = q
            spec.delete(j)

    # gravity compensation of the moving part (right arm + hand)
    def gravcomp(b):
        b.gravcomp = 1.0
        for c in b.bodies:
            gravcomp(c)
    gravcomp(spec.body("right_shoulder_pitch_link"))
    # MuJoCo skips parent-child contacts, but not when the parent is welded to the world: the
    # shoulder housing overlaps the torso mesh by ~7 mm at the joint, so exclude that pair explicitly
    ex = spec.add_exclude()
    ex.bodyname1, ex.bodyname2 = "torso_link", "right_shoulder_pitch_link"

    for j, kp, kv in zip(RIGHT_ARM, ARM_KP, ARM_KV):
        a = spec.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv, inheritrange=True)
    for j in HAND_DRIVEN:
        a = spec.add_actuator(name=HAND_PREFIX + j, target=HAND_PREFIX + j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=HAND_KP, inheritrange=True)
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-HAND_TLIM, HAND_TLIM]

    torso = spec.body("torso_link")
    torso.add_site(name="eye", pos=EYE_POS, size=[0.012, 0, 0], rgba=[1.0, 0.2, 0.1, 1.0], group=1)
    torso.add_camera(name="eye_cam", pos=EYE_POS, quat=_eye_quat(EYE_PITCH_DEG), fovy=60.0)

    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200

    # stand on the floor: lift / lower the welded body so its lowest point is at z = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    zmin = min(_geom_min_z(m, d, g) for g in range(m.ngeom)
               if m.geom_bodyid[g] != 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    spec.body("pelvis").pos = list(np.array(spec.body("pelvis").pos) - [0.0, 0.0, zmin])
    if extra is not None:
        extra(spec)
    m = spec.compile()
    d = mujoco.MjData(m)

    info = dict(
        arm_q=np.array([m.jnt_qposadr[m.joint(j).id] for j in RIGHT_ARM]),
        arm_act=np.array([m.actuator(j).id for j in RIGHT_ARM]),
        hand_q=np.array([m.jnt_qposadr[m.joint(HAND_PREFIX + j).id] for j in HAND_DRIVEN]),
        hand_act=np.array([m.actuator(HAND_PREFIX + j).id for j in HAND_DRIVEN]),
        eye_site=m.site("eye").id, eye_cam=m.camera("eye_cam").id,
        hand_base=m.body(HAND_PREFIX + "hand_base_link").id,
    )
    q = np.array([(start or HANG)[j] for j in RIGHT_ARM])
    d.qpos[info["arm_q"]] = q
    d.ctrl[info["arm_act"]] = q
    sync_coupled(m, d)
    mujoco.mj_forward(m, d)
    return m, d, info


def sync_coupled(m, d):
    """Put every coupled finger joint where its joint equality wants it (q1 = c0 + c1 q2 + ...), so a
    newly set hand pose does not first spring into place."""
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]:
            a1, a2 = m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]]
            c = m.eq_data[e, :5]
            q2 = d.qpos[a2]
            d.qpos[a1] = c[0] + c[1] * q2 + c[2] * q2 ** 2 + c[3] * q2 ** 3 + c[4] * q2 ** 4


def _geom_min_z(m, d, g):
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    return float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())


def check():
    m, d, I = build()
    print(f"bodies {m.nbody}, joints {m.njnt}, actuators {m.nu}, equality {m.neq}, mass {m.body_subtreemass[0]:.1f} kg")
    print("joints that move:", ", ".join(m.joint(j).name for j in range(m.njnt)))
    print("actuators:", ", ".join(m.actuator(a).name for a in range(m.nu)))
    lo = min(_geom_min_z(m, d, g) for g in range(m.ngeom)
             if m.geom_bodyid[g] != 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    hi = max(float(d.geom_xpos[g][2]) for g in range(m.ngeom) if m.geom_bodyid[g] != 0)
    print(f"lowest point z = {lo * 1000:.1f} mm (feet on the floor)")
    print(f"eye (world) = {np.round(d.site_xpos[I['eye_site']], 4)}  [m]")

    # hand mount: our hand vs Unitree's own right hand, same random arm angles, fingers open
    ref = mujoco.MjModel.from_xml_path(H1_2_XML)
    rd = mujoco.MjData(ref)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        q = np.array([rng.uniform(*m.jnt_range[m.joint(j).id]) for j in RIGHT_ARM])
        d.qpos[:] = 0
        d.qpos[I["arm_q"]] = q
        mujoco.mj_forward(m, d)
        rd.qpos[:] = 0
        rd.qpos[0:7] = [0, 0, 1.03, 1, 0, 0, 0]
        for j, v in zip(RIGHT_ARM, q):
            rd.qpos[ref.jnt_qposadr[ref.joint(j).id]] = v
        mujoco.mj_forward(ref, rd)
        lift = d.xpos[m.body("pelvis").id] - rd.xpos[ref.body("pelvis").id]
        for f in ("index", "middle", "ring", "pinky"):
            a = d.xpos[m.body(f"{HAND_PREFIX}{f}_proximal").id]
            b = rd.xpos[ref.body(f"R_{f}_proximal").id] + lift
            worst = max(worst, float(np.linalg.norm(a - b)))
        a = d.xpos[m.body(f"{HAND_PREFIX}thumb_proximal_base").id]
        b = rd.xpos[ref.body("R_thumb_proximal_base").id] + lift
        worst = max(worst, float(np.linalg.norm(a - b)))
    print(f"hand mount vs Unitree's right hand (finger bases, 5 random arm poses): max error {worst * 1000:.4f} mm")

    # hold: start pose (hanging), 3 s, nothing else moves
    m, d, I = build()
    q0 = d.qpos.copy()
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"hold 3 s at the start pose: max joint drift {np.abs(d.qpos - q0).max():.2e} rad")
    # step: arm to another pose, 2 s
    tgt = np.array([-0.9, -0.3, 0.3, 0.8, 0.5, 0.2, -0.4])
    d.ctrl[I["arm_act"]] = tgt
    d.ctrl[I["hand_act"]] = [1.0, 1.0, 1.0, 1.0, 0.4, 1.0]
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"arm step to a new pose: error after 2 s {np.abs(d.qpos[I['arm_q']] - tgt).max():.2e} rad; "
          f"fingers closed to {np.round(d.qpos[I['hand_q']], 2)}")
    contacts = sorted({(m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)
                       for c in d.contact[:d.ncon]})
    print("contacts at the end:", contacts if contacts else "none")


def render(path, m=None, d=None):
    from PIL import Image
    if m is None:
        m, d, _ = build()
    r = mujoco.Renderer(m, 900, 1200)
    tiles = []
    for az, el, dist, look in ((145, -15, 3.0, [0.1, 0, 0.95]), (200, -20, 1.3, [0.2, -0.1, 1.25])):
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = look
        r.update_scene(d, cam)
        tiles.append(r.render())
    r.update_scene(d, "eye_cam")
    tiles.append(r.render())
    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", default=None)
    ap.add_argument("--ready", action="store_true", help="start with the right hand in front of the body")
    a = ap.parse_args()
    if a.check:
        check()
        return
    start = READY if a.ready else HANG
    if a.render:
        render(a.render, *build(start)[:2])
        return
    import mujoco.viewer
    m, d, _ = build(start)
    mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    main()
