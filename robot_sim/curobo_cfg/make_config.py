"""cuRobo robot configuration for the H1-2 right arm with the grasp planner's Inspire hand.

    python robot_sim/curobo_cfg/make_config.py            # build: h1_2_grasp.urdf + h1_2_right_arm.yml
    python robot_sim/curobo_cfg/make_config.py --check    # only the checks (FK vs MuJoCo, self-collision)
    python robot_sim/curobo_cfg/make_config.py --post     # re-apply our YAML changes (no new sphere fit)

What is built (into robot_sim/curobo_cfg/):
  h1_2_grasp.urdf      Unitree's h1_2.urdf (assets/robots/humanoids/h1_2, not edited) with
                       - the right hand's coupled finger joints set to the couplings of the MJCF hand the
                         simulation uses (hands/inspire/inspire_hand_right.xml): thumb intermediate = 1.334 x
                         pitch, distal = 0.667 x pitch, finger intermediate = 1.06399 x proximal - 0.04545
                         (the URDF has 1.6 / 2.4 / 1 / 0)
                       - a fixed link "rh_grasp" on R_hand_base_link = the hand frame H of the grasp bank
                         (x palm normal, y thumb side, z fingers): bank poses are cuRobo tool poses as they are
  h1_2_right_arm.yml   cuRobo kinematics: collision spheres fitted to every link (cuRobo RobotBuilder,
                       MorphIt), self-collision ignore matrix, tool frame rh_grasp, base link pelvis
                       (fixed, as in the MuJoCo scene), and every joint LOCKED except the 7 of the right
                       arm, at the angles robot_sim/h1_2_inspire.py welds them (left arm hanging); the right
                       hand at the open 'C' (thumb yaw 1.3, everything else 0).  Paths in it are absolute:
                       rebuild after moving the repo.

Checks (--check, also run after a build):
  FK       tool frame and finger links, cuRobo vs MuJoCo (h1_2_inspire.build), 20 random arm poses
  self     self-collision (sphere pairs cuRobo checks) with the arm hanging, the hand open 'C' and
           relaxed: which link pairs overlap
"""
from __future__ import annotations

import argparse
import math
import os
import sys

os.environ.setdefault("TQDM_DISABLE", "1")    # cuRobo's builder prints a progress bar per sample
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC_URDF = os.path.join(ROOT, "assets", "robots", "humanoids", "h1_2", "h1_2.urdf")
ASSETS = os.path.dirname(SRC_URDF)
OUT_URDF = os.path.join(HERE, "h1_2_grasp.urdf")
OUT_YML = os.path.join(HERE, "h1_2_right_arm.yml")
sys.path.insert(0, os.path.dirname(HERE))
import h1_2_inspire as HI  # noqa: E402

TOOL = "rh_grasp"
# right-hand couplings of the MJCF hand (joint equalities there): joint -> (leader, multiplier, offset)
RIGHT_MIMIC = {
    "R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 1.334, 0.0),
    "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 0.667, 0.0),
    "R_index_intermediate_joint": ("R_index_proximal_joint", 1.06399, -0.04545),
    "R_middle_intermediate_joint": ("R_middle_proximal_joint", 1.06399, -0.04545),
    "R_ring_intermediate_joint": ("R_ring_proximal_joint", 1.06399, -0.04545),
    "R_pinky_intermediate_joint": ("R_pinky_proximal_joint", 1.06399, -0.04545),
}
# MJCF hand joint (robot_sim prefix rh_) <-> URDF right-hand joint
HAND_JOINTS = {"index_proximal_joint": "R_index_proximal_joint", "middle_proximal_joint": "R_middle_proximal_joint",
               "ring_proximal_joint": "R_ring_proximal_joint", "pinky_proximal_joint": "R_pinky_proximal_joint",
               "thumb_proximal_pitch_joint": "R_thumb_proximal_pitch_joint",
               "thumb_proximal_yaw_joint": "R_thumb_proximal_yaw_joint"}
# H frame in hand_base_link: in the MJCF hand, hand_base_link sits in "base" (= H) with this quaternion
Q_HB_IN_H = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))   # MJCF: 0 0 -0.7071 0.7071
OPEN_C = {"R_thumb_proximal_yaw_joint": 1.3}           # right hand while planning (others 0)


def quat_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_rpy(R):
    """URDF rpy (fixed axes x, y, z) of a rotation matrix."""
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return roll, pitch, yaw


def make_urdf():
    tree = ET.parse(SRC_URDF)
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    for name, (lead, mul, off) in RIGHT_MIMIC.items():
        m = joints[name].find("mimic")
        m.set("joint", lead)
        m.set("multiplier", repr(mul))
        m.set("offset", repr(off))
    # every coupled joint's limits cover what its leader can drive it to (cuRobo checks this)
    for j in joints.values():
        m = j.find("mimic")
        if m is None:
            continue
        lead = joints[m.get("joint")].find("limit")
        lim = j.find("limit")
        mul, off = float(m.get("multiplier", 1)), float(m.get("offset", 0))
        a, b = off + mul * float(lead.get("lower")), off + mul * float(lead.get("upper"))
        lim.set("lower", repr(round(min(a, b) - 1e-3, 6)))
        lim.set("upper", repr(round(max(a, b) + 1e-3, 6)))
        lim.set("velocity", repr(round(abs(mul) * float(lead.get("velocity", 1.0)) + 1e-3, 6)))
    # H relative to hand_base_link: R_hb_H = R(Q_HB_IN_H)^T
    R = quat_mat(Q_HB_IN_H).T
    rpy = " ".join(repr(round(a, 12)) for a in mat_rpy(R))
    link = ET.SubElement(root, "link", name=TOOL)
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "mass", value="0.001")
    ET.SubElement(inert, "inertia", ixx="1e-7", ixy="0", ixz="0", iyy="1e-7", iyz="0", izz="1e-7")
    jt = ET.SubElement(root, "joint", name=TOOL + "_joint", type="fixed")
    ET.SubElement(jt, "origin", xyz="0 0 0", rpy=rpy)
    ET.SubElement(jt, "parent", link="R_hand_base_link")
    ET.SubElement(jt, "child", link=TOOL)
    tree.write(OUT_URDF)
    return OUT_URDF


def lock_values():
    """Every actuated URDF joint except the right arm's 7, at the MuJoCo scene's welded angles."""
    tree = ET.parse(OUT_URDF)
    lock = {}
    for j in tree.getroot().findall("joint"):
        if j.get("type") in ("fixed",) or j.find("mimic") is not None:
            continue
        name = j.get("name")
        if name in HI.RIGHT_ARM:
            continue
        lock[name] = float(HI.LOCK_POSE.get(name, OPEN_C.get(name, 0.0)))
    return lock


PALM_PROTRUDE = 0.003     # palm spheres stick out of the MuJoCo palm shapes at most this much
ATTACH_SPHERES = 32       # sphere slots reserved for a grasped object (link "attached_object" on the tool)


def palm_spheres():
    """Spheres covering the palm the way MuJoCo collides it: the MJCF hand's hand_base_link
    primitives (1 cylinder + 7 boxes; frame = URDF R_hand_base_link).  cuRobo's fit of the URDF palm
    mesh used 8 spheres and left the box corners up to 16 mm outside.  Each box gets a grid of equal
    spheres in its mid-plane across the thinnest side, spaced so that the whole box is inside and
    the spheres stick out at most PALM_PROTRUDE; the cylinder the same over its disc."""
    import mujoco
    sys.path.insert(0, os.path.join(ROOT, "hands"))
    from hand_models import INSPIRE
    spec = INSPIRE.spec("Right")
    r = spec.body("base")
    r.pos, r.quat = [0, 0, 0], [1, 0, 0, 0]
    m = spec.compile()
    hb = m.body("hand_base_link").id
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != hb or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R, pos, size = R.reshape(3, 3), m.geom_pos[g], m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            h = np.asarray(size[:3], float)
            ax = int(np.argmin(h))
            a = h[ax]
            sp = math.sqrt(2 * ((a + PALM_PROTRUDE) ** 2 - a ** 2))
            rad = math.sqrt(a * a + sp * sp / 2)
            others = [i for i in range(3) if i != ax]
            grids = []
            for i in others:
                n = max(1, int(math.ceil(2 * h[i] / sp)))
                grids.append((np.arange(n) + 0.5) / n * 2 * h[i] - h[i])
            for u in grids[0]:
                for v in grids[1]:
                    c = np.zeros(3)
                    c[others[0]], c[others[1]] = u, v
                    out.append((pos + R @ c, rad))
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            rc, hh = float(size[0]), float(size[1])
            sp = math.sqrt(2 * ((hh + PALM_PROTRUDE) ** 2 - hh ** 2))
            rad = math.sqrt(hh * hh + sp * sp / 2)
            n = int(math.ceil(2 * rc / sp)) + 1
            for u in np.linspace(-rc, rc, n):
                for v in np.linspace(-rc, rc, n):
                    if math.hypot(u, v) <= rc + sp / 2:
                        out.append((pos + R @ np.array([u, v, 0.0]), rad))
    return [dict(center=[round(float(x), 6) for x in c], radius=round(float(rd), 6)) for c, rd in out]


def build(density):
    import yaml
    from curobo.robot_builder import RobotBuilder
    print("== cuRobo: dựng cấu hình robot từ", os.path.relpath(OUT_URDF, ROOT))
    b = RobotBuilder(urdf_path=OUT_URDF, asset_path=ASSETS, tool_frames=[TOOL])
    print("   phủ quả cầu va chạm (MorphIt) ...")
    b.fit_collision_spheres(sphere_density=density, compute_metrics=True)
    print(f"   {b.num_spheres} quả cầu trên {len(b.collision_link_names)} khâu")
    print("   bảng bỏ qua va chạm (lấy mẫu ngẫu nhiên) ...")
    b.compute_collision_matrix(prune_collisions=True, num_samples=2000, batch_size=2000)
    cfg = b.build()
    b.save(cfg, OUT_YML, include_cspace=False)
    with open(OUT_YML) as f:
        k = yaml.safe_load(f)["kinematics"]
    post_process(k)


def moving_links():
    """URDF links that the right arm's joints move: everything below right_shoulder_pitch_link."""
    children = {}
    for j in ET.parse(OUT_URDF).getroot().findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    out, todo = set(), ["right_shoulder_pitch_link"]
    while todo:
        n = todo.pop()
        out.add(n)
        todo += children.get(n, [])
    return out


def post_process(k):
    """Our changes on top of RobotBuilder's output (idempotent: --post re-applies them to the saved
    YAML without fitting the spheres again)."""
    import yaml
    k["base_link"] = "pelvis"
    k["tool_frames"] = [TOOL]
    n_old = len(k["collision_spheres"].get("R_hand_base_link", []))
    k["collision_spheres"]["R_hand_base_link"] = palm_spheres()
    print(f"   lòng bàn tay: {n_old} quả cầu → {len(k['collision_spheres']['R_hand_base_link'])} "
          f"quả cầu phủ đúng các khối va chạm của MuJoCo")
    # a grasped object: spheres fitted onto this link when it is attached (cuRobo attachment manager)
    k["extra_links"] = {"attached_object": dict(parent_link_name=TOOL, link_name="attached_object",
                                                joint_name="attach_joint", joint_type="FIXED",
                                                fixed_transform=[0, 0, 0, 1, 0, 0, 0])}
    k["extra_collision_spheres"] = {"attached_object": ATTACH_SPHERES}
    names = [n for n in k["collision_link_names"] if n != "attached_object"] + ["attached_object"]
    k["collision_link_names"] = names
    ign = {a: set(b) for a, b in (k.get("self_collision_ignore") or {}).items()}
    hand_links = [n for n in names if n.startswith("R_")] + ["right_wrist_yaw_link"]
    ign.setdefault("attached_object", set()).update(hand_links)
    # links no active joint moves never change their distance to each other: checking them only
    # finds the overlaps of the fitted spheres (e.g. left wrist vs left hip with the arm hanging),
    # which would make EVERY configuration count as in collision
    mov = moving_links() | {"attached_object"}
    static = [n for n in names if n not in mov]
    for a in static:
        ign.setdefault(a, set()).update(b for b in static if b != a)
    k["self_collision_ignore"] = {a: sorted(b) for a, b in ign.items()}
    print(f"   {len(static)} khâu đứng yên: bỏ qua va chạm giữa chúng với nhau")
    k["lock_joints"] = lock_values()
    k["cspace"] = dict(joint_names=list(HI.RIGHT_ARM),
                       default_joint_position=[float(HI.HANG[j]) for j in HI.RIGHT_ARM],
                       null_space_weight=[1.0] * 7, cspace_distance_weight=[1.0] * 7,
                       max_acceleration=10.0, max_jerk=500.0)
    with open(OUT_YML, "w") as f:
        yaml.safe_dump({"robot_cfg": {"kinematics": k}}, f, sort_keys=False)
    print("   đã lưu", os.path.relpath(OUT_YML, ROOT))


# -------------------------------------------------------------------------------------- checks
FINGER_LINKS = ["R_index_intermediate", "R_pinky_intermediate", "R_thumb_distal"]


def load_kinematics(lock_override=None, extra_tools=()):
    """Kinematics from the built YAML; lock_override replaces locked joint values (e.g. a closed
    hand), extra_tools adds frames whose poses FK should report."""
    import yaml
    from curobo.kinematics import Kinematics, KinematicsCfg
    with open(OUT_YML) as f:
        data = yaml.safe_load(f)["robot_cfg"]["kinematics"]
    if lock_override:
        data["lock_joints"] = {**data["lock_joints"], **lock_override}
    if extra_tools:
        data["tool_frames"] = list(data["tool_frames"]) + list(extra_tools)
    return Kinematics(KinematicsCfg.from_data_dict(data))


def check(n=20):
    """FK of cuRobo against the MuJoCo scene (robot_sim/h1_2_inspire.py), in the pelvis frame."""
    import mujoco
    import torch
    from curobo.types import JointState
    u_closed = {"R_index_proximal_joint": 0.9, "R_middle_proximal_joint": 1.0, "R_ring_proximal_joint": 1.1,
                "R_pinky_proximal_joint": 1.2, "R_thumb_proximal_pitch_joint": 0.4, "R_thumb_proximal_yaw_joint": 1.1}
    m, d, I = HI.build()
    pelvis, hb = m.body("pelvis").id, m.body("rh_hand_base_link").id
    R_H_hb = quat_mat(Q_HB_IN_H)
    rng = np.random.default_rng(0)
    lo = np.array([m.jnt_range[m.joint(j).id][0] for j in HI.RIGHT_ARM])
    hi = np.array([m.jnt_range[m.joint(j).id][1] for j in HI.RIGHT_ARM])
    Q = np.vstack([[HI.HANG[j] for j in HI.RIGHT_ARM], rng.uniform(lo, hi, (n - 1, 7))])
    for label, lock in (("tay mở chữ C", None), ("tay khép", u_closed)):
        kin = load_kinematics(lock, extra_tools=FINGER_LINKS)
        if lock is None:
            print(f"== kiểm tra FK: khớp chủ động {kin.joint_names}, khâu dụng cụ {kin.tool_frames[0]}, "
                  f"{kin.total_spheres} quả cầu va chạm")
        q_t = torch.zeros(n, kin.get_dof(), device="cuda", dtype=torch.float32)
        q_t[:, [kin.joint_names.index(j) for j in HI.RIGHT_ARM]] = torch.tensor(Q, device="cuda", dtype=torch.float32)
        st = kin.compute_kinematics(JointState.from_position(q_t, joint_names=kin.joint_names))
        hand_u = [0, 0, 0, 0, 0, 1.3] if lock is None else [u_closed[HAND_JOINTS[j]] for j in HI.HAND_DRIVEN]
        perr, aerr, ferr = [], [], []
        for k in range(n):
            d.qpos[I["arm_q"]] = Q[k]
            d.qpos[I["hand_q"]] = hand_u
            HI.sync_coupled(m, d)
            mujoco.mj_forward(m, d)
            Rp, xp = d.xmat[pelvis].reshape(3, 3), d.xpos[pelvis]
            tp = st.tool_poses.get_link_pose(TOOL)
            p_c = tp.position.reshape(n, 3)[k].cpu().numpy()
            R_c = quat_mat(tp.quaternion.reshape(n, 4)[k].cpu().numpy())
            R_m = Rp.T @ d.xmat[hb].reshape(3, 3) @ R_H_hb.T
            perr.append(np.linalg.norm(Rp.T @ (d.xpos[hb] - xp) - p_c) * 1000)
            aerr.append(math.degrees(math.acos(np.clip((np.trace(R_m.T @ R_c) - 1) / 2, -1, 1))))
            for ln in FINGER_LINKS:
                fp = st.tool_poses.get_link_pose(ln).position.reshape(n, 3)[k].cpu().numpy()
                fm = Rp.T @ (d.xpos[m.body("rh_" + ln[2:]).id] - xp)
                ferr.append(np.linalg.norm(fp - fm) * 1000)
        print(f"   {label}, {n} tư thế tay: khung tay H lệch tối đa {max(perr):.4f} mm / {max(aerr):.4f}°, "
              f"đốt ngón lệch tối đa {max(ferr):.4f} mm")


def self_collisions(kin, q):
    """{(link a, link b): deepest overlap [m]} of the sphere pairs cuRobo checks, at joints q (7,)."""
    import torch
    from curobo.types import JointState
    sc, kc = kin.get_self_collision_config(), kin.config.kinematics_config
    i2l = {v: n for n, v in kc.link_name_to_idx_map.items()}
    lmap = kc.link_sphere_idx_map.cpu().numpy()
    qt = torch.tensor([q], device="cuda", dtype=torch.float32)
    sp = kin.compute_kinematics(JointState.from_position(qt, joint_names=kin.joint_names)).robot_spheres
    sp = sp.reshape(-1, 4).cpu().numpy()
    pr = sc.collision_pairs.cpu().numpy()
    pad = sc.sphere_padding.cpu().numpy() if sc.sphere_padding is not None else np.zeros(len(sp))
    ok = (sp[pr[:, 0], 3] > 0) & (sp[pr[:, 1], 3] > 0)
    pr = pr[ok]
    dd = np.linalg.norm(sp[pr[:, 0], :3] - sp[pr[:, 1], :3], axis=1) - sp[pr[:, 0], 3] - sp[pr[:, 1], 3] \
        - pad[pr[:, 0]] - pad[pr[:, 1]]
    out = {}
    for k in np.nonzero(dd < 0)[0]:
        key = tuple(sorted((i2l[lmap[pr[k, 0]]], i2l[lmap[pr[k, 1]]])))
        out[key] = max(out.get(key, 0.0), float(-dd[k]))
    return out


def check_self():
    relaxed = {"R_thumb_proximal_yaw_joint": 0.0}
    q = [float(HI.HANG[j]) for j in HI.RIGHT_ARM]
    print("== tự va chạm (theo quả cầu) khi tay phải buông:")
    for label, lock in (("tay mở chữ C", None), ("tay thả lỏng (ngón cái yaw 0)", relaxed)):
        col = self_collisions(load_kinematics(lock), q)
        txt = ", ".join(f"{a} × {b} {v * 1000:.0f} mm" for (a, b), v in sorted(col.items(), key=lambda x: -x[1]))
        print(f"   {label}: " + (txt or "không chạm"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only run the checks on the existing build")
    ap.add_argument("--post", action="store_true",
                    help="re-apply our changes to the existing YAML (no new sphere fit), then check")
    ap.add_argument("--density", type=float, default=1.0, help="sphere density (cuRobo RobotBuilder)")
    a = ap.parse_args()
    if a.post:
        import yaml
        with open(OUT_YML) as f:
            post_process(yaml.safe_load(f)["robot_cfg"]["kinematics"])
    elif not a.check:
        make_urdf()
        build(a.density)
    check()
    check_self()


if __name__ == "__main__":
    main()
