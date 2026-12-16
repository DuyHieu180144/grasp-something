"""Which grasps of the bank can the H1-2 right arm actually reach?  (cuRobo IK, batched on the GPU)

    python robot_sim/reachability.py beer_can
    python robot_sim/reachability.py beer_can --table-z 0.95 --render out.png

The object rests on a table in front of the robot (top at --table-z, front edge TABLE_FRONT_X in
front of the pelvis) at a grid of places x turns.  For every grasp of the bank (main + reserve) whose
PICK pose is that resting pose:
  - its symmetric copies: symmetry rotations S of the object (about its centre of mass) with
    S d = down_i, d = the object's actual down, down_i = the down the grasp was checked with.  A copy
    keeps the grasp's relation to the object AND to the table.  Standing can: every turn about the
    axis (sampled); lying can: the grasp from the other end
  - the hand frame H in the world for each copy, given to cuRobo as ONE goal set (any copy will do)
  - IK of the tool frame rh_grasp: self-collision on, the hand in the open 'C' (the approach shape),
    once with the table as an obstacle and once without it (to tell "the table is in the way" from
    "the arm cannot get there")
The object itself is not an obstacle here: the hand at the grasp pose surrounds it (the bank already
checked hand vs object).  Only the grasp pose is tested; the approach path and the place pose are the
motion planner's job (next step).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "curobo_cfg"))
sys.path.insert(0, os.path.join(ROOT, "grasp_bank"))
import h1_2_inspire as HI  # noqa: E402
import make_config as MC  # noqa: E402
from core import objects as ob  # noqa: E402

TABLE_TOP_Z = 1.00                 # world [m] (robot feet at z = 0).  beer_can, all grasps x places reached:
                                   # 0.80 m 24%, 0.90 52%, 0.95 69%, 1.00 84%, 1.05 84%, 1.10 83%
TABLE_FRONT_X = 0.20               # table edge in front of the pelvis [m]
TABLE_DEPTH, TABLE_WIDTH, TABLE_Y = 0.80, 1.20, -0.15
PLACES_X = (0.30, 0.38, 0.46)      # object centre of mass, world [m]
PLACES_Y = (-0.40, -0.28, -0.16, -0.04)
PLACE_TURNS_DEG = tuple(range(0, 360, 45))   # turns of the object about the vertical [deg]
N_CONT = 24                        # samples of a free turn about a continuous symmetry axis
CHUNK = int(os.environ.get("IK_CHUNK", 32))   # IK problems per GPU batch (8 GB GPU: 32)


# ------------------------------------------------------------------------------------- scene
def table_box(top_z):
    """World centre and half sizes of the table."""
    return np.array([TABLE_FRONT_X + TABLE_DEPTH / 2, TABLE_Y, top_z / 2]), \
        np.array([TABLE_DEPTH / 2, TABLE_WIDTH / 2, top_z / 2])


def placement(o, i, x, y, turn_deg, top_z):
    """Object -> world (R, p) resting in pose i with its centre of mass above (x, y)."""
    down = np.asarray(o.poses[i]["down"], float)
    R = ob.rot([0, 0, 1.0], math.radians(turn_deg)) @ ob.rest_rotation(down)
    h = float(((o.hull_pts - o.com) @ down).max())          # com height above the table
    return R, np.array([x, y, top_z + h]) - R @ o.com


# ------------------------------------------------------------------------------------- copies
def symmetry_maps(o, d, down_i, tol_deg=3.0):
    """Symmetry rotations S (object frame, about the com) with S d = down_i."""
    sym, out = o.symmetry, []
    cmin = math.cos(math.radians(tol_deg))
    a = np.asarray(sym.continuous[0], float) if sym.continuous else None
    for g in sym.discrete_group():
        e = g @ d
        if a is None:
            if e @ down_i >= cmin:
                out.append(g)
            continue
        if abs(e @ a - down_i @ a) > math.sin(math.radians(tol_deg)):
            continue
        pe, pd = e - (e @ a) * a, down_i - (down_i @ a) * a
        if np.linalg.norm(pd) < 1e-3:                     # down along the axis: any turn about it
            out += [ob.rot(a, 2 * math.pi * k / N_CONT) @ g for k in range(N_CONT)]
        else:                                            # the one turn that brings e onto down_i
            ang = math.atan2(np.cross(pe, pd) @ a, pe @ pd)
            out.append(ob.rot(a, ang) @ g)
    uniq = []
    for S in out:
        if not any(np.abs(S - U).max() < 1e-6 for U in uniq):
            uniq.append(S)
    return uniq


def hand_targets(o, plan, i, R_w, p_w):
    """World poses (R, t) of the hand frame H for every valid symmetric copy of the grasp."""
    down_i = np.asarray(plan["poses"][str(i)]["down"], float)
    d = R_w.T @ np.array([0.0, 0.0, -1.0])
    Rh, th = np.asarray(plan["R"], float), np.asarray(plan["t"], float)
    out = []
    for S in symmetry_maps(o, d, down_i):
        Rc, tc = S.T @ Rh, S.T @ (th - o.com) + o.com    # the copy, in the object frame
        out.append((R_w @ Rc, R_w @ tc + p_w))
    return out


def quat_wxyz(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


# ------------------------------------------------------------------------------------- IK
class IK:
    def __init__(self, robot, scene, G, seeds=32):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        cfg = InverseKinematicsCfg.create(robot=robot, scene_model=scene, num_seeds=seeds, max_batch_size=CHUNK,
                                          max_goalset=G, self_collision_check=True, position_tolerance=0.003)
        self.ik, self.G = InverseKinematics(cfg), G

    def solve(self, P, Q, progress=None):
        """P (n, G, 3), Q (n, G, 4) in the pelvis frame -> success (n,), joints (n, 7), which goal of
        each set was reached (n,).  progress(fraction) is called after every GPU batch."""
        import torch
        from curobo.types import GoalToolPose, Pose
        n, ok, js, gi = len(P), [], [], []
        for s in range(0, n, CHUNK):
            idx = np.arange(s, min(s + CHUNK, n))
            pad = np.r_[idx, np.full(CHUNK - len(idx), idx[-1])]
            t = dict(device="cuda", dtype=torch.float32)
            goal = Pose(position=torch.tensor(P[pad].reshape(-1, 3), **t),
                        quaternion=torch.tensor(Q[pad].reshape(-1, 4), **t))
            r = self.ik.solve_goalset(GoalToolPose.from_poses({MC.TOOL: goal}, num_goalset=self.G))
            ok.append(r.success.reshape(CHUNK, -1)[:, 0].cpu().numpy()[:len(idx)])
            js.append(r.solution.reshape(CHUNK, -1, 7)[:, 0].cpu().numpy()[:len(idx)])
            gi.append(r.goalset_index.reshape(CHUNK, -1)[:, 0].cpu().numpy()[:len(idx)]
                      if r.goalset_index is not None else np.zeros(len(idx), int))
            if progress is not None:
                progress(min(1.0, (s + CHUNK) / n))
        return np.concatenate(ok).astype(bool), np.concatenate(js), np.concatenate(gi).astype(int)


def robot_table_clearance(pel, top_z):
    """Smallest distance [m] between the robot's spheres (arm hanging) and the table."""
    import torch
    from curobo.types import JointState
    kin = MC.load_kinematics()
    q = torch.tensor([[HI.HANG[j] for j in kin.joint_names]], device="cuda", dtype=torch.float32)
    sp = kin.compute_kinematics(JointState.from_position(q, joint_names=kin.joint_names)).robot_spheres
    sp = sp.reshape(-1, 4).cpu().numpy()
    sp = sp[sp[:, 3] > 0]
    c, h = table_box(top_z)
    c = c - pel
    q_ = np.abs(sp[:, :3] - c) - h
    dist = np.linalg.norm(np.maximum(q_, 0), axis=1) + np.minimum(q_.max(axis=1), 0) - sp[:, 3]
    return float(dist.min())


# ------------------------------------------------------------------------------------- run
def run(name, top_z=TABLE_TOP_Z, render=None):
    import yaml
    o = ob.load(name)
    with open(os.path.join(ROOT, "grasp_bank", "bank", o.name, "bank.json")) as f:
        B = json.load(f)
    m, d, _ = HI.build()
    pel = d.xpos[m.body("pelvis").id].copy()
    assert np.allclose(d.xmat[m.body("pelvis").id], np.eye(3).flatten()), "pelvis is not upright"
    c, h = table_box(top_z)
    scene = {"cuboid": {"table": {"dims": (2 * h).tolist(), "pose": (c - pel).tolist() + [1, 0, 0, 0]}}}
    with open(MC.OUT_YML) as f:
        robot = yaml.safe_load(f)

    # grasps by pick pose (main + reserve); which transitions each serves
    by_pose, serves = {}, {}
    for tr, lst in B["transitions"].items():
        for e in lst:
            by_pose.setdefault(int(tr.split(">")[0]), {})[e["grasp"]] = B["grasps"][e["grasp"]]
            serves.setdefault(e["grasp"], []).append(tr)
    for e in B["reserve"]:
        by_pose.setdefault(int(e["transition"].split(">")[0]), {})[e["grasp"]] = B["grasps"][e["grasp"]]
        serves.setdefault(e["grasp"], []).append(e["transition"] + " (dự bị)")

    probs = []                       # dict(pose, place, grasp, targets, R, p)
    for i in sorted(by_pose):
        for x in PLACES_X:
            for y in PLACES_Y:
                for a in PLACE_TURNS_DEG:
                    R_w, p_w = placement(o, i, x, y, a, top_z)
                    for gid, plan in by_pose[i].items():
                        tg = hand_targets(o, plan, i, R_w, p_w)
                        if tg:
                            probs.append(dict(pose=i, place=(x, y, a), grasp=gid, targets=tg, R=R_w, p=p_w))
    G = max(len(p["targets"]) for p in probs)
    n = len(probs)
    P, Q = np.zeros((n, G, 3)), np.zeros((n, G, 4))
    for k, pr in enumerate(probs):
        for gi in range(G):
            Rh, th = pr["targets"][gi % len(pr["targets"])]
            P[k, gi], Q[k, gi] = th - pel, quat_wxyz(Rh)
    clr = robot_table_clearance(pel, top_z)
    print(f"== {o.name}: bàn cao {top_z:.2f} m (mép trước cách hông {TABLE_FRONT_X:.2f} m); "
          f"{len(PLACES_X) * len(PLACES_Y) * len(PLACE_TURNS_DEG)} chỗ đặt vật × cách cầm = {n} bài IK, "
          f"mỗi bài tối đa {G} bản sao đối xứng")
    print(f"   thân robot (tay buông) cách bàn {clr * 1000:.0f} mm" + ("  <-- BÀN ĐÈ VÀO THÂN!" if clr < 0 else ""))
    ok_t, js, _ = IK(robot, scene, G).solve(P, Q)
    ok_f, _, _ = IK(robot, None, G).solve(P, Q)
    print(f"   với tới: {ok_t.sum()}/{n} có bàn, {ok_f.sum()}/{n} nếu bỏ bàn")
    for i in sorted(by_pose):
        nm = o.poses[i].get("name", str(i))
        ks_i = [k for k, p in enumerate(probs) if p["pose"] == i]
        print(f"\n   lấy lên từ tư thế {i} ({nm}): {len(by_pose[i])} cách cầm × "
              f"{len(ks_i) // max(1, len(by_pose[i]))} chỗ đặt")
        n_pl = len({probs[k]["place"] for k in ks_i})
        cov = {}
        for k in ks_i:
            cov[probs[k]["place"]] = cov.get(probs[k]["place"], False) or bool(ok_t[k])
        print(f"     vật đặt ở {n_pl} chỗ × hướng: {sum(cov.values())}/{n_pl} chỗ có ít nhất 1 cách cầm với tới")
        print("     cách cầm   phục vụ               với tới (có bàn / bỏ bàn)")
        for gid in by_pose[i]:
            ks = [k for k in ks_i if probs[k]["grasp"] == gid]
            print(f"     {gid:9s}  {', '.join(serves[gid]):20s}  {ok_t[ks].mean() * 100:4.0f}% / {ok_f[ks].mean() * 100:4.0f}%")
        print("     theo chỗ (số hướng vật có ít nhất 1 cách cầm với tới / số hướng thử); hàng = xa trước robot, "
              "cột = y (âm = bên phải):")
        print("            " + "  ".join(f"y={y:+.2f}" for y in PLACES_Y))
        for x in PLACES_X:
            row = []
            for y in PLACES_Y:
                c_ = [v for (px, py, _), v in cov.items() if px == x and py == y]
                row.append(f"{sum(c_):3d}/{len(c_):<3d}")
            print(f"     x={x:.2f}  " + "  ".join(row))
    if render:
        render_examples(o, probs, ok_t, js, top_z, render)
    return probs, ok_t, ok_f


def render_examples(o, probs, ok, js, top_z, path, n=6):
    """Some reached grasps (different grasps first): the robot at its IK solution, the object on the table."""
    import mujoco
    from core import render as rd
    c, h = table_box(top_z)
    picks, seen = [], set()
    poses = sorted({p["pose"] for p in probs})
    while len(picks) < n:                                # round robin over the pick poses, new grasps first
        before = len(picks)
        for i in poses:
            for k in np.nonzero(ok)[0]:
                if probs[k]["pose"] == i and (i, probs[k]["grasp"]) not in seen and len(picks) < n:
                    picks.append(k)
                    seen.add((i, probs[k]["grasp"]))
                    break
        if len(picks) == before:
            break
    if not picks:
        print("\n   không có cách cầm nào với tới: không vẽ ảnh")
        return
    tiles = []
    for k in picks:
        pr = probs[k]

        def extra(spec, pr=pr):
            w = spec.worldbody
            w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=c, size=h, rgba=[0.62, 0.52, 0.40, 1])
            spec.add_mesh(name="obj", file=os.path.join(o.folder, "model.obj"))
            b = w.add_body(name="obj", pos=pr["p"], quat=quat_wxyz(pr["R"]))
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj", rgba=o.info.get("rgba", [0.8, 0.8, 0.85, 1]),
                       contype=0, conaffinity=0)
        m, d, I = HI.build(extra=extra)
        d.qpos[I["arm_q"]] = js[k]
        d.qpos[I["hand_q"]] = [0, 0, 0, 0, 0, 1.3]
        HI.sync_coupled(m, d)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 480, 560)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = pr["p"] + pr["R"] @ o.com + [0, 0, 0.12]
        cam.distance, cam.azimuth, cam.elevation = 1.1, 215, -22
        r.update_scene(d, cam)
        x, y, a = pr["place"]
        tiles.append(rd.caption(r.render().copy(), [f"tư thế {pr['pose']} · cách cầm {pr['grasp']}",
                                                    f"vật ở x {x:.2f}  y {y:+.2f}, xoay {a:.0f}°"]))
        r.close()
    rd.sheet(tiles, 3, f"{o.name}: H1-2 với tới cách cầm (IK cuRobo, bàn {top_z:.2f} m)").save(path)
    print("\n   đã lưu", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--table-z", type=float, default=TABLE_TOP_Z)
    ap.add_argument("--render")
    a = ap.parse_args()
    run(a.object, a.table_z, a.render)


if __name__ == "__main__":
    main()
