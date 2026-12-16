"""Step 2 of the bank: exact checks in MuJoCo, one candidate at a time (step 1's order).

For a candidate (hand pose R, t in the object frame, thumb yaw, the resting poses where step 1 found
it usable and its free insertion directions):
  1. open 'C' hand at the grasp pose (MuJoCo distances, the same geometry as the physics): not
     inside the object, the thumb clear of it, the palm >= PALM_CLEAR away (pinch-only grasps)
  2. close each finger ALONE (index..pinky by their curl, the thumb by its pitch) until it first
     touches: those first-touch points ARE the planned contacts (link, point, normal)
  3. grasp kind from the fingers that touch; thumb opposition and the 'thumb on the side' rules
     with the exact contacts
  4. table: the hand, open and while closing, >= TABLE_CLEAR above the table of every resting pose
     it is used in (hand hull vertices against the table plane)
  5. force LP (as grasp_opt.force_lp: one fixed set of squeeze torques for the whole task, friction
     pyramids, motor limits), per transition i -> j between usable poses.  Loads: gravity in pose
     i and in pose j with the task accelerations, the 360 deg turn about the wrist axis in both,
     and gravity turning from i to j on the way.  alpha = how many times every load could grow
  6. insertion: the directions free in step 1 re-checked with MuJoCo per pose (the hand in the open
     'C' at 0..10 cm before the grasp: off the object, >= TABLE_CLEAR above the table); the same
     path backwards is the retreat after putting the object down
Returns a plan dict (everything step 3 needs to simulate it) or a rejection reason.
"""
from __future__ import annotations

import glob
import math
import os

import mujoco
import numpy as np
import torch
from scipy.optimize import linprog

from . import hand as H
from . import human
from .candidates import APPROACH, TABLE_CLEAR, THUMB_END_MARGIN, THUMB_SIDE_MAX, squeeze_lever, table_dirs
from .objects import rot
from .torch_geom import F64, FINGER_BODIES, FINGERS, ObjectField, TorchHand

TOUCH = 0.0005            # a finger "touches" at this MuJoCo distance
STEP = 0.04               # closing sweep step [rad], then 8 bisections
HARD_PEN = 0.0015         # the open hand deeper than this in the object: rejected
THUMB_CLEAR = 0.002       # 'C' thumb (pitch open) at least this far from the object at the grasp pose
PALM_CLEAR = 0.002        # palm never closer than this (nominal gap 3 mm, 1 mm tolerance)
PATH_PEN = 0.0005         # the open hand may graze the object this much on the insertion path
PATH_L = (0.0, 0.01, 0.025, 0.045, 0.07, 0.10)
FINGER_TABLE_MARGIN = 0.002   # finger closing cap: TABLE_CLEAR + this above the table (see _finger_table_limits)
ACT = {"thumb": 4, "index": 0, "middle": 1, "ring": 2, "pinky": 3}
# force LP (grasp_opt values)
FINGER_MU = {"wood": 0.7}                 # rubber finger pad on the object material
MU_PLAN = 0.7                             # planning uses this fraction of the friction (margin)
TAU_LIM = 0.8                             # N m, finger motor torque used for planning (limit 1.0)
S_A = 1.5                                 # every load x this must be holdable
SQUEEZE_SAFETY = 3.0
DISTURB_V, DISTURB_H = 2.6, (2.0, 1.0)    # m/s^2 task accelerations, vertical and horizontal (README 7)
SPIN_STEPS = 8                            # the 360 deg turn about the wrist axis
PATH_STEPS = 6                            # gravity turning from pose i to pose j


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


class Checker:
    def __init__(self, o, cache_dir):
        self.o = o
        self.th = TorchHand()
        self.field = ObjectField([p[0] for p in o.parts], cache_dir=cache_dir)
        self.mu = FINGER_MU.get(o.info.get("material", ""), 0.7)
        self._build()
        self.hts = {}

    # -------------------------------------------------------------------------- MuJoCo model
    def _build(self):
        o = self.o
        spec = mujoco.MjSpec()
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        ob = spec.worldbody.add_body(name="obj")                     # static, object frame = world
        files = sorted(glob.glob(os.path.join(o.folder, "model_collision_*.obj"))) or [os.path.join(o.folder, "model.obj")]
        for i, f in enumerate(files):
            spec.add_mesh(name=f"obj_c{i}", file=f)
            ob.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_c{i}")
        tb = spec.worldbody.add_body(name="table", mocap=True, pos=[0, 0, -5.0])
        tb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.6, 0.6, 0.02])
        hs = H.hand_spec()
        root = hs.body("base")
        root.pos, root.quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        spec.worldbody.add_frame().attach_body(root, "h_", "")
        m = spec.compile()
        self.m, self.d = m, mujoco.MjData(m)
        self.obj = m.body("obj").id
        self.table_geom = m.geom("table").id
        self.table_mocap = m.body("table").mocapid[0]
        self.hand_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith("h_")}
        for g in range(m.ngeom):                         # report hand distances up to 12 mm
            if m.geom_bodyid[g] in self.hand_bodies:
                m.geom_margin[g] = 0.012
        self.free_q = m.jnt_qposadr[m.joint("h_floating_base").id]
        self.qadr = [m.jnt_qposadr[m.joint("h_" + j).id] for j in H.DRIVEN]
        self.fb = {f: {m.body("h_" + b).id for b in bl} for f, bl in FINGER_BODIES.items()}
        self.fb["thumb"].add(m.body("h_thumb_proximal_base").id)
        self.palm = m.body("h_hand_base_link").id

    def _pose(self, R, t, u):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
        self.d.qpos[self.free_q:self.free_q + 7] = np.r_[t, q]
        self.d.qpos[self.qadr] = u
        H.sync_coupled(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)

    def _set_table(self, down=None):
        """Table top on the plane where the object rests with `down` (object frame) into it."""
        if down is None:
            self.d.mocap_pos[self.table_mocap] = [0, 0, -5.0]
            return
        down = _unit(down)
        h = float(((self.o.hull_pts - self.o.com) @ down).max())
        Rt = np.column_stack([*_perp(-down), -down])            # z = up
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rt.flatten())
        self.d.mocap_pos[self.table_mocap] = self.o.com + down * (h + 0.02)
        self.d.mocap_quat[self.table_mocap] = q

    def _dists(self, bodies):
        """Smallest distance of the given hand bodies to the object / the table, and the closest
        object contact (body id, world point)."""
        d_obj, d_env, best = np.inf, np.inf, None
        m = self.m
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for hb, og, ob in ((b1, c.geom2, b2), (b2, c.geom1, b1)):
                if hb in bodies:
                    if ob == self.obj and c.dist < d_obj:
                        d_obj, best = c.dist, (int(hb), c.pos.copy())
                    elif og == self.table_geom:
                        d_env = min(d_env, c.dist)
        return d_obj, d_env, best

    # -------------------------------------------------------------------------- the check
    def sweep(self, f, R, t, u_base):
        """Close finger f alone from u_base until it first touches the object: dict(u_c, body,
        p_obj, p_link) or None."""
        j = ACT[f]
        u = np.array(u_base, dtype=np.float64)

        def at(v):
            u[j] = v
            self._pose(R, t, u)
            return self._dists(self.fb[f])
        lo, hi, hit = float(u_base[j]), None, None
        for v in np.arange(float(u_base[j]), H.U_HI[j] + 1e-9, STEP):
            do, _, best = at(v)
            if do <= TOUCH:
                hi, hit = v, best
                break
            lo = v
        if hi is None or hi == float(u_base[j]):
            return None
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            do, _, best = at(mid)
            if do <= TOUCH:
                hi, hit = mid, best
            else:
                lo = mid
        at(hi)
        b, pw = hit
        p_link = self.d.xmat[b].reshape(3, 3).T @ (pw - self.d.xpos[b])
        return dict(u_c=float(hi), body=self.m.body(b).name[2:], p_obj=pw.tolist(), p_link=p_link.tolist())

    def check(self, c):
        """c: dict(R, t, yaw, poses (K), pose_ok (K), pose_dir (K,3), approach (K,D), human)."""
        R, t = np.asarray(c["R"], float), np.asarray(c["t"], float)
        yaw = float(c["yaw"])
        u_pre = np.array([0, 0, 0, 0, 0, yaw], float)
        self._set_table(None)
        # 1. open 'C' hand
        self._pose(R, t, u_pre)
        do, _, _ = self._dists(self.hand_bodies)
        if do < -HARD_PEN:
            return None, "bàn tay mở cắm vào vật"
        if self._dists(self.fb["thumb"])[0] < THUMB_CLEAR:
            return None, "ngón cái (tay chữ C) chạm vật trước khi khép"
        palm_d = self._dists({self.palm})[0]
        if palm_d < PALM_CLEAR:
            return None, "lòng bàn tay chạm vật"
        # 2. closing sweeps
        sw = {f: self.sweep(f, R, t, u_pre) for f in FINGERS}
        fingers = [f for f in FINGERS if sw[f] is not None]
        if "thumb" not in fingers or len(fingers) < 2:
            return None, "ngón cái hoặc các ngón khác không chạm vật khi khép"
        u_c = u_pre.copy()
        for f in fingers:
            u_c[ACT[f]] = sw[f]["u_c"]
        # palm must stay off the object with the fingers closed on it (the object does not move)
        self._pose(R, t, u_c)
        if self._dists({self.palm})[0] < PALM_CLEAR:
            return None, "lòng bàn tay chạm vật khi khép"
        P = np.array([sw[f]["p_obj"] for f in fingers])
        _, nn = self.field.query(torch.tensor(P, dtype=F64))
        N = (nn / nn.norm(dim=-1, keepdim=True)).numpy()
        # 3. kind, opposition, thumb on the side
        touched = np.array([[f in fingers for f in FINGERS]])
        kind = int(human.kind_of(touched)[0])
        kt = fingers.index("thumb")
        kf = [k for k, f in enumerate(fingers) if f != "thumb"]
        opp = float(np.degrees(np.arccos(np.clip(N[kt] @ _unit(N[kf].mean(0)), -1, 1))))
        y = R[:, 1]
        with torch.no_grad():
            Pt = self.th.points(torch.tensor(t[None]), torch.tensor(R[None]), torch.tensor(u_c[None]))
        Pt_all = Pt[0].numpy()
        ty = Pt_all[self.th.thumb_end.numpy()] @ y
        oy = self.o.hull_pts @ y
        thumb_side = bool(abs(N[kt] @ y) <= THUMB_SIDE_MAX and ty.max() <= oy.max() + THUMB_END_MARGIN
                          and ty.min() >= oy.min() - THUMB_END_MARGIN)
        # 4. table clearance per usable pose: open, half way, closed
        with torch.no_grad():
            UU = torch.tensor(np.stack([u_pre, 0.5 * (u_pre + u_c), u_c]), dtype=F64)
            Ph = self.th.points(torch.tensor(t[None].repeat(3, 0)), torch.tensor(R[None].repeat(3, 0)), UU).numpy()
        rel = Ph.reshape(-1, 3) - self.o.com
        poses = {}
        V = np.array(list(APPROACH.values()))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        for j, k in enumerate(c["poses"]):
            if not c["pose_ok"][j]:
                continue
            down = np.asarray(c["pose_dir"][j], float)
            h = float(((self.o.hull_pts - self.o.com) @ down).max())
            clear = h - float((rel @ down).max())
            if clear < TABLE_CLEAR:
                continue
            # 6. insertion paths (MuJoCo), the directions step 1 found free
            self._set_table(down)
            free = []
            for di, name in enumerate(APPROACH):
                if not c["approach"][j][di]:
                    continue
                v = R @ V[di]
                ok = True
                for L in PATH_L:
                    self._pose(R, t - v * L, u_pre)
                    do, de, _ = self._dists(self.hand_bodies)
                    if do < -PATH_PEN or de < TABLE_CLEAR:
                        ok = False
                        break
                if ok:
                    free.append(name)
            self._set_table(None)
            if not free:
                continue
            up = -down
            poses[int(k)] = dict(down=down.tolist(), table_clear=clear, approach=free,
                                 u_limit=self._finger_table_limits(R, t, u_c, down).tolist(),
                                 roll=float(H.wrist_check(R, up)["roll"]))
        if not poses:
            return None, "không tư thế nằm yên nào: chạm bàn khi khép hoặc không đường vào"
        # 5. force LP per transition.  As in grasp_opt, the LP grades the grasp and gives the squeeze
        # torques; it rejects only contacts that cannot even squeeze the object in balance: it counts
        # one contact per finger (the first touch) while a squeezing finger often touches with both
        # links, so the simulation (step 3) decides the rest.
        J = self._jacobians(R, t, u_c, [sw[f]["body"] for f in fingers], [sw[f]["p_link"] for f in fingers])
        fm = sorted({ACT[f] for f in fingers})
        kw = dict(force_motors=fm, hold_motors=[5])
        mass, com = self.o.mass, self.o.com
        trans = {}
        for i in poses:
            for j in poses:
                di, dj = np.asarray(poses[i]["down"]), np.asarray(poses[j]["down"])
                full = self._loads(R, di, dj)
                static = self._loads(R, di, dj, spin=False, disturb=False)
                F = force_lp(P, N, J, com, mass, self.mu * MU_PLAN, full, **kw)
                if F["feasible"]:
                    grade = "chắc"
                else:
                    F = force_lp(P, N, J, com, mass, self.mu, full, tau_lim=1.0, s_a=1.0, **kw)
                    grade = "vừa đủ (không còn dư)" if F["feasible"] else None
                if grade is None:
                    F = force_lp(P, N, J, com, mass, self.mu, static, tau_lim=1.0, s_a=1.0, **kw)
                    grade = "chỉ giữ tĩnh (xoay / lắc có thể tuột)" if F["feasible"] else None
                if grade is None:
                    F = force_lp(P, N, J, com, 0.0, self.mu, [], tau_lim=1.0, s_a=1.0, **kw)   # squeeze balance only
                    if not F["feasible"]:
                        continue
                    grade = "chưa chắc theo tính toán (để mô phỏng quyết)"
                    F["tau"] = list(np.asarray(F["tau"]) * 0.8 / max(1e-6, max(F["tau"])))
                    F["alpha"] = 0.0
                a_static = force_lp(P, N, J, com, mass, self.mu * MU_PLAN, static, **kw)["alpha"]
                trans[f"{i}>{j}"] = dict(grade=grade, alpha=F["alpha"], alpha_static=a_static,
                                         tau=[float(np.clip(x, 0.0, 1.0)) for x in F["tau"]], N=F["N"])
        if not trans:
            return None, "lực: các điểm chạm không ép cân bằng được vật"
        contacts = [dict(finger=f, body=sw[f]["body"], p_obj=sw[f]["p_obj"], p_link=sw[f]["p_link"],
                         n=N[k].tolist()) for k, f in enumerate(fingers)]
        plan = dict(R=R.tolist(), t=t.tolist(), yaw=yaw, gap=float(c.get("gap", np.nan)), u_pre=u_pre.tolist(),
                    u_contact=u_c.tolist(), fingers=fingers, kind=kind, kind_name=human.KIND_NAMES[kind],
                    opp=opp, thumb_side=thumb_side, palm_dist=float(palm_d) if np.isfinite(palm_d) else None, contacts=contacts,
                    lever_mm=float(squeeze_lever(P[kt], P[kf].mean(0), self.o.com)[0] * 1000),
                    poses=poses, transitions=trans, human=float(c.get("human", 0.0)),
                    c_shape=bool(abs(yaw - 1.3) < 1e-6))
        return plan, "ok"

    def _finger_table_limits(self, R, t, u_c, down, step=0.05):
        """Per driven motor: the largest value it may close to (from u_c up to its limit) with that
        finger still >= TABLE_CLEAR + FINGER_TABLE_MARGIN above the table of the resting pose `down`.
        A squeezing finger keeps closing past the planned contact (the object sits a little
        differently, the pads give way); this cap keeps it off the table.  Generic: the hand's own
        geometry against the table plane.  Thumb yaw (motor 5) is never capped."""
        th = self.th
        h = float(((self.o.hull_pts - self.o.com) @ down).max())
        lim = H.U_HI.copy()
        masks = {0: th.finger["index"], 1: th.finger["middle"], 2: th.finger["ring"], 3: th.finger["pinky"],
                 4: th.finger["thumb"]}
        for j, msk in masks.items():
            vals = np.arange(u_c[j], H.U_HI[j] + 1e-9, step)
            if len(vals) == 0:
                continue
            U = np.repeat(u_c[None], len(vals), 0)
            U[:, j] = vals
            with torch.no_grad():
                P = self.th.points(torch.tensor(np.repeat(t[None], len(vals), 0)),
                                   torch.tensor(np.repeat(R[None], len(vals), 0)), torch.tensor(U))[:, msk].numpy()
            clear = h - ((P - self.o.com) @ down).max(1)
            bad = np.nonzero(clear < TABLE_CLEAR + FINGER_TABLE_MARGIN)[0]
            if len(bad):
                lim[j] = float(vals[max(bad[0] - 1, 0)])
        return lim

    def _jacobians(self, R, t, u, bodies, p_locals):
        """d(contact point)/d(u) (K,3,6), object frame (= world here)."""
        th = self.th
        tt, RR = torch.tensor(t, dtype=F64)[None], torch.tensor(R, dtype=F64)[None]
        bids = [th.m.body(b).id for b in bodies]
        pl = [torch.tensor(p, dtype=F64) for p in p_locals]

        def f(uu):
            Rb, xb = th.fk(tt, RR, uu[None])
            return torch.stack([xb[0, b] + Rb[0, b] @ p for b, p in zip(bids, pl)])
        return torch.autograd.functional.jacobian(f, torch.tensor(u, dtype=F64)).numpy()

    def _loads(self, R, down_i, down_j, spin=True, disturb=True):
        """Gravity minus acceleration (object frame) the grasp must resist in a transition i -> j:
        each end pose (with the task accelerations), the 360 deg turn about the wrist axis (hand z)
        in each, and gravity turning from down_i to down_j on the way."""
        g = 9.81
        out = []
        z = R[:, 2]
        for dn in ((down_i,) if np.abs(down_i - down_j).max() < 1e-6 else (down_i, down_j)):
            out.append(g * dn)
            if disturb:
                e1, e2 = _perp(dn)
                for a in (DISTURB_V, -DISTURB_V):
                    out.append((g + a) * dn)
                for hacc in DISTURB_H:
                    for e in (e1, -e1, e2, -e2):
                        out.append(g * dn + hacc * e)
            if spin:
                for k in range(1, SPIN_STEPS):
                    out.append(g * (rot(z, 2 * math.pi * k / SPIN_STEPS) @ dn))
        if np.abs(down_i - down_j).max() > 1e-6:
            ang = math.acos(np.clip(down_i @ down_j, -1, 1))
            axis = np.cross(down_i, down_j)
            if np.linalg.norm(axis) < 1e-9:
                axis = _perp(down_i)[0]
            for k in range(1, PATH_STEPS):
                out.append(g * (rot(axis, ang * k / PATH_STEPS) @ down_i))
        return out


def _perp(n):
    n = _unit(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = _unit(np.cross(n, a))
    return e1, np.cross(n, e1)


def force_lp(p, n_out, J, com, mass, mu, loads, tau_lim=TAU_LIM, s_a=S_A, L=8, mu_torsion=0.01,
             force_motors=(), hold_motors=(), tau_min=0.1, hold_lim=0.3, safety=SQUEEZE_SAFETY):
    """grasp_opt.demo_grasp.force_lp with the loads given directly: can these contacts hold the
    object with ONE fixed set of squeeze torques?  Friction pyramids (L edges, coefficient mu),
    torsion mu_torsion * N per contact; force_motors push with a constant torque in
    [tau_min, tau_lim], hold_motors (position controlled) may take up to hold_lim.
    loads: gravity minus the object's acceleration, object frame (m/s^2, ~9.81 along 'down' at rest).
    Returns dict(feasible (alpha >= s_a), alpha, tau (6), N (K))."""
    K = len(p)
    n_in = -np.asarray(n_out)
    E = np.zeros((K, L, 3))
    for k in range(K):
        a = np.array([0, 0, 1.0]) if abs(n_in[k][2]) < 0.9 else np.array([1.0, 0, 0])
        t1 = _unit(np.cross(n_in[k], a))
        t2 = np.cross(n_in[k], t1)
        for l_ in range(L):
            ph = 2 * np.pi * l_ / L
            E[k, l_] = n_in[k] + mu * (math.cos(ph) * t1 + math.sin(ph) * t2)
    KL = K * L
    NX = KL + 2 * K
    Ef = E.reshape(KL, 3).T
    Et = np.cross((np.asarray(p) - com)[:, None, :].repeat(L, 1), E).reshape(KL, 3).T
    T = np.einsum("kij,kli->jkl", J, E).reshape(6, KL)
    Nsum = np.kron(np.eye(K), np.ones((1, L)))
    moving = [j for j in range(6) if np.abs(J[:, :, j]).max() > 1e-9]
    FM = [j for j in force_motors if j in moving]
    HM = [j for j in hold_motors if j in moving and j not in FM]
    # each load is (gravity - acceleration) of the object, object frame: the contact forces must sum
    # to -mass * load (grasp_opt: mass * (acc - g))
    W = [np.zeros(3)] + [-mass * np.asarray(a) for a in loads]
    nL, nT = len(W), len(FM)

    def build(scaled, tau_fixed=None):
        ncol = nL * NX + nT + (1 if scaled else 0)
        Aeq, beq, Aub, bub = [], [], [], []
        for l_, w in enumerate(W):
            c0 = l_ * NX
            r = np.zeros((3, ncol))
            r[:, c0:c0 + KL] = Ef
            if scaled:
                r[:, -1] = -w
            Aeq.append(r)
            beq.append(np.zeros(3) if scaled else w)
            r = np.zeros((3, ncol))
            r[:, c0:c0 + KL] = Et
            r[:, c0 + KL:c0 + KL + K] = n_in.T
            r[:, c0 + KL + K:c0 + NX] = -n_in.T
            Aeq.append(r)
            beq.append(np.zeros(3))
            for i, j in enumerate(FM):
                r = np.zeros((1, ncol))
                r[0, c0:c0 + KL] = T[j]
                r[0, nL * NX + i] = -1.0
                Aeq.append(r)
                beq.append([0.0])
                if tau_fixed is not None:
                    r = np.zeros((1, ncol))
                    r[0, nL * NX + i] = 1.0
                    Aeq.append(r)
                    beq.append([tau_fixed[i]])
            for j in HM:
                r = np.zeros((1, ncol))
                r[0, c0:c0 + KL] = T[j]
                Aub += [r, -r]
                bub += [[hold_lim], [hold_lim]]
            for side in (0, 1):
                r = np.zeros((K, ncol))
                r[:, c0:c0 + KL] = -mu_torsion * Nsum
                r[:, c0 + KL + side * K:c0 + KL + (side + 1) * K] = np.eye(K)
                Aub.append(r)
                bub.append(np.zeros(K))
        bounds = [(0, None)] * (nL * NX) + [(tau_min, tau_lim)] * nT + ([(0, 50)] if scaled else [])
        return (np.vstack(Aeq), np.concatenate(beq), np.vstack(Aub) if Aub else None,
                np.concatenate(bub) if bub else None, bounds, ncol)

    Aeq, beq, Aub, bub, bounds, ncol = build(True)
    c = np.zeros(ncol)
    c[-1] = -1.0
    for l_ in range(nL):
        c[l_ * NX:l_ * NX + KL] = 1e-6
    ra = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if ra.status != 0 or nT == 0:
        return dict(feasible=False, N=[0.0] * K, tau=[0.0] * 6, alpha=0.0)
    alpha = float(ra.x[-1])
    t_a = ra.x[nL * NX:nL * NX + nT]
    t_s = np.clip(t_a * min(1.0, safety / max(alpha, 1e-9)), tau_min, tau_lim) if mass > 0 else t_a
    tau = np.zeros(6)
    tau[FM] = t_s
    Aeq, beq, Aub, bub, bounds, ncol = build(False, tau_fixed=t_s)
    c = np.zeros(ncol)
    for l_ in range(nL):
        c[l_ * NX:l_ * NX + KL] = 1.0
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    xs = r.x if r.status == 0 else ra.x[:-1]
    N_req = np.max([Nsum @ xs[l_ * NX:l_ * NX + KL] for l_ in range(nL)], axis=0)
    return dict(feasible=bool(alpha >= s_a - 1e-9), N=N_req.tolist(), tau=tau.tolist(), alpha=alpha)
