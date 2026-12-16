"""Step 3 of the bank: simulate a checked plan for a transition i -> j and score it.

Scene: table (top at z = 0), the object (free body, mass / inertia from objects.load, convex
collision parts), the Inspire hand floating: a mocap body drags its base through a stiff weld
(as a robot wrist would), the hand bodies are gravity compensated, the 6 finger motors are torque
driven by a position law with a torque limit (grasp_opt: KP 4, limit 1 N m).
Friction (MuJoCo uses the larger of the two geoms): object 0.4 (wood: table contact), finger pads
0.7 (rubber on wood), palm 0.3.

One run (RUN_PHASES, ~11.5 s simulated):
  settle -> approach (straight, along the plan's free insertion direction for pose i, the last
  10 cm) -> close (each finger guarded: until it touches, then it pushes with the planned torque)
  -> squeeze (no finger closes past its table cap u_limit of the pick / place pose) -> lift -> spin (360 deg about the wrist axis = the hand z axis: the holding test) ->
  shake (2 Hz, one cycle up-down / along x / along y at the task accelerations 2.6 / 2.0 / 2.0
  m/s^2: what the arm planner will be allowed) ->
  turn (the object about its centre of mass to its orientation in pose j) -> carry (20 cm) ->
  lower (stops when the object touches the table) -> open -> retreat (straight back along pose
  j's free insertion direction) -> settle.
Noise (seed, None = nominal): object position +-3 mm and turn about the vertical +-3 deg, friction
x 0.7..1.0, mass x 1.0..1.2, hand placement +-1.5 mm / +-1.5 deg.  The seed fixes everything: the
same seed replays the same run (same MuJoCo version and model).

Score of a run (README 3b): 100 minus
  2 / mm and 1 / deg of slip of the object in the hand (squeeze -> before opening)
  2 / mm of slip of the contact points on the object (mean over fingers), 10 per finger that lost
  its contact on the way, 1 / mm the object was pushed while closing, 1 / mm and 2 / deg off the
  target when put down, 1 / mm the hand came closer than 10 mm to the table;
and 0 if the object was dropped, the hand came within SIM_TABLE_CLEAR of the table, the palm
touched the object, or the object does not end in pose j.
Score of a grasp for a transition: the mean over its runs with the worst third counted twice.
Ranking (rank_key): grasps held in the middle (centre of mass within CENTRED_FRAC x half the object
length of the squeeze line thumb -> fingers) that succeeded in every run come first; then by
rank_score = that score minus W_LEVER per mm the centre of mass is further than LEVER_FREE_MM
from the squeeze line.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import hand as H
from .candidates import APPROACH, table_dirs
from .objects import rest_rotation
from .torch_geom import FINGER_BODIES, FINGERS

DT = 0.002
KP = 4.0
TLIM = 1.0
SQUEEZE_RAMP = 0.2
MU_OBJ, MU_FINGER, MU_PALM = 0.4, 0.7, 0.3
LIFT = 0.15
# shake: one 2 Hz cycle up-down, then along x, then along y, each with the peak acceleration the
# bank promises to the arm planner (README 7: +-2.6 m/s^2 vertical, +-2.0 m/s^2 horizontal)
SHAKE_F = 2.0
SHAKE_ACC = (2.6, 2.0, 2.0)
CARRY = np.array([0.20, 0.0, 0.0])
APPROACH_LEN = 0.10
# a run FAILS if the hand comes within this of the table (practically touching it: the rule is 'the
# hand never touches the table'); closer than TABLE_SOFT (10 mm) only costs points.  Planning keeps
# 6 mm (candidates.TABLE_CLEAR) and caps the finger closing 8 mm above it.  (grasp_opt failed at
# 5 mm: with the +-3 mm object noise that rejected grasps that never touch the table.)
SIM_TABLE_CLEAR = 0.002
RUN_PHASES = [("settle", 0.1), ("approach", 0.8), ("close", 0.6), ("squeeze", 0.3), ("lift", 0.8),
              ("spin", 2.5), ("shake", 1.5), ("turn", 1.5), ("carry", 0.9), ("lower", 1.0), ("open", 0.4), ("retreat", 0.6),
              ("final", 0.6)]
ACT = {"thumb": 4, "index": 0, "middle": 1, "ring": 2, "pinky": 3}
APPROACH_PREF = ["chéo", "dọc cẳng tay", "thẳng lòng bàn tay", "ngang về phía ngón út", "ngang về phía ngón cái"]
# score
W_SLIP_MM, W_SLIP_DEG, W_CSLIP, W_LOST, W_PUSH, W_PLACE_MM, W_PLACE_DEG, W_TABLE = 2, 1, 2, 10, 1, 1, 2, 1
TABLE_SOFT = 0.010
FAIL_PLACE_DEG, FAIL_PLACE_MM, FAIL_SLIP_MM = 15.0, 30.0, 20.0

_T = {}
_t = 0.0
for _n, _d in RUN_PHASES:
    _T[_n] = (_t, _t + _d)
    _t += _d
T_END = _t


def _mj(t):
    t = min(max(t, 0.0), 1.0)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def _s(t, name):
    a, b = _T[name]
    return _mj((t - a) / (b - a))


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _slerp_R(R0, R1, s):
    """Rotation s of the way from R0 to R1 (about the fixed world axis of R1 R0^T)."""
    Rd = R1 @ R0.T
    ang = math.acos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return R0.copy()
    axis = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]])
    if np.linalg.norm(axis) < 1e-9:                            # 180 deg: axis from the symmetric part
        w, v = np.linalg.eigh((Rd + np.eye(3)) / 2)
        axis = v[:, -1]
    return _rot(axis, ang * s) @ R0


def _shake(tau):
    """Hand offset during the shake: x(tau) = A (1 - cos(2 pi f tau)) per 1/f-long cycle, zero speed at
    both ends, peak acceleration A (2 pi f)^2; cycles: up-down, x, y."""
    T1 = 1.0 / SHAKE_F
    k = int(tau // T1)
    if k > 2:
        return np.zeros(3)
    w = 2 * math.pi * SHAKE_F
    A = SHAKE_ACC[k] / w ** 2
    e = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]][k])
    return e * A * (1 - math.cos(w * (tau - k * T1)))


def run_score(r):
    """Score 0..100 of one run (module doc)."""
    if not r["success"]:
        return 0.0
    s = 100.0
    s -= W_SLIP_MM * r["slip_mm"] + W_SLIP_DEG * r["slip_deg"]
    s -= W_CSLIP * r["contact_slip_mm"] + W_LOST * r["fingers_lost"]
    s -= W_PUSH * r["push_mm"]
    s -= W_PLACE_MM * r["place_mm"] + W_PLACE_DEG * r["place_deg"]
    s -= W_TABLE * max(0.0, TABLE_SOFT * 1000 - r["table_clear_mm"])
    return float(max(0.0, s))


# ranking: the measured grasp score minus this per mm the centre of mass is off the squeeze line
# (thumb -> fingers) beyond LEVER_FREE (hold near the middle: smaller turning moments when the arm
# moves fast)
W_LEVER, LEVER_FREE_MM = 0.5, 10.0


# "held in the middle": the squeeze line passes within this fraction of the object's half length
# of the centre of mass.  Such grasps that succeeded in every run are ranked first.
CENTRED_FRAC = 0.25


def rank_score(score, lever_mm):
    return float(score - W_LEVER * max(0.0, (lever_mm or 0.0) - LEVER_FREE_MM))


def rank_key(res, half_len_mm, human=0.0):
    """Sort key of a simulated (grasp, transition): centred + every run successful first, then the
    rank score (measured score minus the off-centre term), then human-likeness."""
    centred = (res.get("lever_mm") or 0.0) <= CENTRED_FRAC * half_len_mm
    perfect = res["complete"] and is_perfect(res["success"], res["n_runs"])
    return (not (centred and perfect), -res["rank"], -human)


def is_perfect(success, n_runs):
    """Every run succeeded (screening, 9 runs); with many runs (validation) at most 5 % failed."""
    return success == n_runs if n_runs < 20 else success >= 0.95 * n_runs


def grasp_score(scores):
    """Mean with the worst third counted twice."""
    s = np.sort(np.asarray(scores, float))
    k = max(1, len(s) // 3)
    return float((s.sum() + s[:k].sum()) / (len(s) + k))


class Sim:
    def __init__(self, o, visual=False):
        self.o = o
        spec = mujoco.MjSpec()
        spec.option.timestep = DT
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
        w = spec.worldbody
        if visual:
            spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.93, 0.95, 0.98],
                             rgb2=[0.62, 0.70, 0.80], width=256, height=256)
            for p, dvec in (([0.4, -0.4, 1.2], [-0.4, 0.4, -1]), ([-0.4, 0.4, 1.2], [0.4, -0.4, -1])):
                w.add_light(pos=p, dir=dvec, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.55] * 3)
        tg = w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.6, 0.6, 0.02], pos=[0.1, 0, -0.02],
                        rgba=[0.72, 0.6, 0.46, 1])
        tg.friction = [MU_OBJ, 0.01, 0.001]
        ob = w.add_body(name="obj")
        ob.add_freejoint(name="obj_free")
        ob.explicitinertial = True
        ob.mass = float(o.mass)
        ob.ipos = o.com
        I = o.inertia
        ob.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
        import glob
        import os
        files = sorted(glob.glob(os.path.join(o.folder, "model_collision_*.obj"))) or [os.path.join(o.folder, "model.obj")]
        for i, f in enumerate(files):
            spec.add_mesh(name=f"obj_c{i}", file=f)
            g = ob.add_geom(name=f"obj_c{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_c{i}",
                            group=3, rgba=[0.8, 0.3, 0.3, 0.4])
            g.condim = 4
            g.friction = [MU_OBJ, 0.02, 0.001]
            g.solref = [0.004, 1.0]
            g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        spec.add_mesh(name="obj_vis", file=os.path.join(o.folder, "model.obj"))
        gv = ob.add_geom(name="obj_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj_vis", contype=0, conaffinity=0,
                         group=2, rgba=o.info.get("rgba", [0.8, 0.8, 0.85, 1.0]))
        gv.density = 0
        hs = H.hand_spec()
        root = hs.body("base")
        root.pos, root.quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]

        def mark(b):
            b.gravcomp = 1.0
            for c in b.bodies:
                mark(c)
        mark(root)
        w.add_frame().attach_body(root, "h_", "")
        w.add_body(name="target", mocap=True)
        eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="target", name2="h_base",
                               objtype=mujoco.mjtObj.mjOBJ_BODY)
        eq.solref = [0.004, 1.0]
        eq.solimp = [0.99, 0.999, 0.001, 0.5, 2.0]
        for j in H.DRIVEN:
            a = spec.add_actuator(name="h_" + j, target="h_" + j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.ctrlrange = [-TLIM, TLIM]
        m = spec.compile()
        self.m, self.d = m, mujoco.MjData(m)
        self.obj = m.body("obj").id
        self.obj_q = m.jnt_qposadr[m.joint("obj_free").id]
        self.base_q = m.jnt_qposadr[m.joint("h_floating_base").id]
        self.base = m.body("h_base").id
        self.mocap = m.body("target").mocapid[0]
        self.table = m.geom("table").id
        self.obj_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.obj and m.geom_contype[g]}
        self.hand_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith("h_")}
        self.hand_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.hand_bodies
                           and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.palm = m.body("h_hand_base_link").id
        self.fb = {f: {m.body("h_" + b).id for b in bl} for f, bl in FINGER_BODIES.items()}
        self.fb["thumb"].add(m.body("h_thumb_proximal_base").id)
        self.finger_geoms = [g for g in self.hand_geoms if any(m.geom_bodyid[g] in s for s in self.fb.values())]
        for g in self.hand_geoms:
            m.geom_friction[g, 0] = MU_FINGER if g in self.finger_geoms else MU_PALM
        self.act = np.array([m.actuator("h_" + j).id for j in H.DRIVEN])
        self.qadr = np.array([m.jnt_qposadr[m.joint("h_" + j).id] for j in H.DRIVEN])
        self.mass0 = m.body_mass[self.obj]
        self.inertia0 = m.body_inertia[self.obj].copy()
        self.fric0 = {g: m.geom_friction[g, 0] for g in list(self.obj_geoms) + self.hand_geoms}

    # ------------------------------------------------------------------------------ helpers
    def _contacts(self):
        """Per finger: contact points on the object (object frame); palm contact flag; object-table."""
        m, d = self.m, self.d
        xo, Ro = d.xpos[self.obj], d.xmat[self.obj].reshape(3, 3)
        pts = {f: [] for f in FINGERS}
        palm = table = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if (g1 == self.table and g2 in self.obj_geoms) or (g2 == self.table and g1 in self.obj_geoms):
                table = True
                continue
            if b1 == self.obj:
                hb = b2
            elif b2 == self.obj:
                hb = b1
            else:
                continue
            if hb == self.palm:
                palm = True
            for f, s in self.fb.items():
                if hb in s:
                    pts[f].append(Ro.T @ (c.pos - xo))
        return {f: np.mean(v, 0) for f, v in pts.items() if v}, palm, table

    def _table_clear(self):
        ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, g, self.table, 0.03, ft) for g in self.hand_geoms)

    def _com(self):
        """World position of the object's centre of mass (the body origin is wherever the mesh has it,
        e.g. the bottom of a can, so it moves up / down when the object is turned)."""
        return self.d.xpos[self.obj] + self.d.xmat[self.obj].reshape(3, 3) @ self.o.com

    def _hand_rel(self):
        """Object pose in the hand base frame (centre of mass, orientation)."""
        d = self.d
        xb, Rb = d.xpos[self.base], d.xmat[self.base].reshape(3, 3)
        return Rb.T @ (self._com() - xb), Rb.T @ d.xmat[self.obj].reshape(3, 3)

    def _pose_error_deg(self, Ro, down_j, k_pose):
        """How far the object's orientation is from resting in pose class k_pose (any symmetric copy)."""
        p = self.o.poses[k_pose]
        if p["free_axes"]:
            c = Ro @ p["free_axes"][0]
            return float(math.degrees(abs(math.asin(np.clip(c[2], -1, 1)))))
        best = 180.0
        for dd in table_dirs(self.o, k_pose):
            best = min(best, math.degrees(math.acos(np.clip((Ro @ dd) @ np.array([0, 0, -1.0]), -1, 1))))
        return float(best)

    # ------------------------------------------------------------------------------ one run
    def run(self, plan, i, j, seed=None, frame_cb=None, frame_every=0.02):
        """Simulate plan for transition i -> j (resting pose ids).  Returns the measurements + score."""
        o, m, d = self.o, self.m, self.d
        mujoco.mj_resetData(m, d)
        m.body_mass[self.obj] = self.mass0
        m.body_inertia[self.obj] = self.inertia0
        for g, f in self.fric0.items():
            m.geom_friction[g, 0] = f
        Rh, th_ = np.asarray(plan["R"]), np.asarray(plan["t"])
        pi_, pj_ = plan["poses"][str(i)] if str(i) in plan["poses"] else plan["poses"][i], \
            plan["poses"][str(j)] if str(j) in plan["poses"] else plan["poses"][j]
        tr = plan["transitions"][f"{i}>{j}"]
        down_i, down_j = np.asarray(pi_["down"]), np.asarray(pj_["down"])
        R0 = rest_rotation(down_i)
        dxy, dyaw = np.zeros(2), 0.0
        dpos_h, drot_h = np.zeros(3), np.eye(3)
        if seed is not None:
            rng = np.random.default_rng(seed)
            dxy = np.clip(rng.normal(0, 0.003, 2), -0.006, 0.006)
            dyaw = float(np.clip(rng.normal(0, math.radians(3)), -math.radians(6), math.radians(6)))
            fs, ms = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2)
            for g in self.fric0:
                m.geom_friction[g, 0] = self.fric0[g] * fs
            m.body_mass[self.obj] = self.mass0 * ms
            m.body_inertia[self.obj] = self.inertia0 * ms
            dpos_h = np.clip(rng.normal(0, 0.0015, 3), -0.003, 0.003)
            ax = rng.normal(size=3)
            drot_h = _rot(ax, float(np.clip(rng.normal(0, math.radians(1.5)), -math.radians(3), math.radians(3))))
        R0 = _rot([0, 0, 1.0], dyaw) @ R0
        p0 = np.array([dxy[0], dxy[1], -(o.hull_pts @ R0.T)[:, 2].min() + 0.0005])
        mujoco.mj_setConst(m, d)
        d.qpos[self.obj_q:self.obj_q + 7] = np.r_[p0, _quat(R0)]
        # target orientation in pose j: down_j along -z, the turn about the vertical as small as possible
        if i == j:
            R1 = R0.copy()
        else:
            Rj = rest_rotation(down_j)
            best = None
            for a in np.radians(np.arange(0, 360, 5)):
                Rc = _rot([0, 0, 1.0], a) @ Rj
                ang = math.acos(np.clip((np.trace(Rc @ R0.T) - 1) / 2, -1, 1))
                if best is None or ang < best[0]:
                    best = (ang, Rc)
            R1 = best[1]
        V = {n: np.asarray(v, float) / np.linalg.norm(v) for n, v in APPROACH.items()}
        ins_i = next(n for n in APPROACH_PREF if n in pi_["approach"])
        ins_j = next(n for n in APPROACH_PREF if n in pj_["approach"])
        Rg = drot_h @ R0 @ Rh
        G = R0 @ th_ + p0 + dpos_h
        v_in = Rg @ V[ins_i]
        P = G - v_in * APPROACH_LEN
        c0 = R0 @ o.com + p0                                       # com at the start
        c_lift = c0 + np.array([0, 0, LIFT])
        h_rest_j = float(((o.hull_pts - o.com) @ down_j).max())    # com height when resting in pose j
        h_off = Rg.T @ (G - c0)                                    # hand origin relative to the com, hand frame
        R_grasp_obj = R0.T @ Rg                                    # hand orientation in the object frame (noisy)
        u_pre = np.asarray(plan["u_pre"], float)
        u_c = np.asarray(plan["u_contact"], float)
        tau = np.asarray(tr["tau"], float)
        # fingers never close further than the table of the pick or the place pose allows (step 2)
        u_cap = np.minimum(np.asarray(pi_.get("u_limit", H.U_HI), float), np.asarray(pj_.get("u_limit", H.U_HI), float))
        active = list(plan["fingers"])
        d.qpos[self.base_q:self.base_q + 7] = np.r_[P, _quat(Rg)]
        d.qpos[self.qadr] = u_pre
        H.sync_coupled(m, d)
        d.mocap_pos[self.mocap], d.mocap_quat[self.mocap] = P, _quat(Rg)
        mujoco.mj_forward(m, d)
        touched = {f: None for f in active}
        q_touch = {}
        target, lim = u_pre.copy(), np.full(6, TLIM)
        z_stop = None
        res = dict(seed=seed, transition=f"{i}>{j}", approach=ins_i, retreat=ins_j, palm_touch=False,
                   table_clear_mm=1e9, push_mm=0.0)
        rel_sq, c_sq = None, None
        k_sq = int(round(_T["squeeze"][1] / DT))
        k_open = int(round(_T["open"][0] / DT))
        k_carry = int(round(_T["carry"][1] / DT))
        obj_start = self._com().copy()
        near = ("approach", "close", "squeeze", "lower", "open", "retreat", "final")
        nsteps = int(round(T_END / DT))
        every = max(1, int(round(frame_every / DT)))
        pos_hold, R_hold = G.copy(), Rg.copy()
        for k in range(nsteps + 1):
            t = k * DT
            # ---- hand (mocap) pose
            if t < _T["close"][0]:
                pos, Rw = P + (G - P) * _s(t, "approach"), Rg
            elif t < _T["lift"][0]:
                pos, Rw = G, Rg
            else:
                # planned object pose: lift, spin about the wrist axis, turn to pose j, carry, lower
                Ro_p = _slerp_R(R0, R1, _s(t, "turn"))
                Rw = Ro_p @ R_grasp_obj
                c = c_lift.copy() if t >= _T["lift"][1] else c0 + (c_lift - c0) * _s(t, "lift")
                c = c + CARRY * _s(t, "carry")
                pos = c + Rw @ h_off
                if _T["shake"][0] <= t < _T["shake"][1]:
                    pos = pos + _shake(t - _T["shake"][0])
                if _T["spin"][0] <= t <= _T["spin"][1]:
                    a = 2 * math.pi * _s(t, "spin")
                    Rs = _rot(Rg[:, 2], a)
                    Rw = Rs @ Rw                                    # about the wrist axis, through the wrist
                if t >= _T["lower"][0]:
                    # guarded: down until the object touches the table, then stay
                    dz = -(c_lift[2] - h_rest_j + 0.005) * _s(t, "lower")      # to resting height + 5 mm
                    if z_stop is None:
                        pos = pos + np.array([0, 0, dz])
                        _, _, on_table = self._contacts()
                        if on_table and t > _T["lower"][0] + 0.05:
                            z_stop = pos[2]
                    else:
                        pos = pos.copy()
                        pos[2] = z_stop
                if t >= _T["open"][0]:
                    if t < _T["retreat"][0]:
                        pos_hold, R_hold = pos.copy(), Rw.copy()
                    v_out = R_hold @ V[ins_j]
                    pos, Rw = pos_hold - v_out * APPROACH_LEN * _s(t, "retreat"), R_hold
            d.mocap_pos[self.mocap] = pos
            d.mocap_quat[self.mocap] = _quat(Rw)
            # ---- fingers
            if t < _T["open"][0]:
                if t >= _T["close"][0]:
                    cont, _, _ = self._contacts() if k % 2 == 0 else (None, None, None)
                    s = _s(t, "close")
                    for f in FINGERS:
                        jx = ACT[f]
                        if f not in active:
                            target[jx], lim[jx] = u_pre[jx], TLIM
                            continue
                        if touched[f] is None and cont is not None and f in cont:
                            touched[f], q_touch[f] = t, d.qpos[self.qadr[jx]]
                        if touched[f] is None:
                            if t <= _T["close"][1]:
                                target[jx] = min(u_cap[jx], u_pre[jx] + s * (u_c[jx] - u_pre[jx]))
                            else:
                                target[jx] = min(u_cap[jx], target[jx] + 0.5 * DT)
                            lim[jx] = TLIM
                        else:
                            target[jx] = min(u_cap[jx], q_touch[f] + 0.4)
                            lim[jx] = max(0.02, tau[jx] * min(1.0, (t - touched[f]) / SQUEEZE_RAMP))
                    target[5], lim[5] = u_pre[5], TLIM
            else:
                target, lim = u_pre.copy(), np.full(6, TLIM)
            d.ctrl[self.act] = np.clip(KP * (target - d.qpos[self.qadr]), -lim, lim)
            # ---- measurements
            if k % 5 == 0:
                cont, palm, _ = self._contacts()
                if palm:
                    res["palm_touch"] = True
                ph = next(n for n, (a, b) in _T.items() if a <= t < b + 1e-9)
                if ph in near and k % 10 == 0:
                    tc = self._table_clear() * 1000
                    res["table_clear_mm"] = min(res["table_clear_mm"], tc)
                    tcp = res.setdefault("table_clear_by_phase", {})
                    tcp[ph] = round(min(tcp.get(ph, 1e9), tc), 1)
                # first phase where the object has moved > FAIL_SLIP_MM in the hand (diagnosis)
                if rel_sq is not None and "slip_phase" not in res and k > k_sq:
                    if np.linalg.norm(self._hand_rel()[0] - rel_sq[0]) * 1000 > FAIL_SLIP_MM:
                        res["slip_phase"] = ph
            if k == k_sq:
                rel_sq = self._hand_rel()
                c_sq, _, _ = self._contacts()
                res["push_mm"] = float(np.linalg.norm(self._com() - obj_start) * 1000)
                res["fingers_touching"] = sorted(c_sq)
            if k == k_carry:
                res["carried_dz_mm"] = float((self._com()[2] - obj_start[2]) * 1000)
            if k == k_open and rel_sq is not None:
                rel = self._hand_rel()
                res["slip_mm"] = float(np.linalg.norm(rel[0] - rel_sq[0]) * 1000)
                res["slip_deg"] = float(math.degrees(math.acos(np.clip((np.trace(rel_sq[1].T @ rel[1]) - 1) / 2, -1, 1))))
                c_end, _, _ = self._contacts()
                common = [f for f in c_sq if f in c_end]
                res["contact_slip_mm"] = float(np.mean([np.linalg.norm(c_end[f] - c_sq[f]) for f in common]) * 1000) \
                    if common else 0.0
                res["fingers_lost"] = int(sum(1 for f in c_sq if f not in c_end))
            if frame_cb is not None and k % every == 0:
                frame_cb(d, t)
            mujoco.mj_step(m, d)
        # ---- final state
        xo, Ro = d.xpos[self.obj].copy(), d.xmat[self.obj].reshape(3, 3).copy()
        com_f = xo + Ro @ (o.com)
        target_c = c0 + CARRY
        res["place_mm"] = float(np.linalg.norm((com_f - target_c)[:2]) * 1000)
        res["place_deg"] = self._pose_error_deg(Ro, down_j, int(j))
        res["final_height_mm"] = float(com_f[2] * 1000)
        for k_ in ("slip_mm", "slip_deg", "contact_slip_mm", "fingers_lost", "carried_dz_mm"):
            res.setdefault(k_, 999.0 if k_ != "fingers_lost" else 5)
        lifted = res["carried_dz_mm"] > LIFT * 1000 - 30
        on_table = abs(com_f[2] - float(((o.hull_pts - o.com) @ down_j).max())) < 0.015
        res["dropped"] = bool(not lifted)
        why = None
        if res["dropped"]:
            why = "rơi khi nhấc / xoay / mang"
        elif res["table_clear_mm"] < SIM_TABLE_CLEAR * 1000:
            why = f"tay cách bàn < {SIM_TABLE_CLEAR * 1000:.0f} mm"
        elif res["palm_touch"]:
            why = "lòng bàn tay chạm vật"
        elif res["slip_mm"] > FAIL_SLIP_MM:
            why = "trượt trong tay"
        elif res["place_deg"] > FAIL_PLACE_DEG or not on_table:
            why = "không về đúng tư thế đặt"
        elif res["place_mm"] > FAIL_PLACE_MM:
            why = "đặt lệch xa"
        res["success"] = why is None
        res["why"] = why or ""
        res["score"] = run_score(res)
        return res
