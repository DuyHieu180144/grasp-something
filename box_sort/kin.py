"""Hand shapes, tool frames and a two-arm + waist IK for STAR1 (box_sort/star1.py).

Hand shapes (12 joint angles, order star1.HAND):
  open   all straight
  pads   index, middle, ring slightly bent so their finger pads stick out past the palm (the palm surface
         lies 8 mm in front of straight finger pads); pinky almost straight (behind the pad plane: a
         curled pinky would poke into the face); thumb kept in the palm plane.
         Used to press 3 fingers flat on a box face (the "3-finger roll" flip).
  point  index straight, the other fingers and the thumb curled into a fist.  Used to poke a box corner
         with the index fingertip (the flip of boxes too small for 3 fingers).
  palm   whole hand open and spread: fingers bent just enough that their pads lie in the palm plane,
         thumb out to the side.  Used to press both open hands on the end faces of large boxes.
  rest   loosely curled.

Tool frames (rigid in the hand body while the hand keeps its shape):
  pads   origin = middle of the three finger pads, z = out of the pads (the palm normal), x = along the
         fingers.
  point  origin = index fingertip, z = along the index finger (out of the tip).
  flick  hand open; origin = midpoint of the index and middle fingertips, z = along those fingers.
  palm   origin = centre of the palm surface, z = out of the palm, x = along the fingers.

IK: damped least squares over the arm joints (left 7, right 7; + waist 3 only if star1.WAIST_LOCKED is off), each hand task is either a
full pose (6 rows) or a point + tool z direction (5 rows: roll about the tool z is free).  The waist (if
unlocked) is weighted so it only helps when the arms alone cannot reach well.
"""
from __future__ import annotations

import mujoco
import numpy as np

import star1

SHAPES = {
    #          th_bend th_r1 th_r2 ix_bend ix1  ix2  mid1 mid2 ring1 ring2 pk1  pk2
    "open":   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "pads":   [0.0, 0.0, 0.0, 0.0, 0.30, 0.25, 0.30, 0.25, 0.30, 0.25, 0.10, 0.10],
    "point":  [1.2, 0.6, 0.9, 0.0, 0.05, 0.05, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7],
    "palm":   [0.0, 0.0, 0.0, 0.12, 0.10, 0.06, 0.10, 0.06, 0.10, 0.06, 0.10, 0.06],
    "rest":   [0.3, 0.2, 0.2, 0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],
    # flick: index + middle almost straight (their tips touch), ring + pinky curled in (half fists: half
    # curled they still poked past the two tips), thumb out of the way along the palm
    "flick":  [0.3, 0.2, 0.2, 0.0, 0.15, 0.10, 0.15, 0.10, 1.3, 1.2, 1.3, 1.2],
}
TOOLS = ("pads", "point", "palm", "flick")
# palm surface centre in the hand body ({side}_wrist_roll_link) frame, before the side's sign on y
PALM_CENTRE = np.array([-0.003, 0.025, -0.04 - 0.065])
PAD_FINGERS = ("index_rota_link2", "mid_link2", "ring_link2")


def set_shape(m, d, side, shape):
    adr = [m.jnt_qposadr[m.joint(j).id] for j in star1.hand_joints(side)]
    d.qpos[adr] = SHAPES[shape]


def _palm_normal(side):
    return np.array([0.0, 1.0, 0.0]) if side == "right" else np.array([0.0, -1.0, 0.0])


def _verts_in_body(m, d, body, ref_body):
    """Mesh vertices of `body` expressed in the frame of `ref_body`."""
    Rr, pr = d.xmat[ref_body].reshape(3, 3), d.xpos[ref_body]
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        out.append((v - pr) @ Rr)
    return np.vstack(out)


def tool_frame(m, side, tool):
    """(pos, rot) of the tool frame in the hand body ({side}_wrist_roll_link), at the tool's shape."""
    d = mujoco.MjData(m)
    set_shape(m, d, side, tool)
    mujoco.mj_kinematics(m, d)
    hb = m.body(f"{side}_wrist_roll_link").id
    n = _palm_normal(side)
    along = np.array([0.0, 0.0, -1.0])
    if tool == "palm":
        # the contact plane is the hand's outermost plane along the palm normal (the spread thumb
        # sticks out ~1 cm past the palm surface): origin = palm centre moved onto that plane
        p = PALM_CENTRE * np.array([1.0, n[1], 1.0])
        top = max((_verts_in_body(m, d, b, hb) @ n).max() for b in range(m.nbody)
                  if m.body(b).name.startswith(f"{side}_hand") or b == hb)
        p = p + (top - p @ n) * n
        z, x = n, along
    elif tool == "pads":
        pts = []
        for f in PAD_FINGERS:
            v = _verts_in_body(m, d, m.body(f"{side}_hand_{f}").id, hb)
            pts.append(v[np.argmax(v @ n)])            # the most protruding point of each pad
        p = np.mean(pts, axis=0)
        z, x = n, along
    elif tool == "flick":
        # origin = midpoint of the index and middle fingertips, z = their mean finger direction
        tips, dirs = [], []
        for f0, f1 in (("index_rota_link1", "index_rota_link2"), ("mid_link1", "mid_link2")):
            v = _verts_in_body(m, d, m.body(f"{side}_hand_{f1}").id, hb)
            tip = v[np.argmax(v @ along)]
            base = (d.xpos[m.body(f"{side}_hand_{f0}").id] - d.xpos[hb]) @ d.xmat[hb].reshape(3, 3)
            tips.append(tip)
            dirs.append((tip - base) / np.linalg.norm(tip - base))
        p = np.mean(tips, axis=0)
        z = np.mean(dirs, axis=0)
        z /= np.linalg.norm(z)
        x = n - (n @ z) * z
        x /= np.linalg.norm(x)
    else:
        v = _verts_in_body(m, d, m.body(f"{side}_hand_index_rota_link2").id, hb)
        p = v[np.argmax(v @ along)]                     # index fingertip
        b = m.body(f"{side}_hand_index_rota_link2").id
        # finger direction: from the index base joint to the tip
        base = (d.xpos[m.body(f"{side}_hand_index_rota_link1").id] - d.xpos[hb]) @ d.xmat[hb].reshape(3, 3)
        z = p - base
        z /= np.linalg.norm(z)
        x = n - (n @ z) * z
        x /= np.linalg.norm(x)
        del b
    y = np.cross(z, x)
    return p, np.column_stack([x, y, z])


class Kin:
    """Kinematics-only copy of the robot for IK (its own MjData)."""

    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(m)
        names = star1.active_waist() + star1.arm_joints("left") + star1.arm_joints("right")
        self.jids = [m.joint(n).id for n in names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.jids])
        self.lo = m.jnt_range[self.jids, 0].copy()
        self.hi = m.jnt_range[self.jids, 1].copy()
        self.n = len(names)
        nw = N_WAIST
        self.side_cols = {"left": np.r_[0:nw, nw:nw + 7], "right": np.r_[0:nw, nw + 7:nw + 14]}
        self.hand_body = {s: m.body(f"{s}_wrist_roll_link").id for s in star1.SIDES}
        self.tools = {(s, t): tool_frame(m, s, t) for s in star1.SIDES for t in TOOLS}
        self.set_style()

    def set_style(self, waist=2.0, wrist=1.0, forearm=1.0, elbow_out=0.0):
        """How the IK shares a motion between joints: cost of moving the waist, the wrist (pitch + roll),
        the forearm twist (elbow yaw); elbow_out (rad) = shoulder roll of the preferred posture (elbows
        away from the body).  Higher cost = that joint moves less, the others more."""
        self.w = np.ones(self.n)
        nw = N_WAIST
        self.w[:nw] = waist
        for o in (nw, nw + 7):                       # arm blocks: shoulder p/r, arm yaw, elbow p, elbow yaw, wrist p/r
            self.w[o + 4] = forearm
            self.w[o + 5:o + 7] = wrist
        self.q_rest = rest_q()
        self.q_rest[N_WAIST + 1] += elbow_out
        self.q_rest[N_WAIST + 8] -= elbow_out

    # -- forward
    def set_q(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def tool_pose(self, side, tool):
        hb = self.hand_body[side]
        tp, tR = self.tools[(side, tool)]
        R = self.d.xmat[hb].reshape(3, 3)
        return self.d.xpos[hb] + R @ tp, R @ tR

    def _jac(self, side, point):
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, point, self.hand_body[side])
        return jp[:, self.vadr], jr[:, self.vadr]

    # -- inverse
    def solve(self, tasks, q0, iters=200, tol_p=0.003, tol_r=0.035, rest_gain=0.02):
        """tasks: {side: dict(tool=, pos=, rot= | zdir=)}.  rot: full 3x3 target; zdir: only the tool z.
        Returns (q, ok, err_p, err_r, margin): margin = smallest distance to a joint limit (rad)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        W = 1.0 / self.w
        lam = 1e-3
        ep = er = np.inf
        for it in range(iters):
            self.set_q(q)
            rows, errs = [], []
            ep, er = 0.0, 0.0
            for side, t in tasks.items():
                p, R = self.tool_pose(side, t["tool"])
                jp, jr = self._jac(side, p)
                e = t["pos"] - p
                ep = max(ep, np.linalg.norm(e))
                rows.append(jp)
                errs.append(e)
                if "rot" in t:
                    eR = _rot_err(t["rot"], R)
                    er = max(er, np.linalg.norm(eR))
                    rows.append(0.5 * jr)                 # 0.5 m per rad: balance angle and distance
                    errs.append(0.5 * eR)
                else:
                    z = R[:, 2]
                    zd = t["zdir"]
                    er = max(er, np.arccos(np.clip(z @ zd, -1, 1)))
                    rows.append(0.5 * (-_skew(z) @ jr))
                    errs.append(0.5 * (zd - z))
            if ep < tol_p and er < tol_r:
                break
            J = np.vstack(rows)
            e = np.concatenate(errs)
            # active set: a joint sitting on a limit and pushed further out is frozen for this step
            free = np.ones(self.n, bool)
            for _ in range(4):
                Wf = W * free
                JW = J * Wf
                A = JW @ J.T + lam * np.eye(len(e))
                dq = JW.T @ np.linalg.solve(A, e)
                # null space: drift towards the rest posture
                N = np.diag(free.astype(float)) - JW.T @ np.linalg.solve(A, J * free)
                # ... and away from joint limits (soft barrier inside LIMIT_ZONE of a limit)
                push = np.clip(LIMIT_ZONE - (q - self.lo), 0, None) - np.clip(LIMIT_ZONE - (self.hi - q), 0, None)
                dq += N @ ((rest_gain * (self.q_rest - q) + 0.3 * push) * free)
                out = free & (((q <= self.lo + 1e-6) & (dq < 0)) | ((q >= self.hi - 1e-6) & (dq > 0)))
                if not out.any():
                    break
                free &= ~out
            step = np.abs(dq).max()
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, self.lo, self.hi)
        self.set_q(q)
        margin = float(np.min(np.minimum(q - self.lo, self.hi - q)[N_WAIST:]))
        return q, (ep < tol_p and er < tol_r), ep, er, margin


LIMIT_ZONE = 0.15          # rad: the IK null space pushes joints away from a limit closer than this

# comfortable arm posture (forearms forward, hands in front of the belly), rad, order star1.ARM
REST_ARM = {
    "left": np.array([-0.5, 0.25, 0.0, -1.2, 0.0, 0.0, 0.0]),
    "right": np.array([-0.5, -0.25, 0.0, -1.2, 0.0, 0.0, 0.0]),
}


N_WAIST = len(star1.active_waist())     # 0 while star1.WAIST_LOCKED: IK over the two arms only


def rest_q():
    q = np.zeros(N_WAIST + 14)
    q[N_WAIST:N_WAIST + 7] = REST_ARM["left"]
    q[N_WAIST + 7:] = REST_ARM["right"]
    return q


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _rot_err(Rd, R):
    """Rotation vector (world) turning R into Rd."""
    E = Rd @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, E.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v
