"""Grasp planning building blocks for the Inspire hand: from a wrist pose to a checked plan.

Pipeline used by run_demo_grasp.py (one candidate = one wrist pose):
  candidates   sample_wrist_poses() builds a grid of wrist poses around the object and prescreen()
               rejects the hopeless ones in a single batched torch pass.  (DemoCost /
               optimize_demo() can also produce candidates by gradient descent; this is the
               dex-retargeting style optimiser and is kept as an optional source.)
  block 3      Evaluator.evaluate(): the thumb is placed (turned in by yaw until it touches, or set
               opposite and closed by pitch), then sweep_close() closes every finger ALONE in MuJoCo
               until it touches.  Those first-touch points ARE the planned contacts, computed with
               the same collision geometry as the physics.  in_region() checks they are on the
               allowed part of the object; choose_preshape() picks the finger opening for the approach.
  block 2      force_lp(): can the fingers hold the object (gravity + task accelerations, friction
               cones, finger motor limits)?  Gives the force per contact, the squeeze torque per
               motor and a safety factor alpha.
  block 4      plan_approach() + verify_approach(): a free segment then a straight insertion,
               candidates in a cone of directions, swept clearance (torch SDF), checked in MuJoCo.
  block 5      (run_demo_grasp.py) every plan is simulated with noise and the most robust one wins.

Frames: W world, O object body frame (all object points are stored in O so they move with the
object), H hand base frame (= dex-retargeting frame: x palm normal, y thumb side, z fingers).
Actuated vector u (6): [index, middle, ring, pinky, thumb pitch, thumb yaw] (scene.ACTUATED);
the 6 coupled joints follow the MJCF equalities.
"""
from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

import scene
from grasp_optimizer import TorchHand, rotvec_to_mat

NAMES = ["palm", "thumb", "index", "middle", "ring", "pinky"]
LINK = {"palm": "hand_base_link", "thumb": "thumb_distal", "index": "index_intermediate",
        "middle": "middle_intermediate", "ring": "ring_intermediate", "pinky": "pinky_intermediate"}
NAME_OF_LINK = {v: k for k, v in LINK.items()}
ACT_OF = scene.FINGER_ACT                 # finger -> actuated variable that closes it
PALM_C = np.array([0.0196, 0.0, 0.09])    # palm surface centre in the hand base frame

# the hand never comes closer than this to the table: grasp pose, closing sweep and approach path
# (hard rule; the simulation then requires scene.SIM_TABLE_CLEAR = 5 mm over the whole task, the
# extra millimetre is room for the object slipping a little in the hand before it is put down)
TABLE_CLEAR = 0.006
# deeper than this into the object (MuJoCo distance) = complete failure, rejected; anything milder
# is only flagged (plan["warnings"]) and left to the simulation
HARD_PEN = 0.0015

# Right hand, as an arm would hold it: the forearm (wrist -> elbow = -hand z) may point right,
# forwards, backwards or up, never to the left (+x = right, towards B) nor down into the table, and
# the palm is never turned up.  The approach path follows the same rule (approach_dirs()).
LEFT_MAX = 0.25        # largest x component towards the left (-x) of the forearm / approach direction
ELBOW_DOWN_MAX = 0.3   # largest downward z component of the forearm direction
PALM_UP_MAX = 0.35     # largest world z of the palm normal (hand x)


def wrist_ok(R):
    """Right-hand rule above for one rotation (3,3) or a stack (N,3,3)."""
    R = np.asarray(R)
    f = -R[..., :, 2]
    return (f[..., 0] >= -LEFT_MAX) & (f[..., 2] >= -ELBOW_DOWN_MAX) & (R[..., 2, 0] <= PALM_UP_MAX)


# Grasp kinds by size, from the Inspire's own dimensions (measure_hand.py):
#   wrap  = palm + thumb + index (+ more fingers): the object is held against the palm
#   pinch = fingertips only, no palm
# A cylinder pressed against the palm is wrapped (thumb opposed, fingers close on it with travel to
# spare) for diameters WRAP_D_MIN..WRAP_D_MAX (the fingers reach past its centre up to ~55 mm; from
# ~80 mm the opposed thumb would be inside it); index + middle side by side need WRAP_L_MIN along it.
# Smaller objects (or thinner than WRAP_D_MIN) are pinched.
WRAP_D_MIN, WRAP_D_MAX = 0.020, 0.075
WRAP_L_MIN = 0.035
# Pinch limits (measure_hand.py): the thumb and index tip pads still face each other up to ~110 mm
# apart -> objects up to PINCH_D_MAX wide; at the 0.8 N m motor limit the thumb tip squeezes with
# at most PINCH_FORCE_MAX (the thumb pitch motor moves its tip ~175 mm per rad).
PINCH_D_MAX = 0.100
PINCH_FORCE_MAX = 4.5
# Heaviest object pinched when it could also be wrapped (heavier -> wrap).  Set by hand: the force
# estimate above (2 contacts x planning friction x PINCH_FORCE_MAX / 3 x weight) gives only ~0.19
# kg, but 0.2 kg cups held 9/9 in the simulation (360 deg turn included), so the estimate is too
# cautious; the simulation decides in the end anyway.
PINCH_MASS_MAX = 0.4


def pinch_mass_max():
    return PINCH_MASS_MAX

# Thumb opposite the other fingers (like a toy figure's 'C' hand): the squeeze forces then cancel
# along the contact normals instead of leaning on friction, which keeps the object from being
# squeezed out of the hand when it is turned.  Grasps with the thumb's contact normal at least this
# far from the other fingers' mean normal count as "opposed" and are always preferred.
OPPOSED_MIN_DEG = 150.0
F64 = torch.float64


def quat2mat(q):
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def _unit(v):
    """v / |v| (safe for zero vectors)."""
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


# ============================================================================ hand geometry
class HullHand(TorchHand):
    """TorchHand whose surface points are taken from the CONVEX HULLS of the collision meshes (what
    MuJoCo actually collides), each with its outward normal.  Pads = points whose normal faces
    the grasp side of the link."""

    def _sample_points(self, n, seed):
        """Surface points + outward normals of every collision geom, in its body frame.

        Mesh geoms: vertices of the convex hull (MuJoCo collides the hull, not the raw mesh), normal
        = mean of the adjacent hull faces.  Boxes: a 5x5 grid on each face.  Cylinders: 3 rings.
        Each body is reduced to `n` points (2n for the palm block) by farthest point sampling.
        Sets body_pts / body_nrm / body_slice (index range of each body in the flat arrays) and the
        flat pt_body, pt_local, pt_nrm used by the batched cost functions."""
        m = self.m
        rng = np.random.default_rng(seed)
        per = {}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = int(m.geom_bodyid[g])
            Rg, pg = quat2mat(m.geom_quat[g]), m.geom_pos[g]
            typ, sz = m.geom_type[g], m.geom_size[g]
            if typ == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
                h = ConvexHull(V)
                Nv = np.zeros_like(V)
                for f, eq in zip(h.simplices, h.equations):
                    Nv[f] += eq[:3]
                P, N = V[h.vertices], Nv[h.vertices]
            elif typ == mujoco.mjtGeom.mjGEOM_BOX:
                P, N = [], []
                g1 = np.linspace(-1, 1, 5)
                for ax in range(3):
                    o = [i for i in range(3) if i != ax]
                    for sgn in (-1.0, 1.0):
                        for a in g1:
                            for c in g1:
                                v = np.zeros(3)
                                v[ax], v[o[0]], v[o[1]] = sgn, a, c
                                P.append(v * sz)
                                nn = np.zeros(3)
                                nn[ax] = sgn
                                N.append(nn)
                P, N = np.array(P), np.array(N)
            elif typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
                th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                P = np.concatenate([np.stack([sz[0] * np.cos(th), sz[0] * np.sin(th), np.full(16, hh)], 1)
                                    for hh in (-sz[1], 0.0, sz[1])])
                N = np.concatenate([np.stack([np.cos(th), np.sin(th), np.zeros(16)], 1)] * 3)
            else:
                continue
            N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
            per.setdefault(b, []).append((pg + P @ Rg.T, N @ Rg.T))
        base_link = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand_base_link")
        self.body_pts, self.body_nrm, self.body_slice = {}, {}, {}
        start = 0
        for b, lst in per.items():
            P = np.vstack([p for p, _ in lst])
            N = np.vstack([q for _, q in lst])
            nb = 2 * n if b == base_link else n
            if len(P) > nb:   # farthest point sampling
                idx = [int(rng.integers(len(P)))]
                dmin = np.linalg.norm(P - P[idx[0]], axis=1)
                for _ in range(nb - 1):
                    idx.append(int(dmin.argmax()))
                    dmin = np.minimum(dmin, np.linalg.norm(P - P[idx[-1]], axis=1))
                P, N = P[idx], N[idx]
            self.body_pts[b], self.body_nrm[b] = torch.tensor(P), torch.tensor(N)
            self.body_slice[b] = (start, start + len(P))
            start += len(P)
        self.pt_body = torch.cat([torch.full((len(P),), b) for b, P in self.body_pts.items()])
        self.pt_local = torch.cat(list(self.body_pts.values()))
        self.pt_nrm = torch.cat(list(self.body_nrm.values()))

    def _pads(self, contact_links):
        """Which surface points of each contact link may touch the object.

        pads[k]        = (body id, pad points, pad normals) of contact link k: points on the grasp
                         side of the link (palm side of a finger, the side of the thumb that faces the
                         middle finger in a pinch, the flat palm plate of the hand base).
        pad_flags      (K, P) 1 where a flat point is a pad point of link k.
        finger_flags   (K, P) 1 for every point of the whole finger that owns link k (proximal +
                         distal links): those parts may touch the object, the rest of the hand must
                         keep a small clearance."""
        m = self.m
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        d2 = mujoco.MjData(m)
        for nme, v in zip(scene.ACTUATED, [0.6, 0.6, 0.6, 0.6, 0.3, 1.1]):
            d2.qpos[m.jnt_qposadr[m.joint(nme).id]] = v
        mujoco.mj_forward(m, d2)
        self.pads = []
        self.pad_flags = torch.zeros(len(contact_links), len(self.pt_local), dtype=F64)
        # all points of the finger (every link of it) that owns each contact link: those may touch the
        # object (no clearance margin); the rest of the hand keeps 2 mm away
        self.finger_flags = torch.zeros(len(contact_links), len(self.pt_local), dtype=F64)
        owner = {"hand_base_link": ["hand_base_link"],
                 "thumb_distal": ["thumb_proximal_base", "thumb_proximal", "thumb_intermediate", "thumb_distal"]}
        for k, name in enumerate(contact_links):
            for bn in owner.get(name, [name.replace("_intermediate", "_proximal"), name]):
                bb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
                if bb in self.body_slice:
                    a0, a1 = self.body_slice[bb]
                    self.finger_flags[k, a0:a1] = 1.0
        for k, name in enumerate(contact_links):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            P, N = self.body_pts[b].numpy(), self.body_nrm[b].numpy()
            Rb = d.xmat[b].reshape(3, 3)
            if name == "hand_base_link":     # palm plate (base frame = world at q=0)
                Pw, Nw = d.xpos[b] + P @ Rb.T, N @ Rb.T
                sel = (Nw[:, 0] > 0.8) & (Pw[:, 2] > 0.05) & (Pw[:, 2] < 0.13)
            else:
                if name.startswith("thumb"):
                    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "middle_intermediate")
                    w = d2.xpos[mid] - d2.xpos[b]
                    dirl = d2.xmat[b].reshape(3, 3).T @ _unit(w)
                else:
                    dirl = Rb.T @ np.array([1.0, 0, 0])
                sel = N @ dirl > 0.5
            self.pads.append((b, torch.tensor(P[sel]), torch.tensor(N[sel])))
            s0 = self.body_slice[b][0]
            self.pad_flags[k, s0 + np.where(sel)[0]] = 1.0


# ============================================================================ human template
def surface_point(field, xo, Ro, p_world, iters=4):
    """Project a world point onto the object surface (SDF); returns (object-frame point, outward normal)."""
    p = torch.tensor(Ro.T @ (np.asarray(p_world) - xo), dtype=F64)
    for _ in range(iters):
        s, n = field.query(p[None])
        n = n[0] / (n[0].norm() + 1e-12)
        p = p - s[0] * n
    return p.numpy(), n.numpy()


def cyl_world(geo, xo, theta_deg, h):
    """World point on the nominal body cylinder (axis at world xy = 0)."""
    th = math.radians(theta_deg)
    zb = xo[2] + geo["zmin"]
    return np.array([geo["R"] * math.cos(th), geo["R"] * math.sin(th), zb + h * geo["H"]])


def hand_frame_at(theta_deg, roll_deg=0.0, tilt_deg=0.0):
    """Hand base rotation for the template: palm normal towards the mug axis, fingers wrapping the
    +theta way (backwards), index on top; roll turns the hand about the palm normal, tilt turns the
    palm to face downwards (about the finger axis)."""
    th = math.radians(theta_deg)
    x = np.array([-math.cos(th), -math.sin(th), 0.0])
    z = np.array([-math.sin(th), math.cos(th), 0.0])
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    a = math.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    b = -math.radians(tilt_deg)
    Rzt = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    return R @ Rx @ Rzt


def load_template(path, field, geo, xo, Ro):
    """Read a grasp template JSON (human contacts in cylinder coordinates, palm, approach
    direction, allowed region, natural limits) and add the derived quantities:
      targets_obj  {finger: point on the object surface, object frame}
      palm_world   human palm contact point (world)
      R_h          human-like hand orientation at the palm point (hand_frame_at)."""
    with open(path) as f:
        T = json.load(f)
    tgt = {}
    for nme, c in T.get("contacts", {}).items():      # human reference contacts are optional
        tgt[nme], _ = surface_point(field, xo, Ro, cyl_world(geo, xo, c["theta"], c["h"]))
    T.setdefault("palm", {"theta": 0.0, "h": 0.5})
    T.setdefault("approach_dir", [-1.0, 0.0, 0.0])
    pw, n_out = surface_point(field, xo, Ro, cyl_world(geo, xo, T["palm"]["theta"], T["palm"]["h"]))
    tgt["palm"] = pw
    T["targets_obj"] = tgt
    T["palm_world"] = xo + Ro @ pw
    T["R_h"] = hand_frame_at(T["palm"]["theta"])
    return T


# ============================================================================ block 1: imitate
class DemoCost:
    """Batched, differentiable grasp cost (dex-retargeting style) for B candidate hand poses.

    masks (B, K) selects which of the K = len(NAMES) contact links must touch per candidate;
    targets (B, K, 3) are the human contact points (object frame); palm_tgt / R_h the human palm
    position (world) and hand orientation; boxes are obstacles (world AABB centre, half size);
    human_w scales the human-likeness terms per candidate (1 strict, 0.1 relaxed); region is the
    template's allowed-contact region.  Used by optimize_demo()."""
    W = dict(touch=3e4, tmpl=30.0, face=5.0, pen=1e6, env=1e5, palm=1.0, travel=1e2, fc=3.0)

    def __init__(self, hand: HullHand, field, xo, Ro, geo, masks, targets, palm_tgt, R_h, boxes,
                 sig_t=0.02, sig_R=math.radians(15), human_w=None, region=None):
        self.hand, self.field = hand, field
        self.xo, self.Ro = torch.tensor(xo, dtype=F64), torch.tensor(Ro, dtype=F64)
        self.com = torch.tensor(geo["com"], dtype=F64)
        self.M = masks                                  # (B,K)
        self.tgt = targets                              # (B,K,3) object frame
        self.palm_tgt, self.R_h = palm_tgt, R_h         # (B,3) world, (B,3,3)
        self.boxes = [(torch.tensor(c, dtype=F64), torch.tensor(h, dtype=F64)) for c, h in boxes]
        self.sig_t, self.sig_R = sig_t, sig_R
        self.geo, self.region = geo, region
        # per candidate: 1 = follow the human strictly, 0.1 = relaxed (human terms x0.1, force balance x10)
        self.hw = torch.ones(len(masks), dtype=F64) if human_w is None else human_w
        A = np.zeros((len(NAMES), 6))
        for k, nme in enumerate(NAMES):
            if nme in ACT_OF:
                A[k, ACT_OF[nme]] = 1.0
        self.A = torch.tensor(A)
        self.u_hi = torch.tensor(scene.U_HI)

    def to_obj(self, p):
        """World points (..., 3) -> object frame."""
        return (p - self.xo) @ self.Ro

    def lam_forces(self, lam_raw):
        """Free per-contact force magnitudes (>= 0.2, mean 1 over the active contacts) used by the
        force-balance term: a thumb can push as hard as two fingers together."""
        lam = (torch.nn.functional.softplus(lam_raw) + 0.2) * self.M
        return lam * self.M.sum(-1, keepdim=True) / lam.sum(-1, keepdim=True)

    def energy(self, t, r, R0, u, lam_raw, tau=0.004, touch_mult=1.0, pen_mult=1.0, soft=1.0, detail=False):
        """Cost of B hand poses (lower is better), differentiable w.r.t. t, r, u, lam_raw.

        Pose: wrist position t (B,3), rotation R0 @ exp(r) (r: (B,3) rotation vector), actuated u (B,6).
        Hard terms (always on):
          touch    planned pad points on the object surface (SDF = 0)
          pen      no penetration: whole hand at the grasp pose, open hand, 70 %-closed hand
          env      2 mm / 5 mm clearance to the table and the box
          region   contacts in the allowed region, no hand inside the object's opening
          travel   finger joints keep 0.15 rad of travel to squeeze
        Soft terms (scaled by `soft`):
          tmpl     contacts near the human contacts (Huber)
          face     pad normal against the surface normal
          palm     palm position / orientation near the human palm
          fc       contact forces can cancel (force + torque balance with lam)
        tau: softmin temperature [m] for the pad point closest to the surface; touch_mult / pen_mult:
        continuation multipliers set by optimize_demo().
        Returns E (B,), or (E, details) with detail=True: contact gaps, penetrations (grasp pose,
        palm block, open hand), clearances, planned contact points / normals / pad-local points,
        deviations from the human, the final rotation Rw."""
        h, M = self.hand, self.M
        Rw = R0 @ rotvec_to_mat(r)
        Rb, xb = h.fk(t, Rw, u)
        P = xb[:, h.pt_body] + (Rb[:, h.pt_body] @ h.pt_local[None, :, :, None])[..., 0]
        sdf, _ = self.field.query(self.to_obj(P))
        padm = (M @ h.finger_flags).clamp(max=1.0)
        margin = 0.002 * (1 - padm)                     # planned fingers may touch, the rest stays 2 mm away
        E_pen = (torch.relu(margin - sdf) ** 2).sum(-1)
        # the same wrist with the fingers OPEN (thumb keeps its yaw) must be clear of the object: the
        # robot arrives with an open hand and every finger has to CLOSE onto the object to touch it
        u_open = torch.zeros_like(u)          # thumb turned out to the side (yaw 0) while approaching
        Rbo, xbo = h.fk(t, Rw, u_open)
        Pop = xbo[:, h.pt_body] + (Rbo[:, h.pt_body] @ h.pt_local[None, :, :, None])[..., 0]
        sdf_open, _ = self.field.query(self.to_obj(Pop))
        palm_m = M[:, :1] * h.finger_flags[:1]                # palm block may touch if the palm is planned
        E_open = (torch.relu(0.003 * (1 - palm_m) - sdf_open) ** 2).sum(-1)
        # ... and 70 % of the way closed: the fingers must not meet the object (e.g. the rim) on the
        # way, only at the end, where the plan puts them
        u_mid = u_open + 0.7 * (u - u_open)
        Rbm, xbm = h.fk(t, Rw, u_mid)
        Pm = xbm[:, h.pt_body] + (Rbm[:, h.pt_body] @ h.pt_local[None, :, :, None])[..., 0]
        sdf_mid, _ = self.field.query(self.to_obj(Pm))
        E_mid = (torch.relu(0.002 * (1 - palm_m) - sdf_mid) ** 2).sum(-1)
        E_pen = E_pen + E_open + E_mid
        E_env = (torch.relu(0.005 - P[..., 2]) ** 2).sum(-1)
        env_clear = P[..., 2].amin(-1)
        for c, hh in self.boxes:
            qb = (P - c).abs() - hh
            sdb = torch.relu(qb).norm(dim=-1) + torch.clamp(qb.amax(-1), max=0.0)
            E_env = E_env + (torch.relu(0.005 - sdb) ** 2).sum(-1)
            env_clear = torch.minimum(env_clear, sdb.amin(-1))
        cps, ds, ns, nps, locs = [], [], [], [], []
        for b, pad, padn in h.pads:
            Q = xb[:, b, None] + (Rb[:, b, None] @ pad[None, :, :, None])[..., 0]
            Qo = self.to_obj(Q)
            s, _ = self.field.query(Qo)
            w = torch.softmax(-s.abs() / tau, -1)
            cps.append((w[..., None] * Qo).sum(1))
            locs.append((w[..., None] * pad[None]).sum(1))
            npw = (Rb[:, b] @ (w[..., None] * padn[None]).sum(1)[..., None])[..., 0] @ self.Ro
            nps.append(npw / (npw.norm(dim=-1, keepdim=True) + 1e-9))
        cp, npad = torch.stack(cps, 1), torch.stack(nps, 1)
        dist, nrm = self.field.query(cp)
        nrm = nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-9)
        E_touch = (M * dist ** 2).sum(-1)
        dt = (cp - self.tgt).norm(dim=-1)
        hub = torch.where(dt < 0.01, 0.5 * dt ** 2 / 0.01, dt - 0.005)
        E_tmpl = (M * hub).sum(-1)
        E_face = (M * (1 + (npad * nrm).sum(-1)) ** 2).sum(-1)
        lam = self.lam_forces(lam_raw)
        f = (lam[..., None] * nrm).sum(1)
        tq = (lam[..., None] * torch.cross(cp - self.com, nrm, dim=-1)).sum(1) / 0.05
        E_fc = (f ** 2).sum(-1) + (tq ** 2).sum(-1)
        pc = t + (Rw @ torch.tensor(PALM_C, dtype=F64))
        E_palm = ((pc - self.palm_tgt) ** 2).sum(-1) / self.sig_t ** 2 \
            + ((Rw - self.R_h) ** 2).sum((-1, -2)) / (2 * self.sig_R ** 2)
        uk = u @ self.A.T
        E_travel = (M * torch.relu(uk - (self.u_hi @ self.A.T - 0.15)) ** 2 * (self.A.sum(-1) > 0)).sum(-1)
        E_reg = torch.zeros_like(E_fc)
        if self.region is not None:   # allowed contact region (mug: outer body surface between h_min and h_max)
            g, rg = self.geo, self.region
            rel = cp[..., :2] - torch.tensor(g["center"], dtype=F64)
            hh = (cp[..., 2] - g["zmin"]) / g["H"]
            out = (torch.relu(rg["h_min"] - hh) + torch.relu(hh - rg["h_max"])) * g["H"]
            if rg.get("outer_only"):   # outer wall: the surface normal points away from the axis
                nrad = (nrm[..., :2] * rel).sum(-1) / (rel.norm(dim=-1) + 1e-9)
                out = out + 0.02 * torch.relu(0.3 - nrad)
            E_reg = (M * out ** 2).sum(-1)
            if rg.get("outer_only"):   # no part of the hand inside the mug or in the air column above its opening
                Po = self.to_obj(P)
                radp = (Po[..., :2] - torch.tensor(g["center"], dtype=F64)).norm(dim=-1)
                above = (Po[..., 2] > g["zmin"] + 0.15 * g["H"]) & (Po[..., 2] < g["zmin"] + g["H"] + 0.03)
                E_reg = E_reg + (above * torch.relu(g["R"] - 0.006 - radp) ** 2).sum(-1)
        W, hw = self.W, self.hw
        E = (W["touch"] * touch_mult * E_touch + W["pen"] * pen_mult * E_pen + W["env"] * pen_mult * E_env
             + 1e5 * pen_mult * E_reg + W["travel"] * E_travel
             + soft * (W["tmpl"] * hw * E_tmpl + W["face"] * E_face + W["palm"] * hw * E_palm + W["fc"] / hw * E_fc))
        if not detail:
            return E
        pen_depth = torch.relu(-sdf).amax(-1)
        base_ids = [mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("hand_base_link", "thumb_proximal_base")]
        base_mask = torch.zeros(sdf.shape[-1], dtype=torch.bool)
        for bb in base_ids:
            base_mask[h.body_slice[bb][0]:h.body_slice[bb][1]] = True
        base_pen = torch.relu(-sdf[:, base_mask]).amax(-1)
        nonpad_clear = torch.where(padm > 0, torch.full_like(sdf, 1.0), sdf).amin(-1)
        cos_ang = torch.clamp(((Rw * self.R_h).sum((-1, -2)) - 1) / 2, -1, 1)
        open_pen = torch.maximum(torch.relu(-sdf_open).amax(-1), torch.relu(-sdf_mid).amax(-1))
        return E, dict(gap=(M * dist.abs()).amax(-1), pen=pen_depth, base_pen=base_pen, open_pen=open_pen, nonpad_clear=nonpad_clear,
                       env_clear=env_clear, surface=cp - dist[..., None] * nrm, normal=nrm, local=torch.stack(locs, 1),
                       tmpl_err=dt, palm_dev=(pc - self.palm_tgt).norm(dim=-1),
                       rot_dev=torch.rad2deg(torch.arccos(cos_ang)), E_fc=E_fc, E_reg=E_reg, Rw=Rw)


def optimize_demo(cost: DemoCost, t0, R0, u0, iters=(80, 60, 50, 30), log=None):
    """Batched Adam on DemoCost.energy from B start poses (t0 (B,3), R0 (B,3,3), u0 (B,6)).

    Four phases: coarse (soft contacts, tau 4 mm) -> fine (tau 1 mm, contact x10) -> polish
    (contact x100, penetration / environment / region x10, small steps) -> projection (soft terms
    off).  The hard requirements win at the end; the soft ones (human likeness, force balance) are
    optimised inside what they allow.  Joint limits by clamping u after every step.
    Returns (t, u, E, details) for all B candidates (see DemoCost.energy for details)."""
    t = t0.clone().requires_grad_(True)
    r = torch.zeros_like(t0).requires_grad_(True)
    u = u0.clone().requires_grad_(True)
    lam = torch.zeros_like(cost.M).requires_grad_(True)
    lo, hi = torch.zeros(6, dtype=F64), torch.tensor(scene.U_HI)
    # (iterations, softmin tau, contact x, penetration x, soft terms x, step x); the last phase projects
    # onto the hard requirements only (touch, no penetration, region, environment)
    sched = ((iters[0], 0.004, 1.0, 1.0, 1.0, 1.0), (iters[1], 0.001, 10.0, 1.0, 1.0, 0.3),
             (iters[2], 0.001, 100.0, 10.0, 1.0, 0.1), (iters[3], 0.001, 100.0, 10.0, 0.0, 0.1))
    for phase, (n, tau, tm, pm, soft, lr) in enumerate(sched):
        opt = torch.optim.Adam([dict(params=[t], lr=2e-3 * lr), dict(params=[r], lr=1e-2 * lr),
                                dict(params=[u], lr=2e-2 * lr), dict(params=[lam], lr=5e-2)])
        for k in range(n):
            opt.zero_grad()
            E = cost.energy(t, r, R0, u, lam, tau, tm, pm, soft)
            E.sum().backward()
            opt.step()
            with torch.no_grad():
                u.clamp_(lo, hi)
            if log is not None and (k % 50 == 0 or k == n - 1):
                log(phase, k, E.detach())
    with torch.no_grad():
        E, det = cost.energy(t, r, R0, u, lam, 0.001, 100.0, 10.0, 0.0, detail=True)
    return t.detach(), u.detach(), E, det


# ============================================================================ block 2: forces
def contact_jacobians(hand: HullHand, t, R, u, links, p_locals, Ro):
    """d(contact point)/d(u): object-frame Jacobian (K,3,6) of each planned hand contact point
    (body `links[k]`, local point `p_locals[k]`) w.r.t. the 6 actuated variables, at the wrist pose
    (t, R) and finger configuration u.  Coupled joints are included through the hand's mimic map,
    so column j is exactly how motor j moves that point; force_lp() turns it into motor torques."""
    tt, RR = torch.tensor(t, dtype=F64)[None], torch.tensor(R, dtype=F64)[None]
    bids = [mujoco.mj_name2id(hand.m, mujoco.mjtObj.mjOBJ_BODY, ln) for ln in links]
    pl = [torch.tensor(p, dtype=F64) for p in p_locals]

    def f(uu):
        Rb, xb = hand.fk(tt, RR, uu[None])
        return torch.stack([xb[0, b] + Rb[0, b] @ p for b, p in zip(bids, pl)])
    J = torch.autograd.functional.jacobian(f, torch.tensor(u, dtype=F64))   # (K,3,6) world
    return np.einsum("ij,kjl->kil", Ro.T, J.numpy())


DISTURB_ACC = [(0, 0, 0), (0, 0, 2.6), (0, 0, -2.6), (2.0, 0, 0), (-2.0, 0, 0), (0, 1.0, 0), (0, -1.0, 0)]


SQUEEZE_SAFETY = 3.0   # squeeze firm enough to hold this many times every load (if the motors can)


def force_lp(p, n_out, J, links, com, mass, mu, Ro, tau_lim=0.8 * scene.TLIM, s_a=1.5, L=8, mu_torsion=0.01,
             rot_axis=None, rot_steps=8, force_motors=None, hold_motors=(), tau_min=0.1, hold_lim=0.3,
             safety=SQUEEZE_SAFETY):
    """Can these contacts hold the object with ONE fixed set of squeeze torques?  Linear program
    with friction pyramids.

    The hand squeezes in force mode: every closing motor (force_motors) pushes with a constant
    torque tau_j for the whole task, whatever the object's weight pulls towards; the other motors
    in contact (hold_motors, e.g. the thumb yaw while the thumb closes by pitch) are position
    controlled and may take any torque up to hold_lim (kept low: the position servo is soft,
    scene.KP2 = 4 N m / rad, so a large holding torque would mean a large deflection).  So the question is: is there one tau such
    that for EVERY load the contact forces can balance it with tau_j = sum_k J[k][:, j] . f_k
    exactly?  (A separate tau per load, as if the hand re-adjusted its squeeze continuously, is
    much too optimistic: the object then slides in the hand when it is turned.)

    p, n_out (K,3): contact points / outward surface normals (object frame); J (K,3,6) from
    contact_jacobians(); com: centre of mass (object frame); mass [kg]; mu: friction used for
    planning, one value or one per contact (lower than the simulated one, for margin); Ro: object
    rotation.
    Each contact force is a non-negative combination of L pyramid edges n_in + mu * tangent, plus a
    torsional moment about the normal |m| <= mu_torsion * N (soft fingertip).  A contact may lose
    its load (N = 0): e.g. the palm when the weight pulls the object away from it.
    Loads: gravity plus the task accelerations DISTURB_ACC, and (rot_axis = the hand z axis, world)
    gravity with the object turned by k x 360 / rot_steps about it; plus no load at all (squeeze
    only).  The loads a fixed tau can hold form a convex set containing "no load", and scaling tau
    by c scales it by c: a tau that holds alpha x every load, scaled by safety / alpha, holds
    safety x every load.
    Solved: (1) alpha = the largest factor by which every load can grow with some common tau in
    [tau_min, tau_lim] (the most robust distribution of the squeeze over the motors); feasible if
    alpha >= s_a; (2) that tau scaled down to hold `safety` x the loads (not below tau_min);
    (3) the contact forces under that tau (min sum, per contact the max over loads).
    Returns dict(feasible, N, tau (6, force motors only), alpha)."""
    K = len(p)
    n_in = -np.asarray(n_out)
    mu_k = np.broadcast_to(np.asarray(mu, dtype=float), (K,))   # per contact (rubber fingers, plastic palm)
    E = np.zeros((K, L, 3))
    for k in range(K):
        a = np.array([0, 0, 1.0]) if abs(n_in[k][2]) < 0.9 else np.array([1.0, 0, 0])
        t1 = _unit(np.cross(n_in[k], a))
        t2 = np.cross(n_in[k], t1)
        for l_ in range(L):
            ph = 2 * np.pi * l_ / L
            E[k, l_] = n_in[k] + mu_k[k] * (math.cos(ph) * t1 + math.sin(ph) * t2)
    KL = K * L
    NX = KL + 2 * K                                            # per load: edge weights, torsion +, torsion -
    Ef = E.reshape(KL, 3).T
    Et = np.cross((np.asarray(p) - com)[:, None, :].repeat(L, 1), E).reshape(KL, 3).T
    T = np.einsum("kij,kli->jkl", J, E).reshape(6, KL)          # tau_j = sum J[k][:,j] . f_k
    Nsum = np.kron(np.eye(K), np.ones((1, L)))
    moving = [j for j in range(6) if np.abs(J[:, :, j]).max() > 1e-9]
    FM = [j for j in (force_motors if force_motors is not None else [j for j in moving if j < 5]) if j in moving]
    HM = [j for j in hold_motors if j in moving and j not in FM]
    g_w = np.array([0, 0, -9.81])
    base = [(np.array(acc, dtype=float), np.eye(3)) for acc in DISTURB_ACC]
    if rot_axis is not None:
        base += [(np.zeros(3), _rot_about(rot_axis, 360.0 * k / rot_steps)) for k in range(1, rot_steps)]
    W = [np.zeros(3)] + [mass * ((Rr @ Ro).T @ (acc - g_w)) for acc, Rr in base]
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
            for i, j in enumerate(FM):                         # force mode: exactly the common torque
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
            for j in HM:                                       # position controlled: any torque up to hold_lim
                r = np.zeros((1, ncol))
                r[0, c0:c0 + KL] = T[j]
                Aub += [r, -r]
                bub += [[hold_lim], [hold_lim]]
            for side in (0, 1):                                # |torsion| <= mu_torsion * N
                r = np.zeros((K, ncol))
                r[:, c0:c0 + KL] = -mu_torsion * Nsum
                r[:, c0 + KL + side * K:c0 + KL + (side + 1) * K] = np.eye(K)
                Aub.append(r)
                bub.append(np.zeros(K))
        bounds = [(0, None)] * (nL * NX) + [(tau_min, tau_lim)] * nT + ([(0, 50)] if scaled else [])
        return (np.vstack(Aeq), np.concatenate(beq), np.vstack(Aub), np.concatenate(bub), bounds, ncol)

    # (1) most robust common squeeze
    Aeq, beq, Aub, bub, bounds, ncol = build(True)
    c = np.zeros(ncol)
    c[-1] = -1.0
    for l_ in range(nL):
        c[l_ * NX:l_ * NX + KL] = 1e-6                          # tie-break: smaller contact forces
    ra = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if ra.status != 0 or nT == 0:
        return dict(feasible=False, N=[0.0] * K, tau=[0.0] * 6, alpha=0.0)
    alpha = float(ra.x[-1])
    t_a = ra.x[nL * NX:nL * NX + nT]
    # (2) firm enough for `safety` x every load, not more
    t_s = np.clip(t_a * min(1.0, safety / max(alpha, 1e-9)), tau_min, tau_lim) if mass > 0 else t_a
    tau = np.zeros(6)
    tau[FM] = t_s
    # (3) contact forces under that squeeze
    Aeq, beq, Aub, bub, bounds, ncol = build(False, tau_fixed=t_s)
    c = np.zeros(ncol)
    for l_ in range(nL):
        c[l_ * NX:l_ * NX + KL] = 1.0
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    xs = r.x if r.status == 0 else ra.x[:-1]
    N_req = np.max([Nsum @ xs[l_ * NX:l_ * NX + KL] for l_ in range(nL)], axis=0)
    return dict(feasible=bool(alpha >= s_a - 1e-9), N=N_req.tolist(), tau=tau.tolist(), alpha=alpha)


# ============================================================================ block 3: closing
def make_check_model():
    """A copy of the scene whose hand geoms report contacts up to 12 mm away (kinematic checks:
    distances measured by MuJoCo itself, on the same geometry as the physics)."""
    mc, dc, Ic = scene.build()
    for g in range(mc.ngeom):
        if mc.geom_bodyid[g] in Ic["hand_bodies"]:
            mc.geom_margin[g] = 0.012
    return mc, dc, Ic


def _dists(mc, dc, Ic, bodies):
    """Smallest MuJoCo distance between the given hand bodies and the object / the environment, and
    the closest object contact (link name, world point)."""
    d_obj, d_env, best = np.inf, np.inf, None
    for i in range(dc.ncon):
        c = dc.contact[i]
        b1, b2 = mc.geom_bodyid[c.geom1], mc.geom_bodyid[c.geom2]
        for hb, og, ob in ((b1, c.geom2, b2), (b2, c.geom1, b1)):
            if hb in bodies:
                if ob == Ic["obj"] and c.dist < d_obj:
                    d_obj, best = c.dist, (mc.body(hb).name[2:], c.pos.copy())
                elif og in Ic["env_geoms"]:
                    d_env = min(d_env, c.dist)
    return d_obj, d_env, best


def _pose(mc, dc, Ic, rest, R, pos, u):
    """Put the object at rest and the hand at (R, pos) with actuated values u, run mj_forward
    (kinematics + collision detection) on the check model.  No dynamics."""
    q = Ic["obj_q"]
    mujoco.mj_resetData(mc, dc)
    dc.qpos[q:q + 7] = rest
    scene.set_hand(mc, dc, Ic, R, pos, u)
    mujoco.mj_forward(mc, dc)


def sweep_actuator(mc, dc, Ic, rest, R, pos, u_base, j, bodies, touch=0.0005, step=0.04):
    """Move actuated variable j from u_base[j] up to its limit (others fixed); first value where the
    given bodies come within `touch` of the object -> dict(u_c, link, p_obj, p_link, env_min) or None
    (never touches, or already touching / inside at the start)."""
    u = np.array(u_base, dtype=np.float64)
    start = float(u[j])

    def at(v):
        u[j] = v
        _pose(mc, dc, Ic, rest, R, pos, u)
        return _dists(mc, dc, Ic, bodies)
    lo, hi, hit, env_min = start, None, None, np.inf
    for v in np.arange(start, scene.U_HI[j] + 1e-9, step):
        do, de, best = at(v)
        env_min = min(env_min, de)
        if do <= touch:
            hi, hit = v, best
            break
        lo = v
    if hi is None or hi == start:
        return None
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        do, _, best = at(mid)
        if do <= touch:
            hi, hit = mid, best
        else:
            lo = mid
    at(hi)
    xo, Ro = scene.obj_frame(dc, Ic)
    bb = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_" + hit[0])
    p_link = dc.xmat[bb].reshape(3, 3).T @ (hit[1] - dc.xpos[bb])
    return dict(u_c=float(hi), link=hit[0], p_obj=(Ro.T @ (hit[1] - xo)).tolist(), p_link=p_link.tolist(),
                env_min=float(env_min), act=int(j))


def sweep_close(mc, dc, Ic, rest, R, pos, u_star, fingers, touch=0.0005):
    """Block 3: close each finger ALONE (the others open, thumb at u_star[5]) at the grasp pose.

    Every Inspire finger has one motor, so its links follow one fixed path: stepping the motor
    angle (0.04 rad, then 8 bisections) and asking MuJoCo for the distance gives exactly where it
    will first touch the object if the object does not move.
    Returns {finger: None | dict(u_c = contact angle, link = touching link, p_obj = contact point
    (object frame), p_link = same point in the link frame, env_min = closest approach to the
    table / box on the way, act = motor index)}.  None = never touches, or already inside the
    object when fully open (the hand pose is wrong)."""
    fb = scene.finger_body_ids(mc)
    xo, Ro = None, None
    out = {}
    for f in fingers:
        j = ACT_OF[f]
        u = np.array([0, 0, 0, 0, 0, u_star[5]], dtype=np.float64)

        def at(v):
            u[j] = v
            _pose(mc, dc, Ic, rest, R, pos, u)
            return _dists(mc, dc, Ic, fb[f])
        lo, hi, hit = 0.0, None, None
        env_min = np.inf
        for v in np.arange(0.0, scene.U_HI[j] + 1e-9, 0.04):
            do, de, best = at(v)
            env_min = min(env_min, de)
            if do <= touch:
                hi, hit = v, best
                break
            lo = v
        if hi is None or hi == 0.0:      # never touches, or already inside the object when open
            out[f] = None
            continue
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            do, _, best = at(mid)
            if do <= touch:
                hi, hit = mid, best
            else:
                lo = mid
        at(hi)
        xo, Ro = scene.obj_frame(dc, Ic)
        bb = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_" + hit[0])
        p_link = dc.xmat[bb].reshape(3, 3).T @ (hit[1] - dc.xpos[bb])
        out[f] = dict(u_c=float(hi), link=hit[0], p_obj=(Ro.T @ (hit[1] - xo)).tolist(), p_link=p_link.tolist(),
                      env_min=float(env_min), act=int(j))
    return out


def palm_distance(mc, dc, Ic, rest, R, pos, u_yaw):
    """MuJoCo distance palm block <-> object at the grasp pose (fingers open)."""
    palm = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_hand_base_link")
    _pose(mc, dc, Ic, rest, R, pos, np.array([0, 0, 0, 0, 0, u_yaw]))
    return _dists(mc, dc, Ic, {palm})[0]


def in_region(p_obj, geo, region, field=None):
    """Mug region: height band, and (outer_only) on the outer wall = surface normal pointing away
    from the axis (works for tapered bodies, unlike a fixed radius)."""
    if region is None:
        return True
    p = np.asarray(p_obj, dtype=np.float64)
    hh = (p[2] - geo["zmin"]) / geo["H"]
    if region.get("allow_rim") and hh > 0.93:
        return True                                   # the rim lip (top) is allowed
    ok = region["h_min"] <= hh <= region["h_max"]
    if region.get("outer_only") and field is not None:
        _, n = field.query(torch.tensor(p)[None])
        n = n[0].numpy()
        if region.get("allow_top") and hh > 0.9 and n[2] > 0.7 * (np.linalg.norm(n) + 1e-12):
            return bool(ok)                           # the top face / top of the rim
        rel = p[:2] - np.array(geo["center"])
        ok = ok and (n[:2] @ rel) / (np.linalg.norm(rel) * np.linalg.norm(n) + 1e-9) > 0.3
    return bool(ok)


def thumb_max_yaw(mc, dc, Ic, rest, R, pos, yaw_to, clear=0.003, step=0.05):
    """Turn the thumb (pitch 0) from 0 towards yaw_to at the grasp pose and stop `clear` before it
    would touch the object / the environment: the largest usable yaw (guarded, like the fingers).
    (Not used by Evaluator any more, kept for experiments.)"""
    fb = scene.finger_body_ids(mc)
    base = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_thumb_proximal_base")
    bodies = fb["thumb"] | {base}
    last = 0.0
    for yv in np.arange(0.0, yaw_to + 1e-9, step):
        _pose(mc, dc, Ic, rest, R, pos, np.array([0, 0, 0, 0, 0, yv]))
        do, de, _ = _dists(mc, dc, Ic, bodies)
        if min(do, de) < clear:
            return last
        last = float(yv)
    return float(yaw_to)


def thumb_swing_clear(mc, dc, Ic, rest, R, pos, yaw_from, yaw_to, clear=0.002, n=10):
    """Can the thumb swing in at the object?  The thumb (pitch 0, other fingers open) turning from
    yaw_from to yaw_to at the grasp pose stays `clear` from the object and the environment.
    Returns (ok, smallest distance).  If not ok, the thumb must already be turned in during the
    approach ("pre-rotated") and the approach has to slide the hand's C onto the object."""
    fb = scene.finger_body_ids(mc)
    base = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_thumb_proximal_base")
    bodies = fb["thumb"] | {base}
    worst = np.inf
    for s_ in np.linspace(0, 1, n):
        _pose(mc, dc, Ic, rest, R, pos, np.array([0, 0, 0, 0, 0, yaw_from + s_ * (yaw_to - yaw_from)]))
        do, de, _ = _dists(mc, dc, Ic, bodies)
        worst = min(worst, do, de)
    return worst >= clear, float(worst)


def choose_preshape(mc, dc, Ic, rest, R, pos, u_c, fingers, all_fingers=("thumb", "index", "middle", "ring", "pinky"),
                    clear=0.0015, yaw_pre=0.0):
    """Finger opening for the approach (preshape).

    Tries delta = 0.25 ... fully open: planned fingers at u_contact - delta, thumb yaw at yaw_pre,
    unplanned fingers open (or curled if open collides).  Accepts the first (smallest) delta where
    every finger is >= `clear` from the object at the grasp pose: a small opening means a short,
    fast closing that barely sweeps.  Returns (u_pre (6,), delta) or (None, None)."""
    fb = scene.finger_body_ids(mc)
    for delta in (0.25, 0.4, 0.6, 1.0, 9.0):
        u = np.zeros(6)
        u[5] = yaw_pre
        for f in fingers:
            u[ACT_OF[f]] = max(0.0, u_c[ACT_OF[f]] - delta)
        ok = True
        for f in all_fingers:
            if f in fingers:
                continue
            for v in (0.0, scene.U_HI[ACT_OF[f]]):
                u[ACT_OF[f]] = v
                _pose(mc, dc, Ic, rest, R, pos, u)
                if _dists(mc, dc, Ic, fb[f])[0] >= clear:
                    break
            else:
                ok = False
        _pose(mc, dc, Ic, rest, R, pos, u)
        for f in all_fingers:
            if _dists(mc, dc, Ic, fb[f])[0] < clear:
                ok = False
        if ok:
            return u, delta
    return None, None


# ============================================================================ block 4: approach
def cone_dirs(axis, angles=(0, 30, 60), n_ring=8):
    """Unit directions on cones around `axis` (half angles in degrees, n_ring per cone) + straight up:
    the retreat directions tried by plan_approach()."""
    axis = _unit(axis)
    a = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = _unit(np.cross(axis, a))
    e2 = np.cross(axis, e1)
    out = []
    for ang in angles:
        if ang == 0:
            out.append(axis)
            continue
        for k in range(n_ring):
            ph = 2 * np.pi * k / n_ring
            out.append(_unit(math.cos(math.radians(ang)) * axis
                             + math.sin(math.radians(ang)) * (math.cos(ph) * e1 + math.sin(ph) * e2)))
    out.append(np.array([0, 0, 1.0]))
    return out


def approach_dirs(elevations=(0.0, 30.0, 60.0), az_step=30.0):
    """Retreat directions (pre-grasp = insertion start + PRE2 x direction) allowed for the right
    hand: from the right, the front, the back or above, never from the left (x >= -LEFT_MAX) nor
    from below."""
    out = [np.array([0.0, 0.0, 1.0])]
    for el in elevations:
        for az in np.arange(-180.0, 180.0, az_step):
            v = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)),
                          math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
            if v[0] >= -LEFT_MAX:
                out.append(v)
    return out


def plan_approach(hand: HullHand, field, xo, Ro, boxes, R, G, u_pre, approach_dir=None, n_free=20, n_ins=8,
                  more_inserts=False, obj_clear=0.002, env_clear=TABLE_CLEAR):
    """Block 4: candidate approach paths, best first.

    Path = free segment P -> Ip, then straight insertion Ip -> G (last scene.INSERT_DIST) along
    `insert`.  Inserts: palm normal, palm normal + fingers, and with more_inserts also along /
    against the fingers, thumb side, little-finger side, downwards (to slide the hand's C onto
    the object when the thumb is already turned in); inserts moving the hand from the left to the
    right are dropped.  Retreat directions (P = Ip + retreat * scene.PRE2): approach_dirs() (the
    right hand comes from the right, the front, the back or above); approach_dir, if given, is
    preferred, otherwise the straightest path (retreat opposite the insertion).
    The hand is held in preshape u_pre; its sampled points are swept along the path (torch SDF,
    batched) giving the clearance to the object (palm may touch in the last 40 % of the
    insertion) and to the table / box.  Paths closer than obj_clear / env_clear are dropped; the cost prefers
    the preferred / straight direction and generous clearance.
    Returns [dict(insert, insert_name, retreat, angle_deg, clear_obj, clear_env, J)] sorted by J."""
    x, z = R[:, 0], R[:, 2]
    r_pref = None if approach_dir is None else _unit(-np.asarray(approach_dir, dtype=np.float64))
    xo_t, Ro_t = torch.tensor(xo, dtype=F64), torch.tensor(Ro, dtype=F64)
    palm_b = mujoco.mj_name2id(hand.m, mujoco.mjtObj.mjOBJ_BODY, "hand_base_link")
    s0, s1 = hand.body_slice[palm_b]
    is_palm = torch.zeros(len(hand.pt_local), dtype=torch.bool)
    is_palm[s0:s1] = True
    out = []
    y = R[:, 1]
    inserts = [("palm normal", x), ("palm normal + fingers", _unit(x + z))]
    if more_inserts:   # thumb already turned in: slide the hand's 'C' onto the object along its opening
        inserts += [("along fingers", z), ("against fingers", -z), ("thumb side", y), ("little-finger side", -y),
                    ("downwards", np.array([0, 0, -1.0]))]
    inserts = [(n_, v_) for n_, v_ in inserts if v_[0] <= LEFT_MAX]      # not moving left -> right
    dirs = approach_dirs()
    for iname, ins in inserts:
        Ip = G - ins * scene.INSERT_DIST
        r_h = r_pref if r_pref is not None else _unit(-ins)
        poses, seg = [], []
        for dv in dirs:
            P = Ip + dv * scene.PRE2
            for s in np.linspace(0, 1, n_free, endpoint=False):
                poses.append(P + s * (Ip - P))
                seg.append(0.0)
            for s in np.linspace(0, 1, n_ins):
                poses.append(Ip + s * (G - Ip))
                seg.append(s)
        n = len(poses)
        t = torch.tensor(np.array(poses), dtype=F64)
        Rw = torch.tensor(R, dtype=F64).expand(n, 3, 3)
        uu = torch.tensor(u_pre, dtype=F64).expand(n, 6)
        with torch.no_grad():
            Rb, xb = hand.fk(t, Rw, uu)
            Pp = xb[:, hand.pt_body] + (Rb[:, hand.pt_body] @ hand.pt_local[None, :, :, None])[..., 0]
            sdf, _ = field.query((Pp - xo_t) @ Ro_t)
            seg_t = torch.tensor(seg, dtype=F64)
            sdf = torch.where(is_palm[None] & (seg_t[:, None] > 0.6), torch.full_like(sdf, 1.0), sdf)
            env = Pp[..., 2]
            for c, hh in boxes:
                qb = (Pp - torch.tensor(c, dtype=F64)).abs() - torch.tensor(hh, dtype=F64)
                env = torch.minimum(env, torch.relu(qb).norm(dim=-1) + torch.clamp(qb.amax(-1), max=0.0))
        per = n_free + n_ins
        c_obj = sdf.amin(-1).reshape(len(dirs), per).amin(-1).numpy()
        c_env = env.amin(-1).reshape(len(dirs), per).amin(-1).numpy()
        for k, dv in enumerate(dirs):
            ang = math.degrees(math.acos(np.clip(dv @ r_h, -1, 1)))
            if c_obj[k] < obj_clear or c_env[k] < env_clear:
                continue
            J = (ang / 30.0) ** 2 + 1e4 * max(0.0, 0.008 - c_obj[k]) ** 2 * 100 + 1e4 * max(0.0, 0.01 - c_env[k]) ** 2 * 100 \
                + (0.3 if iname != "palm normal" else 0.0)
            out.append(dict(insert=ins.tolist(), insert_name=iname, retreat=dv.tolist(), angle_deg=ang,
                            clear_obj=float(c_obj[k]), clear_env=float(c_env[k]), J=float(J)))
    return sorted(out, key=lambda a: a["J"])


def verify_approach(mc, dc, Ic, rest, plan, n=24, env_clear=0.003):
    """MuJoCo check of one approach path (plan["insert"], plan["retreat"], plan["u_pre"]): the hand
    (except the palm in the last part of the insertion) stays >= 2 mm from the object and >= 3 mm
    from the table / box (env_clear) at n + 8 poses along the path.  Returns (ok, min dist object, min dist env)."""
    R, P, Ip, G = scene.plan_points(plan)
    hb = Ic["hand_bodies"]
    palm = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_hand_base_link")
    worst_o, worst_e = np.inf, np.inf
    pts = [P + s * (Ip - P) for s in np.linspace(0, 1, n, endpoint=False)] + \
          [Ip + s * (G - Ip) for s in np.linspace(0, 1, 8)]
    for k, pos in enumerate(pts):
        _pose(mc, dc, Ic, rest, R, pos, plan["u_pre"])
        bodies = hb - {palm} if k >= n + 4 else hb
        do, de, _ = _dists(mc, dc, Ic, bodies)
        worst_o, worst_e = min(worst_o, do), min(worst_e, de)
    return worst_o >= 0.002 and worst_e >= env_clear, float(worst_o), float(worst_e)


# ============================================================================ candidates: sampled wrist poses
def load_field(m, d, I):
    """SDF grid of the object (solid), cached next to the mesh."""
    import os
    from grasp_optimizer import ObjectField
    path = os.path.join(scene.OBJ_DIR, "sdf_cache.npz")
    if os.path.exists(path):
        z = np.load(path)
        f = ObjectField.__new__(ObjectField)
        f.grid, f.lo, f.hi = torch.tensor(z["grid"]), torch.tensor(z["lo"]), torch.tensor(z["hi"])
        return f
    f = ObjectField(scene.object_vertices(m, d, I))
    np.savez_compressed(path, grid=f.grid.numpy(), lo=f.lo.numpy(), hi=f.hi.numpy())
    return f


def sample_wrist_poses(field, geo, xo, Ro, thetas, hs, standoffs, tilts, rolls, yaws, offsets=((0.0, 0.0),),
                       anchor="side"):
    """Grid of wrist poses: palm surface centre `standoff` outside the object surface point at
    (theta, h), palm facing the axis, tilted down / rolled, shifted by (dy, dz) in the hand frame
    (towards the thumb side / along the fingers: the Inspire thumb base sticks out of the palm, so
    the palm centre often has to sit off the object's centre line); thumb yaw preset.
    anchor="side": the palm faces the side-wall point at (theta, h) whatever the tilt (fine for
    tall objects).  anchor="ray": the palm faces the surface point hit by the ray from the object
    axis at height h AGAINST the palm normal, so a 90 deg tilt puts the palm over the top face
    (needed for low objects such as a cube, where a side grasp would put the hand on the table)."""
    R_l, t_l, y_l, meta = [], [], [], []
    for th in thetas:
        for hh in hs:
            p_obj, n_obj = surface_point(field, xo, Ro, cyl_world(geo, xo, th, hh))
            p_w, n_w = xo + Ro @ p_obj, Ro @ n_obj
            n_w = _unit([n_w[0], n_w[1], 0.0])
            axis_pt = xo + Ro @ np.array([geo["center"][0], geo["center"][1], geo["zmin"] + hh * geo["H"]])
            for tilt in tilts:
                for roll in rolls:
                    R = hand_frame_at(th, roll, tilt)
                    if anchor == "ray":
                        po, no = surface_point(field, xo, Ro, axis_pt - R[:, 0] * (geo["R"] + 0.02), iters=8)
                        p_w, n_w = xo + Ro @ po, -R[:, 0]
                    for s in standoffs:
                        for dy, dz in offsets:
                            t = p_w + n_w * s - R @ PALM_C + R @ np.array([0.0, dy, dz])
                            for yv in yaws:
                                R_l.append(R)
                                t_l.append(t)
                                y_l.append(yv)
                                meta.append(dict(theta=th, h=hh, standoff=s, tilt=tilt, roll=roll, yaw=yv,
                                                 dy=dy, dz=dz))
    return np.array(R_l), np.array(t_l), np.array(y_l), meta




def object_axes(m, d, I):
    """Horizontal principal axes of the object as it rests (world frame): long / short axis (unit,
    z = 0), extents along them, the centre of that box (world xy), bottom z and height."""
    V = np.vstack(scene.object_vertices(m, d, I))
    xy = V[:, :2] - V[:, :2].mean(0)
    w, vec = np.linalg.eigh(xy.T @ xy)
    l2, s2 = vec[:, 1], vec[:, 0]                          # largest / smallest spread
    pl, ps = V[:, :2] @ l2, V[:, :2] @ s2
    c = 0.5 * (pl.min() + pl.max()) * l2 + 0.5 * (ps.min() + ps.max()) * s2
    return dict(long=np.r_[l2, 0.0], short=np.r_[s2, 0.0], L_long=float(np.ptp(pl)), L_short=float(np.ptp(ps)),
                centre=c, zmin=float(V[:, 2].min()), H=float(np.ptp(V[:, 2])))


def finger_tips(hand_model, u):
    """Thumb, index and middle tip positions (hand base frame) for actuated values u."""
    d = mujoco.MjData(hand_model)
    for n, v in scene.mimic_full(u).items():
        d.qpos[hand_model.jnt_qposadr[hand_model.joint(n).id]] = v
    mujoco.mj_forward(hand_model, d)
    g = lambda b: d.xpos[mujoco.mj_name2id(hand_model, mujoco.mjtObj.mjOBJ_BODY, b)].copy()  # noqa: E731
    return g("thumb_tip"), g("index_tip"), g("middle_tip")


def _frame(a, b):
    """Right-handed orthonormal frame [a, b', a x b'] with b' = b made orthogonal to a."""
    a = _unit(a)
    b = _unit(b - (b @ a) * a)
    return np.column_stack([a, b, np.cross(a, b)])


def _rot_about(axis, ang_deg):
    axis = _unit(axis)
    a = math.radians(ang_deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


# hand poses accepted as "natural" for a fingertip pinch: palm not turned up, fingers not pointing up
PINCH_PALM_UP_MAX = 0.35      # world z of the palm normal
PINCH_FINGERS_UP_MAX = 0.5    # world z of the finger direction (hand z axis)
TRIPOD_LEN_MARGIN = 0.002     # pinch3 needs object length >= index-middle tip distance + this
PINCH3_ROW_MIN = 0.040        # object length that holds index + middle tips in a row (~20 mm apart + pads)


def sample_pinch_axis(hand_model, ax, n_fingers, yaws=(0.9, 1.1, 1.3), pitches=(0.0, 0.15, 0.3, 0.45),
                      zfracs=(0.35, 0.5, 0.65), phis=None, psis=None, others=(0.0, 1.4), open_index=0.4,
                      open_thumb=0.15):
    """Fingertip pinch poses aligned with the object's own horizontal axes (object_axes(); used
    when no graspable axis was found): squeeze across the short axis (pinch2 also across the long
    axis if it is narrow), centre at zfrac * H.  See sample_pinch_specs()."""
    specs = []
    for an, s_w, width, l_w in ([("short", ax["short"], ax["L_short"], ax["long"])]
                                + ([("long", ax["long"], ax["L_long"], ax["short"])]
                                   if n_fingers == 1 and ax["L_long"] < 0.06 else [])):
        for zf in zfracs:
            specs.append(dict(name=an, c=np.r_[ax["centre"], ax["zmin"] + zf * ax["H"]], s_w=s_w, l_w=l_w,
                              width=width, length=ax["L_long"], meta=dict(zfrac=zf, check="band")))
    if n_fingers == 2 and ax["H"] >= PINCH3_ROW_MIN:
        # tall object: index and middle one above the other ALONG it (like holding a standing pen),
        # the thumb against the point between them, squeezing across the narrow horizontal width
        for zf in zfracs:
            specs.append(dict(name="short_vertical", c=np.r_[ax["centre"], ax["zmin"] + zf * ax["H"]], s_w=ax["short"],
                              l_w=np.array([0.0, 0.0, 1.0]), width=ax["L_short"], length=ax["H"],
                              meta=dict(zfrac=zf, check="band")))
    return sample_pinch_specs(hand_model, specs, n_fingers, yaws, pitches, phis, psis, others, open_index, open_thumb)


_TIP_CACHE = {}


def _pinch_shapes(hand_model, n_fingers, yaws, pitches):
    """Tip positions of the pinch shapes (finger curl ii, thumb pitch pp, thumb yaw yv), cached."""
    key = (id(hand_model), n_fingers, tuple(yaws), tuple(pitches))
    if key not in _TIP_CACHE:
        out = []
        for yv in yaws:
            for pp in pitches:
                for ii in np.linspace(0.0, 1.3, 27):
                    u = np.array([ii, ii if n_fingers == 2 else 0.0, 0, 0, pp, yv])
                    tt, ti, tm = finger_tips(hand_model, u)
                    q = ti if n_fingers == 1 else 0.5 * (ti + tm)
                    out.append((yv, pp, float(ii), tt, ti, tm, q, float(np.linalg.norm(q - tt)), float(np.linalg.norm(tm - ti))))
        _TIP_CACHE[key] = out
    return _TIP_CACHE[key]


def sample_pinch_specs(hand_model, specs, n_fingers, yaws=(0.9, 1.1, 1.3), pitches=(0.0, 0.15, 0.3, 0.45),
                       phis=None, psis=None, others=(0.0, 1.4), open_index=0.4, open_thumb=0.15):
    """Fingertip pinch poses for given squeeze lines.

    spec: c (world point the squeeze is centred on), s_w (squeeze direction), l_w (direction the
    index and middle lie along for pinch3, e.g. the object axis), width (object width along s_w),
    length (room along l_w for pinch3), name, meta (copied into every pose's meta).
    n_fingers = 1: thumb against the index tip ("pinch2"); the hand may turn about the squeeze line
    (phi = 0 palm down ... +-90 palm sideways).
    n_fingers = 2: thumb against the index AND middle tips side by side ("pinch3"): index and middle
    along l_w, the thumb pushes towards the point between them.  Only shapes whose index-middle tip
    distance is <= length - TRIPOD_LEN_MARGIN (both pads must land on the object).  phi tilts the
    index-middle line a little; psi turns the hand about the index-middle line, i.e. the squeeze line
    tilts so that the thumb comes from above / below the fingers.
    For every TOUCH shape (finger curl ii, same for index and middle; thumb pitch pp, yaw yv) where
    the thumb tip -> finger tip(s) gap is width + 6..16 mm, c is put at the middle of the squeeze
    line.  Natural: palm normal z <= PINCH_PALM_UP_MAX, fingers z <= PINCH_FINGERS_UP_MAX.  The
    preshape opens the finger(s) by open_index and the thumb pitch by open_thumb.
    Returns R (N,3,3), t (N,3), u_open (N,6), meta."""
    if phis is None:
        phis = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0) if n_fingers == 1 else (-10.0, 0.0, 10.0)
    if psis is None:   # fine steps: for a thin object only a few degrees keep both tips on its side
        psis = (0.0,) if n_fingers == 1 else tuple(np.arange(-30.0, 31.0, 5.0))
    raw = _pinch_shapes(hand_model, n_fingers, yaws, pitches)
    cmax = math.cos(math.radians(max(map(abs, psis))))
    down = np.array([0, 0, -1.0])
    R_l, t_l, u_l, meta = [], [], [], []
    for sp in specs:
        width, s_w0, l_w = sp["width"], _unit(sp["s_w"]), _unit(sp["l_w"])
        shapes, seen = [], set()
        for yv, pp, ii, tt, ti, tm, q, gap, im in raw:
            # a squeeze line tilted by psi crosses the object over width / cos(psi): keep the
            # shapes that fit some psi, the exact match is checked per psi below
            if not (width + 0.006 <= gap <= width / cmax + 0.016):
                continue
            if n_fingers == 2 and im > sp["length"] - TRIPOD_LEN_MARGIN:
                continue
            key = (yv, pp, float(np.round(ii, 1)))       # numpy rounding (as before the refactor)
            if key in seen:
                continue
            seen.add(key)
            # second hand vector to align: index -> middle (pinch3) or the palm normal (pinch2)
            b_h = (tm - ti) if n_fingers == 2 else np.array([1.0, 0, 0])
            for o in others:                       # unused fingers extended or curled away
                u_open = np.array([max(0.0, ii - open_index), max(0.0, ii - open_index) if n_fingers == 2 else o,
                                   o, o, max(0.0, pp - open_thumb), yv])
                shapes.append(dict(u_open=u_open, mid=0.5 * (tt + q), a_h=q - tt, b_h=b_h, ii=ii, pp=float(pp),
                                   im=im, gap=gap))
        for sh in shapes:
            F_h = _frame(sh["a_h"], sh["b_h"])
            for sgn in (1.0, -1.0):                            # thumb on either side of the object
                s_w = sgn * s_w0
                b0 = down if abs(s_w @ down) < 0.9 else l_w    # pinch2: palm down at phi = 0
                for sgn_b in ((1.0, -1.0) if n_fingers == 2 else (1.0,)):
                    for phi, psi in [(a_, b_) for a_ in phis for b_ in psis]:
                        eff = width / math.cos(math.radians(psi))
                        if not (eff + 0.006 <= sh["gap"] <= eff + 0.016):
                            continue
                        b_w = _rot_about(s_w, phi) @ (sgn_b * l_w if n_fingers == 2 else b0)
                        R = _rot_about(b_w, psi) @ _frame(s_w, b_w) @ F_h.T
                        if R[2, 0] > PINCH_PALM_UP_MAX or R[2, 2] > PINCH_FINGERS_UP_MAX:
                            continue
                        R_l.append(R)
                        t_l.append(np.asarray(sp["c"]) - R @ sh["mid"])
                        u_l.append(sh["u_open"])
                        meta.append(dict(mode="pinch", n_fingers=n_fingers, axis=sp["name"], width=width,
                                         phi=phi, psi=float(psi), yaw=float(sh["u_open"][5]), thumb_curl=sh["pp"],
                                         index_touch=sh["ii"], im_gap=sh["im"], standoff=float("nan"),
                                         tip_thumb_h=(sh["mid"] - 0.5 * sh["a_h"]).tolist(),
                                         tip_fingers_h=(sh["mid"] + 0.5 * sh["a_h"]).tolist(),
                                         palm_up=float(R[2, 0]), tilt=float(math.degrees(math.asin(np.clip(-R[2, 0], -1, 1)))),
                                         **sp.get("meta", {})))
    return np.array(R_l).reshape(-1, 3, 3), np.array(t_l).reshape(-1, 3), np.array(u_l).reshape(-1, 6), meta


def finger_point_masks(hand):
    """{finger | "palm": boolean mask over the hand's flat point array} for the prescreen."""
    out = {}
    for f, bl in scene.FINGER_BODIES.items():
        msk = torch.zeros(len(hand.pt_local), dtype=torch.bool)
        for bn in bl:
            b = mujoco.mj_name2id(hand.m, mujoco.mjtObj.mjOBJ_BODY, bn)
            a0, a1 = hand.body_slice[b]
            msk[a0:a1] = True
        out[f] = msk
    palm = mujoco.mj_name2id(hand.m, mujoco.mjtObj.mjOBJ_BODY, "hand_base_link")
    msk = torch.zeros(len(hand.pt_local), dtype=torch.bool)
    msk[hand.body_slice[palm][0]:hand.body_slice[palm][1]] = True
    out["palm"] = msk
    return out


def prescreen(hand, field, xo, Ro, boxes, R, t, yaw, chunk=400, u_open=None, u_closed=None):
    """Cheap batched torch test of N wrist poses (R (N,3,3), t (N,3), thumb yaw (N,)).

    Two hand configurations per pose: open (all fingers 0, thumb turned out) and fully closed
    (thumb at its yaw).  Returns arrays (N,):
      open_clear   min SDF of the open hand without the palm block (< 0: the open hand is inside)
      palm_clear   min SDF of the palm block
      env_clear    min distance of the open hand to the table / box (hard rule: TABLE_CLEAR)
      reach[f]     True if finger f fully closed ends inside the object, i.e. closing it will touch.
    u_open / u_closed (N,6): other configurations (e.g. the pinch preshape) instead of the defaults.
    Only a filter: the exact decision is made in MuJoCo by Evaluator.evaluate()."""
    fm = finger_point_masks(hand)
    xo_t, Ro_t = torch.tensor(xo, dtype=F64), torch.tensor(Ro, dtype=F64)
    N = len(t)
    res = dict(open_clear=np.zeros(N), palm_clear=np.zeros(N), env_clear=np.zeros(N), minz=np.zeros(N),
               reach_depth={f: np.zeros(N) for f in ACT_OF}, reach={f: np.zeros(N, bool) for f in ACT_OF})
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        tt = torch.tensor(t[a:b], dtype=F64)
        RR = torch.tensor(R[a:b], dtype=F64)
        uo = torch.zeros(b - a, 6, dtype=F64)            # open, thumb turned out (yaw 0)
        uc = uo.clone()
        uc[:, 5] = torch.tensor(yaw[a:b], dtype=F64)       # closed, thumb at its planned yaw
        uc[:, :5] = torch.tensor(scene.U_HI[:5], dtype=F64)
        if u_open is not None:
            uo = torch.tensor(u_open[a:b], dtype=F64)
        if u_closed is not None:
            uc = torch.tensor(u_closed[a:b], dtype=F64)
        with torch.no_grad():
            pts = []
            for u in (uo, uc):
                Rb, xb = hand.fk(tt, RR, u)
                pts.append(xb[:, hand.pt_body] + (Rb[:, hand.pt_body] @ hand.pt_local[None, :, :, None])[..., 0])
            so, _ = field.query((pts[0] - xo_t) @ Ro_t)
            sc, _ = field.query((pts[1] - xo_t) @ Ro_t)
            env = pts[0][..., 2]
            for c, hh in boxes:
                qb = (pts[0] - torch.tensor(c, dtype=F64)).abs() - torch.tensor(hh, dtype=F64)
                env = torch.minimum(env, torch.relu(qb).norm(dim=-1) + torch.clamp(qb.amax(-1), max=0.0))
        res["open_clear"][a:b] = torch.where(fm["palm"], torch.full_like(so, 1.0), so).amin(-1).numpy()
        res["palm_clear"][a:b] = so[:, fm["palm"]].amin(-1).numpy()
        res["env_clear"][a:b] = env.amin(-1).numpy()
        res["minz"][a:b] = torch.minimum(pts[0][..., 2].amin(-1), pts[1][..., 2].amin(-1)).numpy()
        for f in ACT_OF:
            dep = sc[:, fm[f]].amin(-1)
            res["reach_depth"][f][a:b] = dep.numpy()        # < 0: the closed finger ends inside
            res["reach"][f][a:b] = (dep < 0).numpy()
    return res


def human_dev(T, R, t):
    """Palm position (mm) and orientation (deg) deviation from the human palm."""
    pc = t + R @ PALM_C
    cos_ang = np.clip((np.trace(T["R_h"].T @ R) - 1) / 2, -1, 1)
    return float(np.linalg.norm(pc - T["palm_world"]) * 1000), float(math.degrees(math.acos(cos_ang)))


# ============================================================================ exact evaluation (blocks 3, 2, 4)
def grasp_label(names):
    """Name of a contact set: power (palm + >= 4 fingers), five_finger, tripod (thumb, index,
    middle), else "<n>-finger[+palm]"."""
    f = [n for n in names if n != "palm"]
    if "palm" in names and len(f) >= 4:
        return "power"
    if len(f) == 5:
        return "five_finger"
    if f == ["thumb", "index", "middle"]:
        return "tripod"
    if f == ["thumb", "index"]:
        return "pinch"
    return f"{len(f)}-finger" + ("+palm" if "palm" in names else "")


class Evaluator:
    """Everything needed to turn a wrist pose into a checked plan, built once per process (each
    worker of the multiprocessing pool owns one).

    Holds: the physics scene (m, d, I) with the object at rest, the object SDF, the template, the
    torch hand (HullHand) and the check model (mc, dc, Ic: same scene, hand geoms report distances
    up to 12 mm)."""

    def __init__(self, template_path):
        """Build everything from the template JSON: configure the object (scene.configure), build
        and settle the scene, load / compute the SDF, the template targets, the torch hand and the
        check model."""
        with open(template_path) as f:
            tj = json.load(f)
        handle_to = tuple(tj["handle_to"]) if tj.get("handle_to") else None
        scene.configure(tj.get("object", "mug"), tj.get("mass"))
        self.m, self.d, self.I = scene.build()
        self.rest, self.geo = scene.analyse_object(self.m, self.d, self.I, handle_to=handle_to)
        q = self.I["obj_q"]
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[q:q + 7] = self.rest
        mujoco.mj_forward(self.m, self.d)
        self.xo, self.Ro = scene.obj_frame(self.d, self.I)
        self.field = load_field(self.m, self.d, self.I)
        self.T = load_template(template_path, self.field, self.geo, self.xo, self.Ro)
        self.hand = HullHand(scene.hand_only_model(), [LINK[n] for n in NAMES], pts_per_body=60)
        self.mc, self.dc, self.Ic = make_check_model()
        self.boxes = []          # obstacles besides the table (none: pick at A, place at B on the table)
        self.mass = float(self.I["mass0"])
        self.palm_body = mujoco.mj_name2id(self.mc, mujoco.mjtObj.mjOBJ_BODY, "h_hand_base_link")
        self.axes = object_axes(self.m, self.d, self.I)

    def _obj_local(self, link, p_world):
        """World point -> (object-frame point, point in the frame of hand link `link`) on the check model."""
        xo, Ro = scene.obj_frame(self.dc, self.Ic)
        bb = mujoco.mj_name2id(self.mc, mujoco.mjtObj.mjOBJ_BODY, "h_" + link)
        return (Ro.T @ (p_world - xo)).tolist(), (self.dc.xmat[bb].reshape(3, 3).T @ (p_world - self.dc.xpos[bb])).tolist()

    def _in_region(self, p_obj, cand, region):
        """Allowed contact place: the template region (side wall of a standing object)."""
        return in_region(p_obj, self.geo, region, self.field)

    def evaluate(self, cand):
        """Turn one candidate wrist pose into checked plans (blocks 3, 2, 4).

        cand: R (3x3), pos (3) wrist pose; u (6) with the preferred thumb yaw in u[5]; mode
        "pinch" (fingertips, no palm; names = the pinching fingers) or anything else = wrap (palm +
        thumb + index + every other finger that reaches); optional aim {finger: object point};
        allow_rim; source / id / meta for bookkeeping.
        Steps (wrap):
          1. thumb: set it opposite the fingers at the largest yaw where it does not touch
             (1.3 ... 0.4) and let its pitch close ("pitch"); (only with cand["thumb_lateral"]:
             first try turning it in by yaw onto the object, "closes by yaw")
          2. sweep_close() the fingers -> first-touch contacts; thumb, index and middle must touch
          3. palm: must be within 3 mm of the object (else it is not a wrap)
          4. _finish() for each contact-set variant (all fingers that reach / thumb+index+middle)
        Returns [(plan | None, reason)], one entry per variant."""
        mc, dc, Ic, T, geo, field = self.mc, self.dc, self.Ic, self.T, self.geo, self.field
        R, tpos, u = np.asarray(cand["R"]), np.asarray(cand["pos"]), np.asarray(cand["u"], dtype=np.float64)
        region = T.get("region")
        if region is not None and cand.get("allow_rim"):
            region = dict(region, allow_rim=True)
        req = cand.get("names")
        try_f = ["thumb", "index", "middle", "ring", "pinky"] if req is None else [n for n in req if n != "palm"]
        fbs = scene.finger_body_ids(mc)
        base = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, "h_thumb_proximal_base")
        if cand.get("mode") == "pinch":
            # fingertip pinch: the hand arrives in the "OK" preshape (thumb turned in and pre-curled,
            # index (+ middle) open); those fingers and the thumb pitch then close until they touch
            pf = ["thumb"] + [f for f in (req or ["thumb", "index"]) if f in ("index", "middle")]
            _pose(mc, dc, Ic, self.rest, R, tpos, u)
            do, de, _ = _dists(mc, dc, Ic, Ic["hand_bodies"])
            if do < -HARD_PEN:
                return [(None, "block 3: the open pinch hand is inside the object")]
            if de < TABLE_CLEAR:
                return [(None, f"table rule: the open pinch hand is closer than {TABLE_CLEAR * 1000:.0f} mm to the table")]
            warns = []
            if do < 0.0015:
                warns.append("open hand grazes the object")
            sw = {f: sweep_actuator(mc, dc, Ic, self.rest, R, tpos, u, ACT_OF[f],
                                    fbs[f] | ({base} if f == "thumb" else set())) for f in pf}
            miss = [f for f in pf if sw[f] is None]
            if miss:
                return [(None, "block 3: " + ",".join(miss) + " never touches")]
            return [self._finish(cand, R, tpos, u, sw, pf, pf, None, region, "pinch", warns)]
        # thumb: turning in (yaw) from the side may already press it onto the object -> it closes by
        # yaw ("lateral" thumb).  Otherwise turn it in to the candidate's yaw and close the pitch.
        # The thumb tip may first have to be bent down a little (pitch preset) so that turning in
        # lands it on the allowed surface (e.g. the mug body) and not on the rim.
        u = u.copy()
        thumb_yaw, thumb_mode, pitch_pre = None, "pitch", 0.0
        # a wrap keeps the thumb OPPOSITE the fingers (it closes by pitch, round the far side of the
        # object, like holding a cup); a thumb turned in sideways onto the object ("closes by yaw")
        # only for other grasps (cand["thumb_lateral"])
        for pp in ((0.0, 0.2, 0.4, 0.6) if cand.get("thumb_lateral") else ()):
            ub = np.zeros(6)
            ub[4] = pp
            ty = sweep_actuator(mc, dc, Ic, self.rest, R, tpos, ub, 5, fbs["thumb"] | {base})
            if ty is not None and self._in_region(ty["p_obj"], cand, region):
                thumb_yaw, thumb_mode, pitch_pre = ty, "yaw", pp
                break
        if thumb_mode == "yaw":
            u[5], u[4] = 0.0, pitch_pre
        else:
            # thumb opposed (yaw as large as possible) with its pitch open, NOT touching the object
            # at the grasp pose: the 'C' of the hand is slid onto the object (pre-rotated thumb) or
            # the thumb swings in there if that is clear; then the thumb pitch closes onto it.
            thumb_bodies = fbs["thumb"] | {base}
            chosen = None
            for yt in (1.3, 1.0, 0.7, 0.4):
                _pose(mc, dc, Ic, self.rest, R, tpos, np.array([0, 0, 0, 0, 0, yt]))
                do, de, _ = _dists(mc, dc, Ic, thumb_bodies)
                if do >= 0.002 and de >= 0.002:
                    chosen = yt
                    break
            if chosen is None:
                return [(None, "block 3: the thumb cannot be placed opposite (it would be inside the object)")]
            u[5] = chosen
        sw = sweep_close(mc, dc, Ic, self.rest, R, tpos, u, [f for f in try_f if f != "thumb" or thumb_mode == "pitch"])
        if "thumb" in try_f and thumb_mode == "yaw":
            sw["thumb"] = thumb_yaw
        if any(sw[f] is None for f in ("thumb", "index", "middle") if f in try_f):
            return [(None, "block 3: " + ",".join(f for f in ("thumb", "index", "middle") if f in try_f and sw[f] is None)
                     + " never touches")]
        reach = [f for f in try_f if sw[f] is not None]
        _pose(mc, dc, Ic, self.rest, R, tpos, np.array([0, 0, 0, 0, 0, u[5]]))
        dpalm, _, best = _dists(mc, dc, Ic, {self.palm_body})
        palm_touch = dpalm <= 0.003 and best is not None
        if not palm_touch:
            return [(None, "wrap: the palm does not touch the object")]
        palm_pt = self._obj_local("hand_base_link", best[1])
        # wrap: palm + every finger that reaches; also palm + thumb + index (+ middle) alone, so a
        # finger that only skims the rim / an edge can be left out
        variants = [reach]
        core = [f for f in ("thumb", "index", "middle") if f in reach]
        if core != reach:
            variants.append(core)
        return [self._finish(cand, R, tpos, u, sw, fingers, ["palm"] + fingers, palm_pt, region, thumb_mode)
                for fingers in variants]

    def _finish(self, cand, R, tpos, u, sw, fingers, names, palm_pt, region, thumb_mode="pitch", warns=None):
        """Checks and plan for one contact set.

        Rejects if thumb or index is missing, a finger comes within TABLE_CLEAR of the table while
        closing, or (template region "hard") a contact is outside the allowed region.  Then: contact
        angles u_contact, planned contacts
        (object point + link point per finger), thumb strategy (swing at the object / pre-rotated /
        closes by yaw), preshape (choose_preshape), forces (force_lp: one common squeeze torque per
        closing motor that holds every load incl. the 360 deg turn, SQUEEZE_SAFETY x if the motors
        can), approach (plan_approach + verify_approach).
        The table rule is hard everywhere.  Other mild failures (the force LP says the limits are too
        tight, the approach grazes the object by a few mm) give a plan with plan["warnings"]:
        simulation decides, and clean plans are ranked first.
        Returns (plan dict ready for scene.run_task, "ok") or (None, reason)."""
        mc, dc, Ic, T, geo, field = self.mc, self.dc, self.Ic, self.T, self.geo, self.field
        warns = list(warns or [])
        pinch = thumb_mode == "pinch"
        if "thumb" not in fingers or "index" not in fingers:
            return None, "block 3: thumb and index must both touch"
        if not pinch and len(fingers) < 3:
            return None, "wrap: palm + thumb + index + middle at least"
        env = min(sw[f]["env_min"] for f in fingers)
        if env < TABLE_CLEAR:
            return None, f"table rule: a finger comes within {TABLE_CLEAR * 1000:.0f} mm of the table while closing"
        # allowed contact region: a hard rule only if the template says so; by default a violation
        # is recorded and the plan is not accepted (ranked after the clean ones)
        viol = [f"{f}@h{(sw[f]['p_obj'][2] - geo['zmin']) / geo['H']:.2f}" for f in fingers
                if not self._in_region(sw[f]["p_obj"], cand, region)]
        if palm_pt is not None and "palm" in names and not self._in_region(palm_pt[0], cand, region):
            viol.append("palm")
        if viol and (region or {}).get("hard"):
            return None, "block 3: a contact outside the allowed region"
        u_c = u.copy()
        for f in ("index", "middle", "ring", "pinky", "thumb"):
            u_c[ACT_OF[f]] = sw[f]["u_c"] if f in fingers and sw[f]["act"] == ACT_OF[f] else 0.0
        if thumb_mode == "yaw":
            u_c[5] = sw["thumb"]["u_c"] if "thumb" in fingers else 0.0
            u_c[4] = u[4]                                   # thumb pitch preset, kept while it turns in
        planned = []
        if "palm" in names:
            planned.append(dict(link="hand_base_link", p_obj=palm_pt[0], p_link=palm_pt[1], finger="palm"))
        planned += [dict(link=sw[f]["link"], p_obj=sw[f]["p_obj"], p_link=sw[f]["p_link"], finger=f) for f in fingers]
        # thumb: turned out while approaching and swung round at the object if that is clear, otherwise
        # pre-rotated (the approach then has to slide the hand's 'C' onto the object).  A thumb that
        # closes by yaw approaches turned out.
        if pinch:
            ok_sw, yaw_pre = False, float(u[5])               # thumb turned in from the start
        else:
            ok_sw = True if thumb_mode == "yaw" else thumb_swing_clear(mc, dc, Ic, self.rest, R, tpos, 0.0, u[5])[0]
            yaw_pre = 0.0 if ok_sw else float(u[5])
        u_pre, delta = choose_preshape(mc, dc, Ic, self.rest, R, tpos, u_c, fingers, yaw_pre=yaw_pre)
        if u_pre is None:
            return None, "block 3: no finger opening clears the object"
        if thumb_mode == "yaw":
            u_pre[4] = u[4]                                 # approach with the thumb pitch preset
        if pinch:                                           # "OK" preshape: thumb pre-curled, index (+middle) open
            u_pre[4], u_pre[0] = min(u[4], u_c[4]), min(u[0], u_c[0])
            if "middle" in fingers:
                u_pre[1] = min(u[1], u_c[1])
        # block 2
        links = [c["link"] for c in planned]
        p_s = np.array([c["p_obj"] for c in planned])
        _, nn = field.query(torch.tensor(p_s))
        n_s = (nn / nn.norm(dim=-1, keepdim=True)).numpy()
        J = contact_jacobians(self.hand, tpos, R, u_c, links, [c["p_link"] for c in planned], self.Ro)
        rax = R[:, 2]                                   # the task turns the hand 360 deg about its z axis
        fm_ = sorted({sw[f]["act"] for f in fingers})   # closing motors: force mode in the task
        hm_ = [4] if thumb_mode == "yaw" else [5]       # the other thumb motor holds its angle
        flp = dict(rot_axis=rax, force_motors=fm_, hold_motors=hm_)
        mu_c = np.array([scene.mu_contact(ln) for ln in links])   # rubber finger pads, plastic palm
        # thumb opposition: angle between the thumb's contact normal and the mean normal of the other
        # fingers (180 deg = squeezing straight against them, like a toy-figure 'C' hand)
        k_th = [k for k, c in enumerate(planned) if c["finger"] == "thumb"]
        k_f = [k for k, c in enumerate(planned) if c["finger"] not in ("thumb", "palm")]
        opp = (math.degrees(math.acos(np.clip(n_s[k_th[0]] @ _unit(n_s[k_f].mean(0)), -1, 1)))
               if k_th and k_f else 0.0)
        F = force_lp(p_s, n_s, J, links, np.array(geo["com"]), self.mass, mu_c * 0.7, self.Ro, **flp)
        if not F["feasible"]:
            # the planning model (lower friction, x1.5 accelerations) says the limits are too tight:
            # still worth a simulation, with forces that BALANCE each other (equal torques would let
            # two fingers overpower the thumb and push the object out).  Retry without the margins.
            F = force_lp(p_s, n_s, J, links, np.array(geo["com"]), self.mass, mu_c, self.Ro,
                         tau_lim=scene.TLIM, s_a=1.0, **flp)
            if F["feasible"]:
                warns.append("force LP: holds only with full friction and no safety margin")
            else:
                F = force_lp(p_s, n_s, J, links, np.array(geo["com"]), 0.0, mu_c, self.Ro,
                             tau_lim=scene.TLIM, s_a=1.0, force_motors=fm_, hold_motors=hm_)   # squeeze balance only
                if not F["feasible"]:
                    return None, "block 2: the contacts cannot even squeeze the object in balance"
                warns.append("force LP: cannot balance every disturbance within the finger limits")
                F["alpha"] = 0.0      # the squeeze-only LP has no load: its alpha means nothing
                F["tau"] = list(np.asarray(F["tau"]) * 0.8 / max(1e-6, max(F["tau"])))   # firm, balanced
        for k, c in enumerate(planned):
            c["N"] = F["N"][k]
        # squeeze torques: the LP's common squeeze (holds SQUEEZE_SAFETY x every load if possible)
        tau = np.zeros(6)
        for f in fingers:
            j = sw[f]["act"]
            tau[j] = float(np.clip(F["tau"][j], 0.1, 0.8))
        pdev, rdev = human_dev(T, R, tpos)
        hum_err = {c["finger"]: float(np.linalg.norm(np.array(c["p_obj"]) - T["targets_obj"][c["finger"]])) * 1000
                   for c in planned if c["finger"] in T["targets_obj"]}
        aim = cand.get("aim") or {}
        plan = dict(
            source=cand.get("source", "?"), start=cand.get("id", -1),
            grasp_type=("wrap" if "palm" in names else "pinch") + str(len(fingers)),
            mode="pinch" if pinch else "wrap", label=grasp_label(names),
            grasp_h=float(np.mean([(sw[f]["p_obj"][2] - geo["zmin"]) / geo["H"] for f in fingers])),
            thumb_opp_deg=float(opp), opposed=bool(opp >= OPPOSED_MIN_DEG),
            cand_names=cand.get("names"),
            allow_more=bool(cand.get("allow_more")), allow_rim=bool(cand.get("allow_rim")),
            thumb_close="pitch" if pinch else thumb_mode,
            thumb_mode=("pinch, pre-curled" if pinch else "closes by yaw" if thumb_mode == "yaw" else
                        "swing at the object" if ok_sw else "pre-rotated"),
            meta=cand.get("meta", {}), palm_contact="palm" in names,
            violations=[f"contact outside the allowed region: {v}" for v in viol], warnings=warns,
            R=R.tolist(), pos=tpos.tolist(), u_opt=u.tolist(), u_contact=u_c.tolist(), u_pre=u_pre.tolist(),
            pre_open=delta, tau=tau.tolist(), fingers=fingers, contacts_planned=planned,
            contacts_aimed=[dict(link=LINK[n], p_obj=list(map(float, aim[n]))) for n in names if n in aim],
            human_points=[list(map(float, T["targets_obj"][n])) for n in names if n in T["targets_obj"]],
            stats=dict(palm_dev_mm=pdev, rot_dev_deg=rdev, human_err_mm=hum_err,
                       human_err_mean_mm=float(np.mean(list(hum_err.values()))) if hum_err else 0.0,
                       alpha=F["alpha"], N=F["N"], tau_req=F["tau"],
                       aim_err_mm={f: float(np.linalg.norm(np.array(sw[f]["p_obj"]) - np.asarray(aim[f]))) * 1000
                                   for f in fingers if f in aim},
                       first_touch={f: sw[f]["link"] for f in fingers}))
        # block 4: the whole path keeps TABLE_CLEAR from the table (hard), the right-hand directions
        env_c = TABLE_CLEAR
        cands = plan_approach(self.hand, field, self.xo, self.Ro, self.boxes, R, tpos, u_pre, None,
                              more_inserts=True, env_clear=env_c)
        tried = []
        for a in cands[:6]:
            plan.update(insert=a["insert"], retreat=a["retreat"])
            ok_, wo, we = verify_approach(mc, dc, Ic, self.rest, plan, env_clear=env_c)
            if ok_:
                plan["approach"] = dict(a, mj_clear_obj=wo, mj_clear_env=we)
                return plan, "ok"
            tried.append((min(wo, we - env_c), a, wo, we))
        # nothing clean: accept a path that only grazes (a few mm), flagged
        if not cands:
            cands = plan_approach(self.hand, field, self.xo, self.Ro, self.boxes, R, tpos, u_pre, None,
                                  more_inserts=True, obj_clear=-HARD_PEN, env_clear=env_c)
            for a in cands[:6]:
                plan.update(insert=a["insert"], retreat=a["retreat"])
                _, wo, we = verify_approach(mc, dc, Ic, self.rest, plan, env_clear=env_c)
                tried.append((min(wo, we - env_c), a, wo, we))
        if tried:
            _, a, wo, we = max(tried, key=lambda x: x[0])
            if wo >= -HARD_PEN and we >= env_c:
                plan.update(insert=a["insert"], retreat=a["retreat"], approach=dict(a, mj_clear_obj=wo, mj_clear_env=we))
                plan["warnings"].append(f"approach grazes (object {wo * 1000:.1f} mm, table {we * 1000:.1f} mm)")
                return plan, "ok"
        return None, "block 4: no approach without going into the object / table"
