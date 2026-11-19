"""Grasp optimizer, built like dex-retargeting's PositionOptimizer but with object-based costs.

dex-retargeting (src/dex_retargeting/optimizer.py):
    variables  q (finger joints, optional 6 dummy wrist joints), mimic joints from an adaptor
    cost       huber(robot link positions - human keypoints) + smoothness to the last q
    gradient   torch autograd of the cost w.r.t. link positions x pinocchio link Jacobians
    solver     nlopt SLSQP, joint limits as bounds, warm start from the last frame
Here:
    variables  wrist position t (3), wrist rotation r (3, rotation vector on top of a start
               rotation), 6 actuated finger joints u; the 6 mimic joints follow (MJCF polycoef)
    cost       sum of weighted terms (see GraspCost.energy): contact links touch the surface,
               no penetration, forces balance (force closure), contacts in the allowed region,
               hand above the table
    gradient   torch autograd through a torch forward kinematics of the SAME MuJoCo hand model
               used in the physics check (so the optimizer and the simulator agree exactly)
    solver     batched Adam from many start poses at once (one SLSQP per start would also work,
               but hundreds of starts are needed because grasping has many local minima),
               joint limits by projection
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

from scene import ACTUATED

# ----------------------------------------------------------------------------- kinematics


def _skew(k):
    z = torch.zeros_like(k[..., 0])
    return torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1),
                        torch.stack([k[..., 2], z, -k[..., 0]], -1),
                        torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)


def rotvec_to_mat(r):
    th = r.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    K = _skew(r / th)
    th = th[..., None]
    eye = torch.eye(3, dtype=r.dtype).expand(K.shape)
    return eye + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


class TorchHand:
    """Batched forward kinematics of a MuJoCo hand model (hinge joints only below the free base).

    Also holds point samples on the collision geometry of every body (for penetration), and the
    'pad' points of the links that are allowed to make contact."""

    def __init__(self, m: mujoco.MjModel, contact_links, pts_per_body=40, seed=0):
        self.m = m
        self.nb = m.nbody
        self.parent = m.body_parentid.copy()
        self.pos = torch.tensor(m.body_pos, dtype=torch.float64)
        Rc = np.zeros((m.nbody, 9))
        for b in range(m.nbody):
            mujoco.mju_quat2Mat(Rc[b], m.body_quat[b])
        self.Rc = torch.tensor(Rc.reshape(-1, 3, 3))
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        # one hinge per finger body; full joint vector order = model joint order (skip the free joint)
        self.hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.body_hinge = {int(m.jnt_bodyid[j]): k for k, j in enumerate(self.hinges)}
        self.axis = {b: torch.tensor(m.jnt_axis[self.hinges[k]], dtype=torch.float64) for b, k in self.body_hinge.items()}
        names = [m.joint(j).name for j in self.hinges]
        # mimic: q_full = A u + c   (actuated -> all hinges)
        A = np.zeros((len(names), len(ACTUATED)))
        c = np.zeros(len(names))
        for k, n in enumerate(ACTUATED):
            A[names.index(n), k] = 1.0
        for e in range(m.neq):
            j1, j2 = names.index(m.joint(m.eq_obj1id[e]).name), names.index(m.joint(m.eq_obj2id[e]).name)
            c0, c1 = m.eq_data[e][0], m.eq_data[e][1]
            A[j1] = c1 * A[j2]
            c[j1] = c0
        self.A, self.c = torch.tensor(A), torch.tensor(c)
        lim = np.array([m.jnt_range[m.joint(n).id] for n in ACTUATED])
        self.u_lo, self.u_hi = torch.tensor(lim[:, 0]), torch.tensor(lim[:, 1])
        self._sample_points(pts_per_body, seed)
        self._pads(contact_links)

    def fk(self, t, Rw, u):
        """t (B,3), Rw (B,3,3), u (B,6) -> R (B,nb,3,3), x (B,nb,3) in world."""
        B = t.shape[0]
        q = u @ self.A.T + self.c
        Rs = [None] * self.nb
        xs = [None] * self.nb
        for b in range(1, self.nb):
            if b == self.base:
                Rb, xb = Rw, t
            else:
                p = self.parent[b]
                Rb = Rs[p] @ self.Rc[b]
                xb = xs[p] + (Rs[p] @ self.pos[b])
                if b in self.body_hinge:
                    ang = q[:, self.body_hinge[b]]
                    K = _skew(self.axis[b]).expand(B, 3, 3)
                    s, cth = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
                    Rb = Rb @ (torch.eye(3, dtype=t.dtype) + s * K + (1 - cth) * (K @ K))
            Rs[b], xs[b] = Rb, xb
        Rs[0] = torch.eye(3, dtype=t.dtype).expand(B, 3, 3)
        xs[0] = torch.zeros_like(t)
        return torch.stack(Rs, 1), torch.stack(xs, 1)

    def _sample_points(self, n, seed):
        """Surface points of every collision geom, in its body frame (farthest point subsampled)."""
        m = self.m
        rng = np.random.default_rng(seed)
        per_body = {}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = int(m.geom_bodyid[g])
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            Rg = Rg.reshape(3, 3)
            typ, sz = m.geom_type[g], m.geom_size[g]
            if typ == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                P = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            elif typ == mujoco.mjtGeom.mjGEOM_BOX:
                g1 = np.linspace(-1, 1, 4)
                P = np.array([[a, b_, c_] for a in g1 for b_ in g1 for c_ in g1
                              if max(abs(a), abs(b_), abs(c_)) == 1.0]) * sz
            elif typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
                th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                P = np.concatenate([np.stack([sz[0] * np.cos(th), sz[0] * np.sin(th), np.full(12, h)], 1)
                                    for h in (-sz[1], 0, sz[1])])
            else:
                continue
            per_body.setdefault(b, []).append(m.geom_pos[g] + P @ Rg.T)
        self.body_pts = {}
        for b, lst in per_body.items():
            P = np.vstack(lst)
            if len(P) > n:   # farthest point sampling
                idx = [int(rng.integers(len(P)))]
                dmin = np.linalg.norm(P - P[idx[0]], axis=1)
                for _ in range(n - 1):
                    idx.append(int(dmin.argmax()))
                    dmin = np.minimum(dmin, np.linalg.norm(P - P[idx[-1]], axis=1))
                P = P[idx]
            self.body_pts[b] = torch.tensor(P)
        self.pt_body = torch.cat([torch.full((len(P),), b) for b, P in self.body_pts.items()])
        self.pt_local = torch.cat(list(self.body_pts.values()))

    def _pads(self, contact_links):
        """Pad points of each contact link: the points on the side that faces the grasp.
        Fingers + palm: the palm side (+x of the base frame at q=0).  Thumb: towards the middle
        finger tip in a pinch-like pose."""
        m = self.m
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        palm = np.array([1.0, 0, 0])
        dq = d.qpos.copy()
        for n, v in zip(ACTUATED, [0.6, 0.6, 0.6, 0.6, 0.3, 1.1]):
            dq[m.jnt_qposadr[m.joint(n).id]] = v
        d2 = mujoco.MjData(m)
        d2.qpos[:] = dq
        mujoco.mj_forward(m, d2)
        self.pads = []
        for name in contact_links:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            P = self.body_pts[b].numpy()
            if name.startswith("thumb"):
                mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "middle_intermediate")
                w = d2.xpos[mid] - d2.xpos[b]
                dirl = d2.xmat[b].reshape(3, 3).T @ (w / np.linalg.norm(w))
            else:
                dirl = d.xmat[b].reshape(3, 3).T @ palm
            if name == "hand_base_link":
                # palm plate only (base frame = world here): not the wrist cylinder, not the back
                Pw = d.xpos[b] + P @ d.xmat[b].reshape(3, 3).T
                sel = P[(Pw[:, 2] > 0.05) & (Pw[:, 2] < 0.13) & (Pw[:, 0] > 0.012)]
                self.pads.append((b, torch.tensor(sel)))
                continue
            s = (P - P.mean(0)) @ dirl
            sel = P[s >= 0.5 * s.max()]
            self.pads.append((b, torch.tensor(sel)))


# ----------------------------------------------------------------------------- object field


class ObjectField:
    """Signed distance + outward normal of the object (union of its convex collision parts),
    on a grid in the object frame, sampled with torch.grid_sample (differentiable)."""

    def __init__(self, parts, res=128, margin=0.06):
        from scipy.ndimage import distance_transform_edt
        hulls = [ConvexHull(P) for P in parts]
        lo = np.vstack(parts).min(0) - margin
        hi = np.vstack(parts).max(0) + margin
        xs = [np.linspace(lo[i], hi[i], res) for i in range(3)]
        step = (hi - lo) / (res - 1)
        sdf = np.full((res, res, res), np.inf)            # [z, y, x]
        # convex part: max over its face planes (exact on the faces, a lower bound outside near edges).
        # Only evaluated in the part's bounding box + 2 cm: farther away the distance transform
        # below gives the value anyway (this was ~2 min for a 25 cm object with all 2M points).
        band = int(np.ceil(0.02 / step.min())) + 1        # cells: identical to the full evaluation within 2 cm
        for P, h in zip(parts, hulls):
            i0 = np.maximum(np.floor((P.min(0) - lo) / step).astype(int) - band, 0)
            i1 = np.minimum(np.ceil((P.max(0) - lo) / step).astype(int) + band, res - 1) + 1
            Z, Y, X = np.meshgrid(xs[2][i0[2]:i1[2]], xs[1][i0[1]:i1[1]], xs[0][i0[0]:i1[0]], indexing="ij")
            pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
            eq = h.equations
            val = np.empty(len(pts))
            ck = max(1000, int(2e7 // len(eq)))             # ~160 MB per block whatever the face count
            for k in range(0, len(pts), ck):
                val[k:k + ck] = (pts[k:k + ck] @ eq[:, :3].T + eq[:, 3]).max(1)
            sub = sdf[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]]
            np.minimum(sub, val.reshape(sub.shape), out=sub)
        # Planning treats the object as SOLID: thin walls (a hollow mug has ~4 mm walls) let a hand
        # sampled with points every ~1 cm slice through the wall unnoticed, while MuJoCo collides the
        # whole volumes.  Fill each horizontal slice (closes the cup cavity), then take true distances
        # (Euclidean distance transform) inside the solid and to it outside.
        from scipy.ndimage import binary_fill_holes
        occ = sdf < 0
        for z in range(res):
            occ[z] = binary_fill_holes(occ[z])
        samp = (step[2], step[1], step[0])
        d_in = distance_transform_edt(occ, sampling=samp)
        d_out = distance_transform_edt(~occ, sampling=samp)
        sdf = np.where(occ, -np.maximum(d_in - 0.5 * step.min(), 0.0), np.minimum(np.maximum(sdf, 0.0), d_out))
        gz, gy, gx = np.gradient(sdf, step[2], step[1], step[0])
        n = np.stack([gx, gy, gz], 0)
        n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-9
        self.grid = torch.tensor(np.concatenate([sdf[None], n], 0)[None])   # (1,4,D,H,W)
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)

    def query(self, p):
        """p (...,3) object frame -> sdf (...), normal (...,3)."""
        shp = p.shape[:-1]
        g = 2 * (p.reshape(1, -1, 1, 1, 3) - self.lo) / (self.hi - self.lo) - 1
        out = torch.nn.functional.grid_sample(self.grid, g, align_corners=True, padding_mode="border")
        out = out.reshape(4, -1).T.reshape(*shp, 4)
        return out[..., 0], out[..., 1:]


# ----------------------------------------------------------------------------- cost


class GraspCost:
    W = dict(dist=1e4, pen=1e5, fc=1.0, region=1e4, table=1e5, com=3e3, env=1e5)

    def __init__(self, hand: TorchHand, field: ObjectField, obj_pos, obj_R, geo, contact_masks, boxes=()):
        self.hand, self.field = hand, field
        self.xo = torch.tensor(obj_pos)
        self.Ro = torch.tensor(obj_R)
        self.geo = geo
        self.com = torch.tensor(geo["com"], dtype=torch.float64)
        self.masks = contact_masks     # (B, n_contact_links) 1 = this link must touch
        # obstacles: world axis-aligned boxes (centre, half size) the hand must keep 3 mm away from
        self.boxes = [(torch.tensor(c, dtype=torch.float64), torch.tensor(h, dtype=torch.float64)) for c, h in boxes]

    def to_obj(self, p):
        return (p - self.xo) @ self.Ro

    def contact_forces(self, lam_raw):
        """Per-contact force magnitudes (>= 0.2, mean 1 over the active contacts)."""
        M = self.masks
        lam = (torch.nn.functional.softplus(lam_raw) + 0.2) * M
        return lam * M.sum(-1, keepdim=True) / lam.sum(-1, keepdim=True)

    def energy(self, t, r, R0, u, lam_raw=None, detail=False):
        Rw = R0 @ rotvec_to_mat(r)
        Rb, xb = self.hand.fk(t, Rw, u)
        h = self.hand
        # all surface points -> penetration + table
        P = xb[:, h.pt_body] + (Rb[:, h.pt_body] @ h.pt_local[None, :, :, None])[..., 0]
        sdf, _ = self.field.query(self.to_obj(P))
        E_pen = (torch.relu(-sdf + 0.001) ** 2).sum(-1)
        E_tab = (torch.relu(0.002 - P[..., 2]) ** 2).sum(-1)
        E_env = torch.zeros_like(E_tab)
        for c, hh in self.boxes:
            qb = (P - c).abs() - hh
            sdb = torch.relu(qb).norm(dim=-1) + torch.clamp(qb.amax(-1), max=0.0)
            E_env = E_env + (torch.relu(0.003 - sdb) ** 2).sum(-1)
        # contact links: soft-closest pad point to the surface
        cps, ds, ns, locs = [], [], [], []
        for b, pad in h.pads:
            Q = xb[:, b, None] + (Rb[:, b, None] @ pad[None, :, :, None])[..., 0]
            Qo = self.to_obj(Q)
            s, _ = self.field.query(Qo)
            w = torch.softmax(-s.abs() / 0.002, -1)
            cp = (w[..., None] * Qo).sum(1)
            locs.append((w[..., None] * pad[None]).sum(1))   # same point in the link frame
            dist, nrm = self.field.query(cp)
            cps.append(cp)
            ds.append(dist)
            ns.append(nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-9))
        cp, dist, nrm = torch.stack(cps, 1), torch.stack(ds, 1), torch.stack(ns, 1)
        M = self.masks
        E_dist = (M * dist ** 2).sum(-1)
        # force closure: pushes along -normal at the contacts must cancel (net force and torque = 0).
        # Each contact gets its own force magnitude lam (optimised too): a thumb can push as hard as
        # two fingers together.  With equal unit forces only a 120 deg arrangement would balance.
        lam = self.contact_forces(torch.zeros_like(M) if lam_raw is None else lam_raw)
        f = (lam[..., None] * nrm).sum(1)
        tau = (lam[..., None] * torch.cross(cp - self.com, nrm, dim=-1)).sum(1) / 0.05
        E_fc = (f ** 2).sum(-1) + (tau ** 2).sum(-1)
        # allowed region (mug body: height band, not the handle side, near the body radius)
        g = self.geo
        rel = cp[..., :2] - torch.tensor(g["center"], dtype=torch.float64)
        hgt = (cp[..., 2] - g["zmin"]) / g["H"]
        rad = rel.norm(dim=-1)
        cosh = (rel @ torch.tensor(g["handle_dir"], dtype=torch.float64)) / (rad + 1e-9)
        out = (torch.relu(0.15 - hgt) + torch.relu(hgt - 0.9)) * g["H"] \
            + torch.relu(cosh - math.cos(math.radians(55))) * 0.05 + torch.relu(rad - g["R"] - 0.008)
        E_reg = (M * out ** 2).sum(-1)
        # gravity: grasp close to the centre of mass, so lifting does not twist the object out of
        # the fingers (force closure alone says nothing about the gravity torque)
        cbar = (M[..., None] * cp).sum(1) / M.sum(-1, keepdim=True)
        E_com = ((cbar - self.com) ** 2).sum(-1)
        W = self.W
        E = W["dist"] * E_dist + W["pen"] * E_pen + W["fc"] * E_fc + W["region"] * E_reg + W["table"] * E_tab \
            + W["com"] * E_com + W["env"] * E_env
        if not detail:
            return E
        pen_depth = torch.relu(-sdf).amax(-1)
        return E, dict(dist=E_dist, pen=E_pen, fc=E_fc, region=E_reg, table=E_tab, com=E_com,
                       max_contact_gap=(M * dist.abs()).amax(-1), pen_depth=pen_depth,
                       min_z=P[..., 2].amin(-1), contact_pts=cp, lam=lam, env=E_env,
                       contact_surface=cp - dist[..., None] * nrm,      # projected onto the object
                       contact_local=torch.stack(locs, 1))


def optimize(cost: GraspCost, t0, R0, u0, iters=300, lr=(2e-3, 1e-2, 2e-2), noise_iters=100, seed=0, log=None):
    """Batched Adam from many starts.  Returns final t, r, u (detached) and the cost details."""
    torch.manual_seed(seed)
    t = t0.clone().requires_grad_(True)
    r = (1e-4 * torch.randn_like(t0)).requires_grad_(True)
    u = u0.clone().requires_grad_(True)
    lam = torch.zeros_like(cost.masks).requires_grad_(True)
    opt = torch.optim.Adam([dict(params=[t], lr=lr[0]), dict(params=[r], lr=lr[1]), dict(params=[u], lr=lr[2]),
                            dict(params=[lam], lr=5e-2)])
    for k in range(iters):
        opt.zero_grad()
        E = cost.energy(t, r, R0, u, lam)
        E.sum().backward()
        opt.step()
        with torch.no_grad():
            u.clamp_(cost.hand.u_lo, cost.hand.u_hi)
            if k < noise_iters:   # a little exploration early on (escapes poor starts)
                s = 1 - k / noise_iters
                t.add_(2e-4 * s * torch.randn_like(t))
                r.add_(4e-3 * s * torch.randn_like(r))
        if log is not None and (k % 50 == 0 or k == iters - 1):
            log(k, E.detach())
    with torch.no_grad():
        E, det = cost.energy(t, r, R0, u, lam, detail=True)
    return t.detach(), r.detach(), u.detach(), E, det
