"""Batched geometry in torch, for screening tens of thousands of hand poses at once.

TorchHand    forward kinematics of the MuJoCo Inspire hand (the SAME model the physics uses) and
             points on its collision geometry (convex-hull vertices, as MuJoCo collides hulls)
ObjectField  signed distance (+ normal) of the object on a grid, object frame, cached on disk

Adapted from grasp_opt (grasp_optimizer.TorchHand / ObjectField, demo_grasp.HullHand); not imported
from there so that grasp_opt can change independently.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

from . import hand as H

F64 = torch.float64
FINGER_BODIES = {"index": ["index_proximal", "index_intermediate"],
                 "middle": ["middle_proximal", "middle_intermediate"],
                 "ring": ["ring_proximal", "ring_intermediate"],
                 "pinky": ["pinky_proximal", "pinky_intermediate"],
                 "thumb": ["thumb_proximal", "thumb_intermediate", "thumb_distal"]}
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def _skew(k):
    z = torch.zeros_like(k[..., 0])
    return torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1),
                        torch.stack([k[..., 2], z, -k[..., 0]], -1),
                        torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)


class TorchHand:
    """Batched forward kinematics of the hand (hinge joints below the base body) + surface points.

    fk(t, R, u): base pose (t (B,3), R (B,3,3)) and actuated u (B,6) -> body rotations (B,nb,3,3)
    and positions (B,nb,3).  points(t, R, u) -> (B, P, 3) all surface points.
    Masks over the flat point array: finger[f], palm (whole hand_base_link), plate (the palm plate:
    points of hand_base_link facing +x of the hand frame, between 5 and 13 cm along the fingers)."""

    def __init__(self, pts_per_body=40, seed=0):
        m = H.hand_model()
        self.m = m
        self.nb = m.nbody
        self.parent = m.body_parentid.copy()
        self.pos = torch.tensor(m.body_pos, dtype=F64)
        Rc = np.zeros((m.nbody, 9))
        for b in range(m.nbody):
            mujoco.mju_quat2Mat(Rc[b], m.body_quat[b])
        self.Rc = torch.tensor(Rc.reshape(-1, 3, 3))
        self.base = m.body("base").id
        self.hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.body_hinge = {int(m.jnt_bodyid[j]): k for k, j in enumerate(self.hinges)}
        self.axis = {b: torch.tensor(m.jnt_axis[self.hinges[k]], dtype=F64) for b, k in self.body_hinge.items()}
        names = [m.joint(j).name for j in self.hinges]
        # coupled joints: q_all = A u + c (MJCF joint equalities)
        A = np.zeros((len(names), len(H.DRIVEN)))
        c = np.zeros(len(names))
        for k, n in enumerate(H.DRIVEN):
            A[names.index(n), k] = 1.0
        for e in range(m.neq):
            j1, j2 = names.index(m.joint(m.eq_obj1id[e]).name), names.index(m.joint(m.eq_obj2id[e]).name)
            A[j1] = m.eq_data[e][1] * A[j2]
            c[j1] = m.eq_data[e][0]
        self.A, self.c = torch.tensor(A), torch.tensor(c)
        self._sample_points(pts_per_body, seed)

    def fk(self, t, Rw, u):
        B = t.shape[0]
        q = u @ self.A.T + self.c
        Rs, xs = [None] * self.nb, [None] * self.nb
        eye = torch.eye(3, dtype=t.dtype)
        for b in range(1, self.nb):
            if b == self.base:
                Rb, xb = Rw, t
            else:
                p = self.parent[b]
                Rb = Rs[p] @ self.Rc[b]
                xb = xs[p] + Rs[p] @ self.pos[b]
                if b in self.body_hinge:
                    ang = q[:, self.body_hinge[b]]
                    K = _skew(self.axis[b]).expand(B, 3, 3)
                    s, ct = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
                    Rb = Rb @ (eye + s * K + (1 - ct) * (K @ K))
            Rs[b], xs[b] = Rb, xb
        Rs[0], xs[0] = eye.expand(B, 3, 3), torch.zeros_like(t)
        return torch.stack(Rs, 1), torch.stack(xs, 1)

    def points(self, t, Rw, u):
        Rb, xb = self.fk(t, Rw, u)
        return xb[:, self.pt_body] + (Rb[:, self.pt_body] @ self.pt_local[None, :, :, None])[..., 0]

    def _sample_points(self, n, seed):
        """Convex-hull vertices (+ outward normals) of every collision geom, per body, reduced to n
        points (2n for the palm) by farthest point sampling."""
        m = self.m
        rng = np.random.default_rng(seed)
        per = {}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = int(m.geom_bodyid[g])
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            Rg, pg = Rg.reshape(3, 3), m.geom_pos[g]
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
                            for cc in g1:
                                v = np.zeros(3)
                                v[ax], v[o[0]], v[o[1]] = sgn, a, cc
                                nn = np.zeros(3)
                                nn[ax] = sgn
                                P.append(v * sz)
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
        palm = m.body("hand_base_link").id
        bodies, pts, nrm = [], [], []
        for b, lst in per.items():
            P = np.vstack([p for p, _ in lst])
            N = np.vstack([q for _, q in lst])
            nb = 2 * n if b == palm else n
            if len(P) > nb:
                idx = [int(rng.integers(len(P)))]
                dmin = np.linalg.norm(P - P[idx[0]], axis=1)
                for _ in range(nb - 1):
                    idx.append(int(dmin.argmax()))
                    dmin = np.minimum(dmin, np.linalg.norm(P - P[idx[-1]], axis=1))
                P, N = P[idx], N[idx]
            bodies.append(np.full(len(P), b))
            pts.append(P)
            nrm.append(N)
        self.pt_body = torch.tensor(np.concatenate(bodies))
        self.pt_local = torch.tensor(np.vstack(pts))
        self.pt_nrm = torch.tensor(np.vstack(nrm))
        bid = self.pt_body.numpy()
        self.finger = {f: torch.tensor(np.isin(bid, [m.body(x).id for x in FINGER_BODIES[f]])) for f in FINGERS}
        self.palm = torch.tensor(bid == palm)
        self.thumb_end = torch.tensor(np.isin(bid, [m.body(x).id for x in ("thumb_intermediate", "thumb_distal")]))
        # palm plate, in the hand frame at u = 0 (base = identity)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        Rb = d.xmat[palm].reshape(3, 3)
        sel = np.zeros(len(bid), bool)
        k = np.where(bid == palm)[0]
        Pw = d.xpos[palm] + self.pt_local[k].numpy() @ Rb.T
        Nw = self.pt_nrm[k].numpy() @ Rb.T
        sel[k] = (Nw[:, 0] > 0.8) & (Pw[:, 2] > 0.05) & (Pw[:, 2] < 0.13)
        self.plate = torch.tensor(sel)
        # a dense grid on the palm plate, in the hand frame H (the plate moves with the base): the
        # hull vertices alone are ~2 cm apart there, too coarse to keep a 3 mm palm gap
        P = Pw[sel[k]]
        ys = np.linspace(P[:, 1].min(), P[:, 1].max(), 7)
        zs = np.linspace(P[:, 2].min(), P[:, 2].max(), 11)
        Y, Z = np.meshgrid(ys, zs)
        self.plate_H = torch.tensor(np.stack([np.full(Y.size, P[:, 0].max()), Y.ravel(), Z.ravel()], 1))


class ObjectField:
    """Signed distance + outward normal of the object (union of its convex collision parts) on a
    grid in the object frame; query with torch.grid_sample.  The object is treated as SOLID
    (cavities closed slice by slice), as a hand sampled every ~1 cm could slip through thin walls
    unnoticed.  Cached as <cache_dir>/sdf.npz."""

    def __init__(self, parts, res=128, margin=0.06, cache_dir=None):
        path = os.path.join(cache_dir, "sdf.npz") if cache_dir else None
        if path and os.path.exists(path):
            z = np.load(path)
            self.grid, self.lo, self.hi = torch.tensor(z["grid"]), torch.tensor(z["lo"]), torch.tensor(z["hi"])
            return
        from scipy.ndimage import binary_fill_holes, distance_transform_edt
        parts = [np.asarray(p, float) for p in parts]
        hulls = [ConvexHull(P) for P in parts]
        lo = np.vstack(parts).min(0) - margin
        hi = np.vstack(parts).max(0) + margin
        xs = [np.linspace(lo[i], hi[i], res) for i in range(3)]
        step = (hi - lo) / (res - 1)
        sdf = np.full((res, res, res), np.inf)            # [z, y, x]
        band = int(np.ceil(0.02 / step.min())) + 1
        for P, h in zip(parts, hulls):
            i0 = np.maximum(np.floor((P.min(0) - lo) / step).astype(int) - band, 0)
            i1 = np.minimum(np.ceil((P.max(0) - lo) / step).astype(int) + band, res - 1) + 1
            Z, Y, X = np.meshgrid(xs[2][i0[2]:i1[2]], xs[1][i0[1]:i1[1]], xs[0][i0[0]:i1[0]], indexing="ij")
            pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
            eq = h.equations
            val = np.empty(len(pts))
            ck = max(1000, int(2e7 // len(eq)))
            for k in range(0, len(pts), ck):
                val[k:k + ck] = (pts[k:k + ck] @ eq[:, :3].T + eq[:, 3]).max(1)
            sub = sdf[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]]
            np.minimum(sub, val.reshape(sub.shape), out=sub)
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
        self.grid = torch.tensor(np.concatenate([sdf[None], n], 0)[None])
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(path, grid=self.grid.numpy(), lo=lo, hi=hi)

    def query(self, p):
        """p (...,3) object frame -> sdf (...), normal (...,3)."""
        shp = p.shape[:-1]
        g = 2 * (p.reshape(1, -1, 1, 1, 3) - self.lo) / (self.hi - self.lo) - 1
        out = torch.nn.functional.grid_sample(self.grid, g, align_corners=True, padding_mode="border")
        out = out.reshape(4, -1).T.reshape(*shp, 4)
        return out[..., 0], out[..., 1:]
