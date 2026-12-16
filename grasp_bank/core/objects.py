"""Object model for the grasp bank: mesh, mass properties, rotational symmetry, stable resting poses.

Nothing is assumed about the object's shape.  There is no built-in "standing" or "lying": the poses
in which the object can rest on a flat table are computed from its convex hull and centre of mass,
and the symmetries are detected from the surface.  A cylinder simply turns out to have two classes
of resting poses (on an end face, on its side) and a continuous symmetry about its axis.

Object folder (objects/<name>/):
    model.obj                visual mesh (also used for the mass properties when it is closed)
    model_collision_*.obj    convex parts used by the physics (default: the visual mesh)
    info.json                mass [kg] (required), rgba, material (optional)

Frames: everything here is in the OBJECT frame O (the frame of the mesh files).
A resting pose is described by `down`, the unit vector of O that points into the table
(= the outward normal of the face it rests on), plus a free rotation about the vertical.
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OBJECTS_DIR = os.path.join(os.path.dirname(HERE), "objects")


# ----------------------------------------------------------------------------------------- mesh
def load_obj(path):
    """Vertices (n,3) and triangles (m,3) of an OBJ file (polygons fanned into triangles)."""
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(V, float), np.asarray(F, int)


def is_closed(F):
    """Every edge shared by exactly two triangles (a watertight surface)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt == 2))


def mass_properties(V, F):
    """Volume, centre and inertia per unit density of a closed, outward oriented triangle mesh."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0           # signed tetra volumes (origin, a, b, c)
    vol = v.sum()
    if vol < 0:                                                  # inward oriented
        v, vol = -v, -vol
    com = (v[:, None] * (a + b + c)).sum(0) / (4.0 * vol)
    s = a + b + c
    # second moment of each tetra about the origin: v/20 (aa' + bb' + cc' + ss')
    C = (v[:, None, None] / 20.0 * (np.einsum("ni,nj->nij", a, a) + np.einsum("ni,nj->nij", b, b)
                                    + np.einsum("ni,nj->nij", c, c) + np.einsum("ni,nj->nij", s, s))).sum(0)
    C = C - vol * np.outer(com, com)                             # about the centre
    I = np.trace(C) * np.eye(3) - C
    return float(vol), com, I


def sample_surface(V, F, n, rng):
    """n points uniformly on the triangle surface."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = rng.choice(len(F), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[k] + (s * (1 - r2))[:, None] * b[k] + (s * r2)[:, None] * c[k]


def rot(axis, ang):
    """Rotation matrix about a unit axis by ang [rad]."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def rot_between(a, b):
    """Smallest rotation taking unit vector a onto unit vector b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.clip(a @ b, -1, 1))
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    return rot(axis, math.acos(c))


# ------------------------------------------------------------------------------------- symmetry
@dataclass
class Symmetry:
    """Proper rotations about the centre of mass that map the surface onto itself.
    continuous: axes with symmetry under ANY angle (bodies of revolution)
    discrete:   (axis, k) with symmetry under multiples of 360/k deg"""
    continuous: list = field(default_factory=list)
    discrete: list = field(default_factory=list)

    def describe(self):
        out = [f"xoay tự do quanh trục {np.round(a, 3).tolist()}" for a in self.continuous]
        out += [f"xoay {360 // k}° quanh trục {np.round(a, 3).tolist()} (bậc {k})" for a, k in self.discrete]
        return out or ["không đối xứng"]

    def discrete_group(self, max_size=200):
        """Finite group generated by the discrete rotations (continuous ones are handled analytically)."""
        G = [np.eye(3)]
        gens = [rot(a, 2 * math.pi / k) for a, k in self.discrete]
        changed = True
        while changed and len(G) < max_size:
            changed = False
            for g in list(G):
                for h in gens:
                    p = h @ g
                    if not any(np.abs(p - q).max() < 1e-6 for q in G):
                        G.append(p)
                        changed = True
        return G

    def same_direction(self, u, v, tol=1e-3):
        """Is there a symmetry rotation taking direction u onto direction v?"""
        if len(self.continuous) >= 2:                  # sphere-like: every direction is equivalent
            return True
        for D in self.discrete_group():
            w = D @ u
            if self.continuous:
                # a rotation about the continuous axis a reaches every direction with the same a-component
                if abs(w @ self.continuous[0] - v @ self.continuous[0]) < tol:
                    return True
            elif np.abs(w - v).max() < tol:
                return True
        return False


def detect_symmetry(V, F, com, axes, scale, n=3000, seed=0):
    """Test rotations about candidate axes through the centre of mass: the rotated surface sample
    must lie on the surface (mean nearest-neighbour distance to a second, independent sample about
    as small as between two samples of the unrotated surface)."""
    rng = np.random.default_rng(seed)
    A = sample_surface(V, F, n, rng) - com
    B = sample_surface(V, F, n, rng) - com
    tree = cKDTree(B)
    base = tree.query(A)[0].mean()
    tol = max(1.5 * base, 0.004 * scale)

    def same(R):
        return tree.query(A @ R.T)[0].mean() < tol

    sym = Symmetry()
    for a in axes:
        if any(abs(abs(a @ b) - 1) < 1e-3 for b in sym.continuous + [x for x, _ in sym.discrete]):
            continue
        # with a continuous axis c, one discrete axis perpendicular to c generates all the others
        if any(abs(a @ c) < 1e-3 and any(abs(x @ c) < 1e-3 for x, _ in sym.discrete) for c in sym.continuous):
            continue
        if all(same(rot(a, math.radians(t))) for t in (23.0, 67.0, 131.0, 199.0, 277.0)):
            sym.continuous.append(a)
            continue
        for k in range(12, 1, -1):
            if same(rot(a, 2 * math.pi / k)):
                sym.discrete.append((a, k))
                break
    return sym


def candidate_axes(I, hull_faces):
    """Principal axes of inertia, plus the normals of the biggest hull faces and their pairwise
    cross products (when principal moments are equal, e.g. a cube, the eigenvectors are arbitrary)."""
    w, vec = np.linalg.eigh(I)
    axes = [vec[:, i] for i in range(3)]
    big = sorted(hull_faces, key=lambda f: -f["area"])[:6]
    axes += [f["normal"] for f in big]
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            c = np.cross(big[i]["normal"], big[j]["normal"])
            if np.linalg.norm(c) > 0.5:
                axes.append(c / np.linalg.norm(c))
    out = []
    for a in axes:
        a = a / np.linalg.norm(a)
        if not any(abs(abs(a @ b) - 1) < 1e-3 for b in out):
            out.append(a)
    return out


# -------------------------------------------------------------------------------- stable poses
FLAT_DEG = 2.0       # hull triangles within this angle of a face's first triangle belong to that face
FLAT_DIST = 0.0015   # ... and with their corners within this distance of its plane [m] (scanned meshes)


def hull_faces(P):
    """Convex hull of the points with (nearly) coplanar triangles merged: list of faces
    {normal (outward), offset (n.x + d = 0), tris (hull simplex ids), verts (point ids), area}.
    Largest triangles seed the faces first, so a face's plane is that of its biggest triangle."""
    hull = ConvexHull(P)
    E, S = hull.equations, hull.simplices
    a, b, c = (P[S[:, k]] for k in range(3))
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cmin = math.cos(math.radians(FLAT_DEG))
    face_of = -np.ones(len(E), int)
    faces = []
    for i in np.argsort(-tri_area):
        if face_of[i] >= 0:
            continue
        # flood fill over neighbouring triangles that lie (nearly) in the seed's plane
        fid, stack = len(faces), [i]
        face_of[i] = fid
        tris = []
        while stack:
            t = stack.pop()
            tris.append(t)
            for nb in hull.neighbors[t]:
                if (face_of[nb] < 0 and E[nb, :3] @ E[i, :3] > cmin
                        and np.abs(P[S[nb]] @ E[i, :3] + E[i, 3]).max() < FLAT_DIST):
                    face_of[nb] = fid
                    stack.append(nb)
        verts = np.unique(S[tris])
        a, b, c = (P[hull.simplices[tris][:, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        faces.append(dict(normal=E[i, :3].copy(), offset=float(E[i, 3]), tris=tris, verts=verts, area=float(area)))
    return hull, faces, face_of


def _polygon_margin(P2, p):
    """Signed distance from 2-D point p to the boundary of the convex polygon of points P2
    (> 0 inside)."""
    h = ConvexHull(P2)
    # h.equations: n.x + d <= 0 inside, |n| = 1
    return float(-(h.equations[:, :2] @ p + h.equations[:, 2]).max())


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


MIN_TILT_DEG = 8.0      # a resting pose must survive being tipped by this much (unless it can roll freely)


def stable_poses(P, com, sym: Symmetry, n_dirs=4000, min_prob=0.005, min_tilt_deg=MIN_TILT_DEG):
    """Quasi-static resting poses on a flat table.

    Each of n_dirs gravity directions (uniform on the sphere) first puts the hull triangle hit by
    the ray from the centre of mass on the table.  While the centre of mass does not project into
    that triangle, the object tips over the edge it projects beyond, onto the neighbouring
    triangle.  The face where it stops is a resting face; the share of directions ending there
    is its probability.  Faces related by a symmetry rotation are one class.

    Returns classes sorted by probability: dict(down (object frame, into the table), prob,
    tilt_deg (how far it can be tipped before it falls over), height (centre of mass above the
    table), area, free_axes (continuous symmetry axes lying flat on the table: the object can
    also be rolled about them while resting), members (equivalent faces).
    Kept: probability >= min_prob and tilt >= min_tilt_deg (a pose that falls over when tipped by
    a few degrees is useless for placing), or a pose that can roll freely about a symmetry axis.
    A low probability alone is no reason to drop a pose: a mug lands upright rarely, but a robot
    puts it down upright on purpose."""
    hull, faces, face_of = hull_faces(P)
    E, S, N = hull.equations, hull.simplices, hull.neighbors
    G = fibonacci_sphere(n_dirs)
    nd = E[:, :3] @ G.T                                             # (tris, dirs)
    t = np.where(nd > 1e-9, -(E[:, :3] @ com + E[:, 3])[:, None] / np.where(nd > 1e-9, nd, 1.0), np.inf)
    start = t.argmin(0)
    end = np.empty(n_dirs, int)
    for k, tri in enumerate(start):
        seen = set()
        while tri not in seen:
            seen.add(tri)
            n, d = E[tri, :3], E[tri, 3]
            p = com - (n @ com + d) * n                             # centre of mass projected on the plane
            a, b, c = P[S[tri]]
            M = np.column_stack([b - a, c - a])
            uv = np.linalg.lstsq(M, p - a, rcond=None)[0]
            bary = np.array([1 - uv.sum(), uv[0], uv[1]])
            if bary.min() >= -1e-9:
                break
            tri = N[tri][int(bary.argmin())]                        # across the edge opposite that vertex
        end[k] = face_of[tri]
    counts = np.bincount(end, minlength=len(faces))

    stable = []
    for fid in np.nonzero(counts)[0]:
        f = faces[fid]
        n = f["normal"]
        h = -(n @ com + f["offset"])                                # centre of mass height above the table
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        q = P[f["verts"]]
        pc = com - (n @ com + f["offset"]) * n
        margin = _polygon_margin(np.c_[q @ e1, q @ e2], np.array([pc @ e1, pc @ e2])) if len(q) >= 3 else 0.0
        stable.append(dict(face=int(fid), down=n.copy(), prob=counts[fid] / n_dirs, height=float(h),
                           margin=float(margin), tilt_deg=float(math.degrees(math.atan2(margin, h))),
                           area=f["area"]))

    classes = []
    for s in sorted(stable, key=lambda s: -s["prob"]):
        for c in classes:
            if sym.same_direction(s["down"], c["down"]):
                c["prob"] += s["prob"]
                c["members"].append(s["face"])
                break
        else:
            free = [a for a in sym.continuous if abs(a @ s["down"]) < 1e-3]
            classes.append(dict(s, members=[s["face"]], free_axes=free))
    classes = [c for c in classes if c["prob"] >= min_prob and (c["tilt_deg"] >= min_tilt_deg or c["free_axes"])]
    return sorted(classes, key=lambda c: -c["prob"])


def rest_rotation(down, ref=None):
    """Object -> world rotation that puts `down` (object frame) along world -z.  The free rotation
    about the vertical is fixed by turning `ref` (default: object x) towards world +x."""
    R = rot_between(down, [0.0, 0.0, -1.0])
    ref = np.array([1.0, 0, 0]) if ref is None else np.asarray(ref, float)
    r = R @ ref
    if np.hypot(r[0], r[1]) < 1e-6:
        r = R @ np.array([0.0, 1.0, 0])
    yaw = math.atan2(r[1], r[0])
    return rot([0, 0, 1.0], -yaw) @ R


# ------------------------------------------------------------------------------------- object
@dataclass
class ObjectModel:
    name: str
    folder: str
    V: np.ndarray                 # visual mesh
    F: np.ndarray
    parts: list                   # convex collision parts [(V, F)]
    mass: float
    info: dict
    com: np.ndarray               # centre of mass (object frame)
    inertia: np.ndarray           # about the centre of mass [kg m^2]
    size: float                   # bounding sphere diameter-ish (max extent) [m]
    hull_pts: np.ndarray
    symmetry: Symmetry
    poses: list                   # stable pose classes (stable_poses()), or the preset (poses.json)
    mass_from: str                # "mesh" | "hull"

    def rest_pose(self, k):
        """(R, p): object -> world rotation and position of resting pose class k on a table at z = 0."""
        R = rest_rotation(self.poses[k]["down"])
        p = -np.array([0.0, 0.0, (self.hull_pts @ R.T)[:, 2].min()])
        return R, p


def load(name_or_path, use_preset=True):
    folder = name_or_path if os.path.isdir(name_or_path) else os.path.join(OBJECTS_DIR, name_or_path)
    name = os.path.basename(os.path.normpath(folder))
    V, F = load_obj(os.path.join(folder, "model.obj"))
    parts = [load_obj(p) for p in sorted(glob.glob(os.path.join(folder, "model_collision_*.obj")))] or [(V, F)]
    info = {}
    if os.path.exists(os.path.join(folder, "info.json")):
        with open(os.path.join(folder, "info.json")) as f:
            info = json.load(f)
    mass = float(info.get("mass", 0.3))
    hull_pts = np.vstack([p[0] for p in parts])
    hull_pts = hull_pts[ConvexHull(hull_pts).vertices]
    if is_closed(F):
        vol, com, I1 = mass_properties(V, F)
        mass_from = "mesh"
    else:                                                       # open scan: use the convex hull
        vol, com, I1 = mass_properties(hull_pts, _outward_simplices(ConvexHull(hull_pts)))
        mass_from = "hull"
    inertia = I1 * mass / vol
    size = float(np.ptp(hull_pts, axis=0).max())
    _, faces, _ = hull_faces(hull_pts)
    sym = detect_symmetry(V, F, com, candidate_axes(inertia, faces), size)
    preset_path = os.path.join(folder, "poses.json")
    if use_preset and os.path.exists(preset_path):
        poses = _preset_poses(preset_path, hull_pts, com, sym)
    else:
        poses = stable_poses(hull_pts, com, sym)
    return ObjectModel(name, folder, V, F, parts, mass, info, com, inertia, size, hull_pts, sym, poses, mass_from)


def _preset_poses(path, hull_pts, com, sym):
    """Resting poses from the object's preset (add_object.py writes it, the user may edit it): the
    same dicts as stable_poses(), plus id / name / use.  Their order = their ids."""
    with open(path) as f:
        pre = json.load(f)
    out = []
    for p in sorted(pre["poses"], key=lambda p: p["id"]):
        down = np.asarray(p["down"], float)
        down /= np.linalg.norm(down)
        h = float(((hull_pts - com) @ down).max())
        out.append(dict(id=int(p["id"]), name=p.get("name", str(p["id"])), use=bool(p.get("use", True)), down=down,
                        prob=float(p.get("prob", 0.0)), tilt_deg=float(p.get("tilt_deg", 0.0)), height=h, margin=0.0,
                        area=0.0, members=[None] * int(p.get("faces_merged", 1)),
                        free_axes=[a for a in sym.continuous if abs(a @ down) < 1e-3]))
    return out


def _outward_simplices(h):
    """Hull triangles, each ordered so that its normal points out of the hull."""
    S = h.simplices.copy()
    a, b, c = (h.points[S[:, k]] for k in range(3))
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), h.equations[:, :3]) < 0
    S[flip] = S[flip][:, [0, 2, 1]]
    return S
