"""Step 1 of the bank: grasp candidates for ANY object, a fast batched pre-screen, human-likeness.

Grid (object frame, nothing shape-specific):
  w        direction from the centre of mass to the hand (the palm faces -w); uniform on the sphere,
           reduced by the object's symmetry (a body of revolution needs only one meridian, a k-fold
           symmetry 1/k of the sphere)
  roll     the hand turned about -w in ROLL_STEP steps; roll 0 = thumb side of the palm along the
           object's long axis
  s_y,s_z  where the palm aims: the line through com + s_y y + s_z z (hand axes) along -w
  gap      palm plate this far from the object (>= hand.PALM_GAP_MIN); small gaps give grasps with
           the fingers round the object, large ones finger-tip grasps
  yaw      thumb turned towards the fingers: the largest of THUMB_YAW whose thumb (pitch open)
           is still clear of the object at the grasp pose (as grasp_opt: the 'C' of the hand is
           slid onto the object), chosen in the pre-screen
The palm is put on the object along the aim line by sphere tracing the SDF, then backed off by gap.

Pre-screen (torch, batched), each candidate:
  - the open hand is not inside the object
  - which fingers reach the object when closed (half and fully closed) -> predicted grasp kind;
    the thumb and at least one finger must reach
  - every resting pose: the open hand >= TABLE_CLEAR above that pose's table and the wrist rule
    holds there.  A pose that can roll about a symmetry axis (a can lying down) tries
    ROLL_SAMPLES rolls and keeps the one with the most clearance.  A candidate must be usable in
    at least one pose.
Then human-likeness (core/human.py) per usable pose; the best pose counts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import hand as H
from . import human
from .objects import fibonacci_sphere, rot
from .torch_geom import F64, FINGERS, ObjectField, TorchHand

ROLL_STEP = 15.0
EL_STEP = 10.0
AIM_STEP = 0.012
AIM_MARGIN = 0.008
# aim offset along the fingers (from the palm plate centre): a wrap with the thumb on the far side
# needs the object towards the WRIST end of the palm (the thumb root sits there): -40..-50 mm for a
# 65 mm can (measured), so the range reaches well below the plate centre
S_Z = (-0.05, -0.035, -0.02, -0.005, 0.01, 0.025)
GAPS = (0.003, 0.006, 0.010, 0.016, 0.025)
THUMB_YAW = (1.3, 1.0, 0.7, 0.4)
THUMB_CLEAR = 0.002
# thumb tiers: the standard grasp has the thumb turned fully to face the fingers (the open 'C' hand);
# a smaller yaw (thumb lying more along the side of the hand) is only a fall-back, ordered after
# every 'C' candidate
C_YAW = THUMB_YAW[0]
# the thumb must press on the side the fingers wrap, not over an end: its contact normal along
# the finger row (hand y) at most this (0 = squeezing straight across the row)
THUMB_SIDE_MAX = 0.5
# ... and its last two links stay within the object's extent along the finger row (+ this margin):
# a thumb arching over the top of a can / the rim of a cup is not an opposed thumb
THUMB_END_MARGIN = 0.003
# straight insertion into the grasp pose, directions in the hand frame (the hand moves along them)
APPROACH = {"thẳng lòng bàn tay": (1.0, 0.0, 0.0), "dọc cẳng tay": (0.0, 0.0, 1.0),
            "chéo": (0.7071, 0.0, 0.7071), "ngang về phía ngón út": (0.0, -1.0, 0.0),
            "ngang về phía ngón cái": (0.0, 1.0, 0.0)}
APPROACH_PATH = (0.01, 0.025, 0.045, 0.07)    # checked hand positions before the grasp pose [m]
PATH_PEN = 0.0005                             # the open hand may graze the object this much on the way
TABLE_CLEAR = 0.006
ROLL_SAMPLES = 24
MAX_POSES = 6           # resting poses used at most (without a preset)
N_SPHERE = 240           # directions on the sphere for an object without a symmetry axis
CHUNK = 1024
MAX_GRID = 60000          # hand poses pre-screened at most (~20 s with TORCH_THREADS)
TORCH_THREADS = 4         # more threads are SLOWER on these small batched tensors (measured: 20 -> 5x slower)


@dataclass
class Grid:
    R: np.ndarray            # (N,3,3) hand frame in the object frame
    t: np.ndarray            # (N,3) hand origin
    yaw: np.ndarray          # (N,) thumb yaw preset
    gap: np.ndarray
    w: np.ndarray            # (N,3) com -> hand direction
    s: np.ndarray            # (N,2) aim offsets (s_y, s_z)
    roll_deg: np.ndarray     # (N,) roll of the hand about -w (grid parameter)


# ------------------------------------------------------------------------------- object helpers
def pose_set(o):
    """Resting poses considered: the preset's poses with use = true (add_object.py, poses.json), else
    at most MAX_POSES by probability x stability (free-rolling poses count as stable)."""
    if o.poses and "use" in o.poses[0]:
        return [k for k, p in enumerate(o.poses) if p["use"]]

    def key(k):
        p = o.poses[k]
        return p["prob"] * (1.0 if p["free_axes"] else min(1.0, p["tilt_deg"] / 30.0))
    return sorted(sorted(range(len(o.poses)), key=key, reverse=True)[:MAX_POSES])


def table_dirs(o, k):
    """Unit vectors (object frame) pointing into the table, for every way pose class k can rest:
    the images of its face under the discrete symmetries (a can stands on either end face), and
    ROLL_SAMPLES rolls when it can roll about a symmetry axis lying on the table.  The grid only
    covers part of the sphere (symmetry), so these copies are needed to see e.g. a grasp from
    'below' as one from above the other end face."""
    p = o.poses[k]
    D = [g @ p["down"] for g in o.symmetry.discrete_group()]
    if p["free_axes"]:
        c = p["free_axes"][0]
        circles = []                       # images on the same circle about c are covered by the rolls
        for d in D:
            if not any(abs(d @ c - e @ c) < 1e-6 for e in circles):
                circles.append(d)
        D = [rot(c, 2 * math.pi * i / ROLL_SAMPLES) @ d for d in circles for i in range(ROLL_SAMPLES)]
    out = []
    for d in D:
        if not any(np.abs(d - e).max() < 1e-6 for e in out):
            out.append(d)
    return np.array(out)


def shape_info(o):
    """Long axis, elongation, half length (for the human score)."""
    w, vec = np.linalg.eigh(o.inertia)
    ext = [float(np.ptp((o.hull_pts - o.com) @ vec[:, i])) for i in range(3)]
    order = np.argsort(ext)[::-1]
    long = vec[:, order[0]]
    elong = 1.0 - ext[order[1]] / max(ext[order[0]], 1e-9)
    return dict(long=long, elong=float(elong), com=o.com, half_len=0.5 * ext[order[0]], axes=vec[:, order])


def approach_dirs(o):
    """Directions w (com -> hand), reduced by symmetry.  Also returns, per direction, how many hand
    rolls are distinct (1 when w lies on a continuous symmetry axis: any roll equals a rotation of
    the object)."""
    sym = o.symmetry
    if len(sym.continuous) >= 2:
        return np.array([[1.0, 0, 0]]), np.array([True])
    if sym.continuous:
        c = sym.continuous[0]
        info = shape_info(o)
        e = info["axes"][:, 0] if abs(info["axes"][:, 0] @ c) < 0.9 else info["axes"][:, 1]
        e = e - (e @ c) * c
        e /= np.linalg.norm(e)
        flip = any(np.allclose(D @ c, -c, atol=1e-3) for D in sym.discrete_group())
        els = np.arange(0.0 if flip else -90.0, 90.0 + 1e-9, EL_STEP)
        W = np.stack([math.cos(math.radians(a)) * e + math.sin(math.radians(a)) * c for a in els])
        on_axis = np.abs(W @ c) > 0.999
        return W, on_axis
    W = fibonacci_sphere(N_SPHERE)
    G = sym.discrete_group()
    if len(G) > 1:
        keep = []
        tol = 0.5 * math.sqrt(4 * math.pi / N_SPHERE)
        for w in W:
            if not any(np.linalg.norm(g @ w - k) < tol for k in keep for g in G):
                keep.append(w)
        W = np.array(keep)
    return W, np.zeros(len(W), bool)


# --------------------------------------------------------------------------------------- grid
def build_grid(o, th: TorchHand, field: ObjectField, poses):
    """All grid hand poses whose wrist is natural in at least one pose; palm placed on the object."""
    info = shape_info(o)
    W, on_axis = approach_dirs(o)
    rel = o.hull_pts - o.com
    radius = float(np.linalg.norm(rel, axis=1).max())
    ups = [(-table_dirs(o, k)) for k in poses]                 # (Phi,3) per pose
    R_l, w_l, roll_l, sy_l = [], [], [], []
    for w, ax in zip(W, on_axis):
        a = -w
        yref = info["long"] if abs(info["long"] @ a) < 0.95 else info["axes"][:, 1]
        R0 = H.frame_from(a, yref)
        rolls = [0.0] if ax else np.arange(0.0, 360.0, ROLL_STEP)
        for r in rolls:
            R = rot(a, math.radians(r)) @ R0
            # natural wrist in at least one resting pose (any table direction of it)
            if not any(_wrist_any(R, u) for u in ups):
                continue
            # aim offsets along the thumb side: every AIM_STEP from the com, inside the object's extent
            proj = rel @ R[:, 1]
            lo, hi = proj.min() + AIM_MARGIN, proj.max() - AIM_MARGIN
            if lo < 0.0 < hi:
                sy = np.concatenate([-np.arange(AIM_STEP, -lo + 1e-9, AIM_STEP)[::-1],
                                     np.arange(0.0, hi + 1e-9, AIM_STEP)])
            else:
                sy = np.array([0.5 * (lo + hi)])
            for s in sy:
                R_l.append(R)
                w_l.append(w)
                roll_l.append(r)
                sy_l.append(s)
    R_a, w_a, roll_a, sy_a = np.array(R_l), np.array(w_l), np.array(roll_l), np.array(sy_l)
    # expand s_z, place the palm plate on the object (sphere tracing), then expand gap and yaw
    n0 = len(R_a)
    R_b = np.repeat(R_a, len(S_Z), 0)
    w_b = np.repeat(w_a, len(S_Z), 0)
    roll_b = np.repeat(roll_a, len(S_Z), 0)
    s_b = np.stack([np.repeat(sy_a, len(S_Z)), np.tile(S_Z, n0)], 1)
    # too many for the time budget (objects without symmetry): keep the most human-like by a prior
    # computed from the pose alone, plus a random share of the rest so nothing is ruled out for good
    cap = MAX_GRID // len(GAPS)
    n_rows = len(R_b)
    if n_rows > cap:
        pr = _row_prior(o, info, R_b, w_b, s_b, ups)
        order = np.argsort(-pr)
        n_top = int(0.8 * cap)
        rest = np.random.default_rng(0).choice(order[n_top:], cap - n_top, replace=False)
        sel = np.sort(np.concatenate([order[:n_top], rest]))
        R_b, w_b, roll_b, s_b = R_b[sel], w_b[sel], roll_b[sel], s_b[sel]
    s_contact, ok = _place_palm(th, field, o.com, R_b, w_b, s_b, radius)
    R_b, w_b, roll_b, s_b, s_contact = R_b[ok], w_b[ok], roll_b[ok], s_b[ok], s_contact[ok]
    plate_c = th.plate_H.mean(0).numpy()
    G = len(GAPS)
    n = len(R_b)
    gap = np.tile(GAPS, n)
    yaw = np.full(n * G, np.nan)                     # set by the pre-screen
    idx = np.repeat(np.arange(n), G)
    R, w, s = R_b[idx], w_b[idx], s_b[idx]
    q = o.com + s[:, 0:1] * R[:, :, 1] + s[:, 1:2] * R[:, :, 2] + w * (s_contact[idx] + gap)[:, None]
    t = q - np.einsum("nij,j->ni", R, plate_c)
    return Grid(R=R, t=t, yaw=yaw, gap=gap, w=w, s=s, roll_deg=roll_b[idx])


def _row_prior(o, info, R, w, s, ups):
    """Human-likeness from the hand pose alone (no fingers yet): alignment with the long axis,
    centre, and the best wrist / approach over the resting poses."""
    palm_c = o.com + s[:, 0:1] * R[:, :, 1] + s[:, 1:2] * R[:, :, 2]
    best = np.zeros(len(R))
    for U in ups:
        for u in U[:: max(1, len(U) // 6)]:                  # a few table directions are enough here
            wc = H.wrist_check(R, u)
            sc, _ = human.score(np.zeros(len(R), int), np.full(len(R), 1.3), R[:, :, 1], palm_c,
                                np.full(len(R), 0.005), wc["roll"], w @ u, info)
            best = np.maximum(best, np.where(wc["ok"], sc, 0.0))
    return best


def _wrist_any(R, ups):
    """Wrist rule satisfied for at least one of the up directions (one resting pose, its rolls)."""
    return any(bool(H.wrist_check(R, u)["ok"]) for u in ups)


def _place_palm(th, field, com, R, w, s, radius, iters=20):
    """Distance along w (from the aim point near the com) where the palm plate touches the object:
    start outside, step towards the object by the plate's smallest SDF.  ok = it really touches
    (the aim line hits the object under the plate)."""
    R_t = torch.tensor(R, dtype=F64)
    w_t = torch.tensor(w, dtype=F64)
    q0 = torch.tensor(com + s[:, 0:1] * R[:, :, 1] + s[:, 1:2] * R[:, :, 2], dtype=F64)
    plate = th.plate_H - th.plate_H.mean(0)
    pw = torch.einsum("nij,kj->nki", R_t, plate)                 # plate points about the plate centre
    d = torch.full((len(R),), radius + 0.03, dtype=F64)
    for _ in range(iters):
        p = q0[:, None, :] + w_t[:, None, :] * d[:, None, None] + pw
        sd, _ = field.query(p)
        m = sd.min(1).values
        d = d - torch.clamp(m, min=0.0)
        if bool((m < 2e-4).all()):
            break
    ok = (m < 1e-3) & (d > -radius)
    return d.numpy(), ok.numpy()


# --------------------------------------------------------------------------------- pre-screen
@dataclass
class Screened:
    grid: Grid
    reach: np.ndarray        # (N,5) [thumb, index, middle, ring, pinky]
    kind: np.ndarray         # (N,) index into human.KIND_NAMES
    open_min: np.ndarray     # (N,) smallest SDF of the open hand
    poses: list              # resting pose ids considered
    pose_ok: np.ndarray      # (N,K)
    pose_clear: np.ndarray   # (N,K) table clearance at the best table direction
    pose_dir: np.ndarray     # (N,K,3) chosen table direction (object frame, into the table)
    pose_roll: np.ndarray    # (N,K) wrist roll there [deg], NaN = not judged
    human: np.ndarray        # (N,) best over usable poses
    human_pose: np.ndarray   # (N,K) (-1 where not usable)
    best_pose: np.ndarray    # (N,) index into poses
    timing: dict


def prescreen(o, g: Grid, th: TorchHand, field: ObjectField, poses):
    T0 = time.perf_counter()
    N = len(g.t)
    K = len(poses)
    reach = np.zeros((N, 5), bool)
    open_min = np.zeros(N)
    pose_ok = np.zeros((N, K), bool)
    pose_clear = np.full((N, K), -np.inf)
    pose_dir = np.zeros((N, K, 3))
    pose_roll = np.full((N, K), np.nan)
    dirs = [table_dirs(o, k) for k in poses]
    hts = [float(((o.hull_pts - o.com) @ D.T).max(0).mean()) for D in dirs]   # support height (same for all rolls)
    com_t = torch.tensor(o.com, dtype=F64)
    for a in range(0, N, CHUNK):
        b = min(N, a + CHUNK)
        n = b - a
        t = torch.tensor(g.t[a:b], dtype=F64)
        R = torch.tensor(g.R[a:b], dtype=F64)
        # thumb: the largest preset yaw (pitch open) that keeps it clear of the object
        yaw = torch.full((n,), float("nan"), dtype=F64)
        with torch.no_grad():
            for y in THUMB_YAW:
                u = torch.zeros(n, 6, dtype=F64)
                u[:, 5] = y
                st, _ = field.query(th.points(t, R, u)[:, th.finger["thumb"]])
                free = torch.isnan(yaw) & (st.min(1).values >= THUMB_CLEAR)
                yaw[free] = y
        g.yaw[a:b] = yaw.numpy()
        yaw = torch.nan_to_num(yaw, nan=0.0)
        u_open = torch.zeros(n, 6, dtype=F64)
        u_open[:, 5] = yaw
        u_half = torch.tensor([0.75, 0.75, 0.75, 0.75, 0.3, 0.0], dtype=F64).repeat(n, 1)
        u_half[:, 5] = yaw
        u_full = torch.tensor(H.U_HI, dtype=F64).repeat(n, 1)
        u_full[:, 5] = yaw
        with torch.no_grad():
            P_open = th.points(t, R, u_open)
            s_open, _ = field.query(P_open)
            s_half, _ = field.query(th.points(t, R, u_half))
            s_full, _ = field.query(th.points(t, R, u_full))
            open_min[a:b] = s_open.min(1).values.numpy()
            for k, f in enumerate(FINGERS):
                m = th.finger[f]
                reach[a:b, k] = (torch.minimum(s_half[:, m].min(1).values, s_full[:, m].min(1).values) < 0).numpy()
            rel = P_open - com_t
            for j, (D, h) in enumerate(zip(dirs, hts)):
                Dt = torch.tensor(D, dtype=F64)
                clear = h - torch.einsum("npi,fi->nfp", rel, Dt).max(2).values      # (n, Phi)
                clear = clear.numpy()
                for fi in range(len(D)):
                    wc = H.wrist_check(g.R[a:b], -D[fi])
                    valid = (clear[:, fi] >= TABLE_CLEAR) & wc["ok"]
                    better = valid & (clear[:, fi] > pose_clear[a:b, j])
                    idx = a + np.nonzero(better)[0]
                    pose_clear[idx, j] = clear[better, fi]
                    pose_dir[idx, j] = D[fi]
                    pose_roll[idx, j] = wc["roll"][better]
                    pose_ok[idx, j] = True
    T1 = time.perf_counter()
    kind = human.kind_of(reach)
    keep = ~np.isnan(g.yaw) & (open_min > -0.001) & reach[:, 0] & reach[:, 1:].any(1) & pose_ok.any(1)
    reject = dict(thumb_blocked=int(np.isnan(g.yaw).sum()), open_hand_inside=int((open_min <= -0.001).sum()),
                  thumb_misses=int((~reach[:, 0]).sum()),
                  fingers_miss=int((~reach[:, 1:].any(1)).sum()), no_resting_pose=int((~pose_ok.any(1)).sum()))
    info = shape_info(o)
    plate_c = th.plate_H.mean(0).numpy()
    palm_c = g.t + np.einsum("nij,j->ni", g.R, plate_c)
    hp = np.full((N, K), -1.0)
    for j in range(K):
        up = -pose_dir[:, j]
        sc, _ = human.score(kind, np.nan_to_num(g.yaw), g.R[:, :, 1], palm_c, g.gap, pose_roll[:, j],
                            np.einsum("ni,ni->n", g.w, up), info)
        hp[:, j] = np.where(pose_ok[:, j], sc, -1.0)
    best = hp.argmax(1)
    hbest = hp.max(1)
    sel = np.nonzero(keep)[0]
    sub = lambda x: x[sel]  # noqa: E731
    g2 = Grid(**{k: sub(v) for k, v in g.__dict__.items()})
    return Screened(grid=g2, reach=sub(reach), kind=sub(kind), open_min=sub(open_min), poses=list(poses),
                    pose_ok=sub(pose_ok), pose_clear=sub(pose_clear), pose_dir=sub(pose_dir),
                    pose_roll=sub(pose_roll), human=sub(hbest), human_pose=sub(hp), best_pose=sub(best),
                    timing=dict(prescreen=T1 - T0, n_grid=N, n_kept=len(sel), reject=reject))


def diverse_order(sc: Screened, n, pos_tol=0.008, ang_tol_deg=15.0):
    """Indices of up to n candidates, highest human-likeness first, skipping near-duplicates of the
    same kind (palm within pos_tol and orientation within ang_tol_deg of one already taken)."""
    order = np.argsort(-sc.human)
    g = sc.grid
    taken = []
    cos_tol = math.cos(math.radians(ang_tol_deg))
    P = g.t + g.R[:, :, 2] * 0.09                       # a point mid-palm, along the fingers
    for i in order:
        dup = False
        for j in taken:
            if sc.kind[i] == sc.kind[j] and np.linalg.norm(P[i] - P[j]) < pos_tol:
                # rotation angle between R_i and R_j: trace(R_i^T R_j) = 1 + 2 cos(angle)
                if (np.trace(g.R[i].T @ g.R[j]) - 1) / 2 > cos_tol:
                    dup = True
                    break
        if not dup:
            taken.append(i)
            if len(taken) >= n:
                break
    return np.array(taken, int)


def close_until_touch(th: TorchHand, field: ObjectField, R, t, u0, step=0.03, touch=0.0005):
    """Close each driven finger (index..pinky by their curl, the thumb by its pitch at its yaw)
    from u0 until it first touches the object (SDF), as the MuJoCo sweep of step 2 will do.
    Fingers move independently, so they are advanced together.  Returns u (B,6), touched (B,5)
    over [thumb, index, middle, ring, pinky], and per finger the touch point (B,5,3) and the
    object's outward normal there (B,5,3), object frame (zeros where it does not touch)."""
    act = {"thumb": 4, "index": 0, "middle": 1, "ring": 2, "pinky": 3}
    R = torch.as_tensor(R, dtype=F64)
    t = torch.as_tensor(t, dtype=F64)
    u = torch.as_tensor(u0, dtype=F64).clone()
    hi = torch.tensor(H.U_HI, dtype=F64)
    B = len(t)
    done = torch.zeros(B, 5, dtype=torch.bool)
    cpt = torch.zeros(B, 5, 3, dtype=F64)
    cnrm = torch.zeros(B, 5, 3, dtype=F64)
    with torch.no_grad():
        for _ in range(int(math.ceil(float(hi.max()) / step)) + 1):
            trial = u.clone()
            for k, f in enumerate(FINGERS):
                j = act[f]
                trial[:, j] = torch.where(done[:, k], u[:, j], torch.minimum(u[:, j] + step, hi[j]))
            P = th.points(t, R, trial)
            sd, nrm = field.query(P)
            for k, f in enumerate(FINGERS):
                m = th.finger[f]
                val, arg = sd[:, m].min(1)
                hit = ~done[:, k] & (val <= touch)
                if bool(hit.any()):
                    ii = torch.nonzero(hit)[:, 0]
                    pidx = torch.nonzero(m)[:, 0][arg[ii]]
                    cpt[ii, k] = P[ii, pidx]
                    cnrm[ii, k] = nrm[ii, pidx]
                done[:, k] |= hit
            u = trial
            if bool(done.all()):
                break
    return u.numpy(), done.numpy(), cpt.numpy(), cnrm.numpy()


def opposition_deg(touched, cnrm):
    """Angle [deg] between the thumb's push and the other fingers' mean push (180 = squeezing
    straight against each other, like the can held in the photo); NaN without thumb + finger."""
    nf = (cnrm[:, 1:] * touched[:, 1:, None]).sum(1)
    nf_len = np.linalg.norm(nf, axis=1)
    nt = cnrm[:, 0]
    cosang = np.einsum("ni,ni->n", nt, nf) / np.maximum(nf_len, 1e-9) / np.maximum(np.linalg.norm(nt, axis=1), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return np.where(touched[:, 0] & (nf_len > 1e-9), ang, np.nan)


def squeeze_lever(p_thumb, p_fingers, com):
    """Distance [m] from the centre of mass to the squeeze line (thumb contact -> mean of the other
    fingers' contacts).  The object turns out of the hand about that line, under a moment of its
    weight (and inertia) times this distance: holding 'in the middle' means a small value.  The
    plain contact centroid would be biased towards the 4 fingers' side."""
    p_thumb, p_fingers = np.atleast_2d(p_thumb), np.atleast_2d(p_fingers)
    u = p_fingers - p_thumb
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    r = com - p_thumb
    return np.linalg.norm(r - np.einsum("ni,ni->n", r, u)[:, None] * u, axis=1)


def refine_by_closing(o, sc: Screened, th: TorchHand, field: ObjectField, chunk=1024):
    """Close the fingers of every pre-screened candidate (SDF) and redo kind + human-likeness with
    the fingers that really touch and the thumb's real opposition.  Adds sc.touched, sc.u_touch,
    sc.opp (deg) in place; drops candidates where the thumb or every other finger misses."""
    T0 = time.perf_counter()
    g = sc.grid
    N = len(g.t)
    touched = np.zeros((N, 5), bool)
    u_t = np.zeros((N, 6))
    opp = np.full(N, np.nan)
    side = np.zeros(N, bool)
    lever = np.full(N, np.nan)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        u0 = np.zeros((b - a, 6))
        u0[:, 5] = g.yaw[a:b]
        u, dn, cp, cn = close_until_touch(th, field, g.R[a:b], g.t[a:b], u0)
        touched[a:b], u_t[a:b], opp[a:b] = dn, u, opposition_deg(dn, cn)
        lever[a:b] = squeeze_lever(cp[:, 0], (cp[:, 1:] * dn[:, 1:, None]).sum(1) / np.maximum(dn[:, 1:].sum(1), 1)[:, None],
                                   o.com)
        side[a:b] = np.abs(np.einsum("ni,ni->n", cn[:, 0], g.R[a:b, :, 1])) <= THUMB_SIDE_MAX
        with torch.no_grad():
            Pt = th.points(torch.tensor(g.t[a:b], dtype=F64), torch.tensor(g.R[a:b], dtype=F64),
                           torch.tensor(u, dtype=F64))[:, th.thumb_end].numpy()
        y = g.R[a:b, :, 1]
        ty = np.einsum("npi,ni->np", Pt, y)
        oy = o.hull_pts @ y.T                                            # (H, n) object extent along y
        side[a:b] &= (ty.max(1) <= oy.max(0) + THUMB_END_MARGIN) & (ty.min(1) >= oy.min(0) - THUMB_END_MARGIN)
    kind = human.kind_of(touched)
    opp_eff = np.where(side, opp, np.nan)          # a thumb over an end does not count as opposed
    info = shape_info(o)
    palm_c = g.t + np.einsum("nij,j->ni", g.R, th.plate_H.mean(0).numpy())
    hp = np.full(sc.pose_ok.shape, -1.0)
    for j in range(len(sc.poses)):
        up = -sc.pose_dir[:, j]
        val, _ = human.score(kind, g.yaw, g.R[:, :, 1], palm_c, g.gap, sc.pose_roll[:, j],
                             np.einsum("ni,ni->n", g.w, up), info, opp=opp_eff, lever=lever)
        hp[:, j] = np.where(sc.pose_ok[:, j], val, -1.0)
    keep = touched[:, 0] & touched[:, 1:].any(1)
    sel = np.nonzero(keep)[0]
    for k in ("reach", "open_min", "pose_ok", "pose_clear", "pose_dir", "pose_roll"):
        setattr(sc, k, getattr(sc, k)[sel])
    sc.grid = Grid(**{k: v[sel] for k, v in g.__dict__.items()})
    sc.kind, sc.human_pose = kind[sel], hp[sel]
    sc.human, sc.best_pose = hp[sel].max(1), hp[sel].argmax(1)
    sc.touched, sc.u_touch, sc.opp, sc.thumb_side = touched[sel], u_t[sel], opp[sel], side[sel]
    sc.lever = lever[sel]
    sc.timing["closing"] = time.perf_counter() - T0
    sc.timing["n_closed"] = len(sel)
    return sc


def approach_check(o, sc: Screened, th: TorchHand, field: ObjectField, chunk=512):
    """Straight insertion into the grasp pose with the open hand (thumb at its preset yaw, the 'C'):
    for every direction of APPROACH and every resting pose, the hand at the APPROACH_PATH distances
    before the grasp must stay clear of the object (PATH_PEN) and >= TABLE_CLEAR above that pose's
    table.  The same path backwards is the retreat after putting the object down, so a pose needs
    at least one free direction both to pick from it and to place into it.  Sets sc.approach
    (N, K, D) bool and narrows sc.pose_ok; drops candidates with no usable pose left."""
    T0 = time.perf_counter()
    g = sc.grid
    N, K = len(g.t), len(sc.poses)
    V = np.array(list(APPROACH.values()))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    D = len(V)
    L = torch.tensor(APPROACH_PATH, dtype=F64)
    com = torch.tensor(o.com, dtype=F64)
    hts = [float(((o.hull_pts - o.com) @ table_dirs(o, k).T).max(0).mean()) for k in sc.poses]
    ok = np.zeros((N, K, D), bool)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        n = b - a
        R = torch.tensor(g.R[a:b], dtype=F64)
        u = torch.zeros(n, 6, dtype=F64)
        u[:, 5] = torch.tensor(g.yaw[a:b], dtype=F64)
        with torch.no_grad():
            P = th.points(torch.tensor(g.t[a:b], dtype=F64), R, u)                    # (n,P,3)
            vw = torch.einsum("nij,dj->ndi", R, torch.tensor(V, dtype=F64))           # (n,D,3) object frame
            Q = P[:, None, None] - (vw[:, :, None, None, :] * L[None, None, :, None, None])   # (n,D,L,P,3)
            sd, _ = field.query(Q)
            free = (sd.amin((2, 3)) >= -PATH_PEN).numpy()                             # (n,D)
            rel = Q - com
            for j in range(K):
                d = torch.tensor(sc.pose_dir[a:b, j], dtype=F64)                      # (n,3) into the table
                clear = hts[j] - torch.einsum("ndlpi,ni->ndlp", rel, d).amax((2, 3))
                ok[a:b, j] = free & (clear.numpy() >= TABLE_CLEAR) & sc.pose_ok[a:b, j, None]
    sc.pose_ok = ok.any(2)
    keep = np.nonzero(sc.pose_ok.any(1))[0]
    for k in ("reach", "open_min", "pose_ok", "pose_clear", "pose_dir", "pose_roll", "kind",
              "touched", "u_touch", "opp", "thumb_side", "lever"):
        setattr(sc, k, getattr(sc, k)[keep])
    hp = np.where(sc.pose_ok, sc.human_pose[keep], -1.0)
    sc.human_pose, sc.human, sc.best_pose = hp, hp.max(1), hp.argmax(1)
    sc.approach = ok[keep]
    sc.grid = Grid(**{k: v[keep] for k, v in g.__dict__.items()})
    sc.timing["approach"] = time.perf_counter() - T0
    sc.timing["n_approach"] = len(keep)
    return sc


def stage2_order(sc: Screened, n, **kw):
    """All 'C' candidates (thumb facing the fingers) first, in transition_order; the fall-back
    thumb yaws only after them."""
    out = []
    for tier in (sc.grid.yaw == C_YAW, sc.grid.yaw != C_YAW):
        idx = np.nonzero(tier)[0]
        if len(idx) == 0 or len(out) >= n:
            continue
        sub = Screened.__new__(Screened)
        sub.grid = Grid(**{k: v[idx] for k, v in sc.grid.__dict__.items()})
        sub.human, sub.kind, sub.pose_ok = sc.human[idx], sc.kind[idx], sc.pose_ok[idx]
        out += list(idx[transition_order(sub, n - len(out), **kw)])
    return np.array(out, int)


def transition_order(sc: Screened, n, **kw):
    """Stage-2 order: candidates grouped by the set of resting poses they are usable in (a can:
    'lying only', 'standing only', 'both' = the ones that can turn it over); each group diverse and
    human-like first; groups merged round-robin so every transition gets candidates early.  The
    'several poses' groups go first in each round."""
    groups = {}
    for i, row in enumerate(sc.pose_ok):
        groups.setdefault(tuple(row), []).append(i)
    keys = sorted(groups, key=lambda k: (-sum(k), k))
    lists = []
    for k in keys:
        idx = np.array(groups[k])
        sub = Screened.__new__(Screened)
        sub.grid = Grid(**{kk: v[idx] for kk, v in sc.grid.__dict__.items()})
        sub.human, sub.kind = sc.human[idx], sc.kind[idx]
        lists.append(idx[diverse_order(sub, n, **kw)])
    out, r = [], 0
    while len(out) < n and any(r < len(x) for x in lists):
        for x in lists:
            if r < len(x) and len(out) < n:
                out.append(int(x[r]))
        r += 1
    return np.array(out, int)
