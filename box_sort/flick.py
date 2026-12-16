"""The flick (user's video, 2026-11-27): roll a cardboard box over one bottom edge with two fingertip pushes.

The box lies with its long side L along the robot's left-right (world y); its cross-section is a (depth,
world x) by b (height, world z); its near face is at x = XN.  Each hand, open, touches its end face (the
faces at y = +-L/2) with the index + middle fingertips near a bottom corner, presses in, and pushes UP and
slightly toward the far side along a STRAIGHT line; at the release point it lets go and the box rolls over
the opposite bottom edge by itself.

  s = +1  away    contact at the near-bottom corner, pivot = far bottom edge, the top goes away
  s = -1  toward  contact at the far-bottom corner,  pivot = near bottom edge, the top comes toward
  (the drag can yaw the box so the label faces the robot: then every flick is "away")

Nothing is searched: everything follows from the box's size and mass.
  contacts      CORNER from the corner's side edge, CORNER_Z from its bottom edge (less on a small face)
  hand          fixed orientation for the whole flick: the two fingertips side by side on the face, palm
                toward the box, fingers at an angle to the face (of the candidates that are reachable
                and clear, the one keeping the joints furthest from their limits).  The end face's normal is the roll axis, so the fingertips (point contacts) do not
                have to turn with the box: the hand only translates.
  release       the push ends at theta_r with the hand at speed v_hand.  From theta_r the box must have
                gains["E"] times the energy it needs to pass over the pivot edge (rigid box rolling about
                the edge).  theta_r = the smallest angle (>= THETA_MIN) at which the needed hand speed is
                at most gains["v"]; up to the static tipping angle atan(a / b).
  squeeze       per hand: gains["kf"] x the friction needed to carry half the push force (gravity moment +
                angular acceleration about the pivot) with friction MU_HAND, within [F_MIN, F_MAX].
Motion (each segment a straight line):
  approach      start -> APPROACH outside the contact, minimum jerk, peak speed V_MOVE
  press         -> contact (DEPTH into the face), squeeze ramps up
  flick         -> release point, constant acceleration from rest to v_hand; along the straight chord, or
                bent toward the contact's arc about the pivot (gains["arc"]: a long straight push slides
                the whole box along the table instead of rolling it)
  release       squeeze off at once, the hand keeps its speed for a moment while pulling out of the face
                and stops
If a joint would exceed QD_MAX: a free move (approach, press, release) is made slower; the flick itself
gets a lower hand speed (the push goes further); then the flick is planned again.
The plan is a joint trajectory (IK at RATE Hz) with joint velocities / accelerations, the squeeze force and
the expected push force per hand (feed-forward for the executor, flicksim.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial import cKDTree

import flip
import kin
import star1

G = 9.81
CORNER = 0.03                       # m, fingertips from the side edge of the corner (less on small faces)
CORNER_Z = 0.045                    # m, ... and from the bottom edge (the other fingers stay off the table)
DEPTH = 0.001                       # m, contact target just into the face (the squeeze force presses)
APPROACH = 0.05                     # m, approach point outside the face
BETAS = (math.radians(35), math.radians(55), math.radians(75))   # finger direction: angle from the face normal
PSIS = tuple(math.radians(x) for x in range(0, 360, 30))           # ... and its direction within the face
TABLE_CLEAR = 0.003
INTRUDE = 0.008                     # m, fingertips allowed into the cardboard
HANDS_APART = 0.01
BODY_CLEAR = 0.012                  # m, hand points closer than this to the torso / pelvis / legs
THETA_MIN = math.radians(15)
PAST_TIP = math.radians(5)          # when the push goes to the tipping angle: this much past it
V_MIN = 0.2                         # m/s, smallest hand speed at release
MU_HAND = 0.8                       # hand-cardboard friction assumed by the planner (sim: 1.0)
F_MIN, F_MAX = 5.0, 40.0            # N per hand
V_MOVE = 1.0                        # m/s, peak speed of the free moves
T_PRESS = 0.12                      # s
T_RELEASE = 0.10                    # s
OUT_RELEASE = 0.04                  # m, the hand pulls out of the face while releasing
RATE = 200                          # Hz, IK samples
QD_MAX = 4.19                       # rad/s, STAR1 arm joints (URDF)
MAX_STEP = 0.15                     # rad, largest joint change between two IK samples
RELEASE_TOL = 0.03                  # m, path error allowed while the hand pulls away after the release
AWAY_PLACES = (0.15, 0.20, 0.25, 0.30, 0.35)   # m, near face of the box for an away flick
TOWARD_ROOM = 0.02                  # m, table left in front of a box rolled toward the robot
TOWARD_EXTRA = (0.0, 0.05, 0.10)    # m, further places tried for a toward flick
DEFAULT_GAINS = dict(E=3.0, v=1.5, kf=2.0, dth=0.0, tip=35.0, arc=0.0)   # flick_tune.py grid 1 (2026-11-27)
START_OUT, START_UP = 0.10, 0.12    # m, test start pose: outside the face and above the contact


def release(a, b, rc, E, v, dth=0.0, tip=0.0):
    """(theta_r, theta_star, omega_r, v_hand) for a box a x b pushed at radius rc from the pivot.
    dth (deg): the push goes this much further than the energy angle, at the energy angle's speed (the
    hand lags behind its plan by a few degrees).  tip (deg): a box whose tipping angle is below this is
    simply pushed slowly over its tipping point."""
    R = 0.5 * math.hypot(a, b)
    phi0 = math.atan2(b, a)                     # CoM direction from the pivot, from the horizontal
    th_star = math.pi / 2 - phi0                # static tipping angle = atan(a / b)

    def need(th):                               # (omega, hand speed) needed at release angle th
        w2 = E * 3.0 * G * max(0.0, 1.0 - math.sin(phi0 + th)) / (2.0 * R)
        w = math.sqrt(w2)
        return w, w * rc / math.cos(th / 2)     # the hand moves along the chord, the contact along the arc

    th = min(THETA_MIN, th_star)
    while th < th_star and need(th)[1] > v:
        th += math.radians(1.0)
    if th >= th_star or th_star < math.radians(tip):
        th = th_star + PAST_TIP                 # slow push just over the tipping point
        vh = V_MIN
        th_r = th
    else:
        vh = need(th)[1]
        th_r = min(th + math.radians(dth), th_star + PAST_TIP)
    vh = max(vh, V_MIN)                         # always a little speed at release
    return th_r, th_star, vh * math.cos(th_r / 2) / rc, vh


def _body_points(m):
    """Mesh points of the robot's fixed part (torso, pelvis, legs, head), world frame, ~1 cm apart."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    arm = ("shoulder", "arm", "elbow", "wrist", "hand")
    out = []
    for g in range(m.ngeom):
        bn = m.body(m.geom_bodyid[g]).name
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or any(k in bn for k in arm):
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        out.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.vstack(out)
    keep = np.unique(np.round(P / 0.01).astype(int), axis=0, return_index=True)[1]
    return P[keep]


class Geometry:
    """Box poses, contacts, hand orientations, IK and clearance for the flick (kinematics only)."""

    def __init__(self, T, m=None):
        self.T = T
        if m is None:
            m, _, _ = star1.build()
        self.m = m
        self.K = kin.Kin(m)
        self.K.set_style()
        self.pts = flip.HandPoints(m, per_body=40)
        for side in star1.SIDES:
            kin.set_shape(m, self.K.d, side, "flick")
        self.body = cKDTree(_body_points(m))

    def box_at(self, XN, a, L, b, s, theta):
        """Centre, rotation of the box (near face at XN, centred at y = 0) rolled by theta in direction s."""
        Rb = flip.roty(s * theta)
        xc = XN + a / 2
        piv = np.array([xc + s * a / 2, 0.0, self.T])
        c0 = np.array([xc, 0.0, self.T + b / 2])
        return piv + Rb @ (c0 - piv), Rb

    @staticmethod
    def corner(a, b):
        """(ex, ez): contact distance from the corner's side edge and bottom edge."""
        return min(CORNER, 0.3 * a), min(CORNER_Z, 0.3 * b)

    def contact(self, XN, a, L, b, s, theta, side, depth):
        ex, ez = self.corner(a, b)
        sy = 1.0 if side == "left" else -1.0
        c, Rb = self.box_at(XN, a, L, b, s, theta)
        off = np.array([-s * (a / 2 - ex), sy * (L / 2 - depth), -(b / 2 - ez)])
        return c + Rb @ off

    @staticmethod
    def n_out(side):
        return np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])

    def zdirs(self, s, side):
        """Candidate finger directions: BETAS from the inward face normal, toward PSIS within the face
        (psi = 0: toward the pivot side, 90 deg: up)."""
        n_in = -self.n_out(side)
        out = []
        for ps in PSIS:
            dv = np.array([s * math.cos(ps), 0.0, math.sin(ps)])
            for be in BETAS:
                out.append(n_in * math.cos(be) + dv * math.sin(be))
        return out

    def hand_rot(self, z, side):
        """Tool rotation for finger direction z: the line through the two fingertips (tool y) parallel to
        the face, so both tips touch; the palm (tool x) turned toward the box."""
        n_in = -self.n_out(side)
        y = np.cross(n_in, z)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        if x @ n_in < 0:
            x, y = -x, -y
        return np.column_stack([x, y, z])

    def clear(self, XN, a, L, b, s, theta):
        d = self.K.d
        P = {s_: self.pts.world(d, s_) for s_ in star1.SIDES}
        allp = np.vstack(list(P.values()))
        if allp[:, 2].min() < self.T + TABLE_CLEAR:
            return "table"
        if self.body.query(allp, distance_upper_bound=BODY_CLEAR)[0].min() < BODY_CLEAR:
            return "torso"
        c, Rb = self.box_at(XN, a, L, b, s, theta)
        loc = (allp - c) @ Rb
        half = np.array([a, L, b]) / 2 - INTRUDE
        if np.any(np.all(np.abs(loc) < half, axis=1)):
            return "box"
        if L < 0.35:
            dl = P["left"][:, None, :] - P["right"][None, ::3, :]
            if np.sqrt((dl ** 2).sum(-1)).min() < HANDS_APART:
                return "hands"
        return ""

    def solve(self, tasks, q0, iters=200):
        q, ok, ep, er, margin = self.K.solve(tasks, q0, iters=iters)
        if not ok and iters >= 100:
            q2 = self.K.solve(tasks, kin.rest_q(), iters=iters)
            if q2[1]:
                q, ok, margin = q2[0], True, q2[4]
                self.K.set_q(q)
        return q, ok, margin

    def tasks(self, pos, rot):
        return {sd: dict(tool="flick", pos=pos[sd], rot=rot[sd]) for sd in star1.SIDES}


@dataclass
class FlickPlan:
    t: np.ndarray                   # (N,) s
    q: np.ndarray                   # (N, 14) arm joints, order kin.Kin (left 7, right 7)
    qd: np.ndarray
    qdd: np.ndarray
    squeeze: np.ndarray             # (N,) N per hand, into the face
    push: np.ndarray                # (N, 3) expected push force per hand (world), feed-forward
    phases: list                    # [(name, t0, t1)]
    meta: dict = field(default_factory=dict)


def min_jerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


class Planner(Geometry):
    def plan(self, XN, a, L, b, mass, s=+1, gains=None, hand=None):
        """(FlickPlan, "") or (None, why).  If a joint would go faster than QD_MAX, the hand speed is
        lowered (the push goes further) and the flick planned again.  hand: (rot, q_start) of an earlier
        plan of the same box and place (plan.meta["hand"]): skips choosing the hand orientation."""
        g = dict(DEFAULT_GAINS, **(gains or {}))
        stretch = {"approach": 1.0, "press": 1.0, "release": 1.0}
        for _ in range(5):
            p, why = self._plan(XN, a, L, b, mass, s, g, stretch, hand)
            if p is None:
                return p, why
            over = {n: float(np.abs(p.qd[(p.t >= t0) & (p.t <= t1)]).max()) / QD_MAX for n, t0, t1 in p.phases}
            if max(over.values()) <= 1.0:
                return p, ""
            for n, r in over.items():
                if r > 1.0 and n in stretch:
                    stretch[n] *= 1.08 * r                  # slower free move
            if over["flick"] > 1.0:
                g = dict(g, v=0.92 * p.meta["v_hand"] / over["flick"])   # slower flick, longer push
        return None, "speed"

    def _plan(self, XN, a, L, b, mass, s, g, stretch, hand=None):
        if s < 0 and XN - b < star1.TABLE_FRONT + TOWARD_ROOM - 1e-9:
            return None, "falls off"                   # rolled toward the robot it must stay on the table
        ex, ez = self.corner(a, b)
        rc = math.hypot(a - ex, ez)
        th_r, th_star, w_r, v_hand = release(a, b, rc, g["E"], g["v"], g["dth"], g["tip"])
        sides = star1.SIDES
        p0 = {sd: self.contact(XN, a, L, b, s, 0.0, sd, DEPTH) for sd in sides}
        p1 = {sd: self.contact(XN, a, L, b, s, th_r, sd, DEPTH) for sd in sides}
        pre = {sd: p0[sd] + self.n_out(sd) * (APPROACH + DEPTH) for sd in sides}
        start = {sd: pre[sd] + self.n_out(sd) * (START_OUT - APPROACH) + np.array([0, 0, START_UP]) for sd in sides}
        # hand orientation: of the finger directions whose key poses are reachable and clear, the one
        # keeping the joints furthest from their limits (a wrist at its limit is also near a singularity)
        why = "ik"
        rot, best, q_start = None, -1.0, None
        cands = [] if hand is not None else list(zip(self.zdirs(s, "left"), self.zdirs(s, "right")))
        if hand is not None:
            rot, q_start = hand
            best = 0.0
        for zl, zr in cands:
            R = {"left": self.hand_rot(zl, "left"), "right": self.hand_rot(zr, "right")}
            q, ok, mg = self.solve(self.tasks(p0, R), kin.rest_q())
            if not ok or mg <= best:
                continue
            r = self.clear(XN, a, L, b, s, 0.0)
            if r:
                why = r
                continue
            good = True
            q_pre = None
            for P, th in ((pre, 0.0), (p1, th_r), (start, 0.0)):
                q2, ok, m2 = self.solve(self.tasks(P, R), q if P is not start else q_pre, iters=200)
                mg = min(mg, m2)
                # a branch jump is caught along the path; here only the short moves are checked
                if not ok or (P is not p1 and np.abs(q2 - q).max() > 1.0) or mg <= best:
                    why, good = "ik:key", False
                    break
                r = self.clear(XN, a, L, b, s, th) if P is not start else ""
                if r:
                    why, good = f"{r}:key", False
                    break
                if P is pre:
                    q_pre = q2
            if good:
                rot, best, q_start = R, mg, q2
        if rot is None:
            return None, why

        # ---- Cartesian path, sampled at RATE
        dt = 1.0 / RATE
        segs = []                                           # (name, T, fn(t) -> {side: pos})
        d_app = max(np.linalg.norm(pre[sd] - start[sd]) for sd in sides)
        T_app = max(0.2, 1.875 * d_app / V_MOVE) * stretch["approach"]
        T_pr = T_PRESS * stretch["press"]
        T_rl = T_RELEASE * stretch["release"]
        segs.append(("approach", T_app, lambda t: {sd: start[sd] + (pre[sd] - start[sd]) * min_jerk(t / T_app) for sd in sides}))
        segs.append(("press", T_pr, lambda t: {sd: pre[sd] + (p0[sd] - pre[sd]) * min_jerk(t / T_pr) for sd in sides}))
        # flick path: the straight chord p0 -> p1, bent toward the contact's arc about the pivot by g["arc"]
        # (0: chord, 1: arc); the box angle grows with constant acceleration, so the hand speeds up
        aw = g["arc"]
        ell = max(np.linalg.norm(p1[sd] - p0[sd]) for sd in sides)
        arc_len = rc * th_r
        T_fl = 2.0 * ((1 - aw) * ell + aw * arc_len) / v_hand

        def flick_pos(t):
            u = (t / T_fl) ** 2
            out = {}
            for sd in sides:
                chord = p0[sd] + (p1[sd] - p0[sd]) * u
                out[sd] = chord + aw * (self.contact(XN, a, L, b, s, th_r * u, sd, DEPTH) - chord) if aw else chord
            return out

        segs.append(("flick", T_fl, flick_pos))
        e1, e0 = flick_pos(T_fl), flick_pos(0.98 * T_fl)
        dirn = {sd: (e1[sd] - e0[sd]) / max(1e-9, np.linalg.norm(e1[sd] - e0[sd])) for sd in sides}
        segs.append(("release", T_rl, lambda t: {sd: p1[sd] + dirn[sd] * v_hand * (t - t * t / (2 * T_rl))
                                                    + self.n_out(sd) * OUT_RELEASE * min_jerk(t / T_rl)
                                                    for sd in sides}))
        ts, P, phases, names = [], [], [], []
        t0 = 0.0
        for name, T, fn in segs:
            n = max(1, int(round(T / dt)))
            for k in range(1 if ts else 0, n + 1):
                ts.append(t0 + k * T / n)
                P.append(fn(k * T / n))
                names.append(name)
            phases.append((name, t0, t0 + T))
            t0 += T
        ts = np.array(ts)

        # ---- IK along the path (warm started)
        Q = [q_start]                                       # the branch chosen above
        worst_margin = np.inf
        for k in range(1, len(P)):
            qn, ok, mg = self.solve(self.tasks(P[k], rot), Q[-1], iters=60)
            if not ok:
                qn, ok, mg = self.solve(self.tasks(P[k], rot), Q[-1], iters=200)
            if not ok and names[k] == "release":
                # the hand is in free air after letting go: a few cm off the line is fine
                qn, _, ep, er, mg = self.K.solve(self.tasks(P[k], rot), Q[-1], iters=60)
                ok = ep < RELEASE_TOL
            if not ok or np.abs(qn - Q[-1]).max() > MAX_STEP:
                return None, f"ik:{names[k]}"
            Q.append(qn)
            worst_margin = min(worst_margin, mg)
        Q = np.array(Q)
        qd = np.gradient(Q, ts, axis=0)
        qdd = np.gradient(qd, ts, axis=0)

        # ---- forces: squeeze and expected push (per hand)
        I = mass * (a * a + b * b) / 3.0
        alpha = w_r * w_r / (2.0 * max(th_r, 1e-3))
        tau = mass * G * (a / 2) + I * alpha                 # largest at the start of the push
        F_push = tau / rc / 2.0                              # per hand, along the motion
        F_sq = float(np.clip(g["kf"] * F_push / MU_HAND, F_MIN, F_MAX))
        sq = np.zeros(len(ts))
        push = np.zeros((len(ts), 3))
        _, tp0, tp1 = phases[1]
        _, tf0, tf1 = phases[2]
        for k, t in enumerate(ts):
            if tp0 <= t <= tf1:
                sq[k] = F_sq * min(1.0, max(0.0, (t - tp0) / (0.6 * T_pr)))
            if tf0 < t <= tf1:
                dp = P[min(k + 1, len(P) - 1)]["left"] - P[k - 1]["left"]
                push[k] = F_push * dp / max(1e-9, np.linalg.norm(dp))     # along the path
            elif tf1 < t <= tf1 + 0.03:
                sq[k] = F_sq * (1 - (t - tf1) / 0.03)
        meta = dict(XN=XN, a=a, L=L, b=b, mass=mass, s=s, gains=g, theta_r=math.degrees(th_r),
                    theta_star=math.degrees(th_star), v_hand=v_hand, omega_r=w_r, squeeze=F_sq, push=F_push,
                    t_flick=T_fl, t_total=float(ts[-1]), qd_max=float(np.abs(qd).max()), hand=(rot, q_start),
                    margin=float(worst_margin), chord=float(ell))
        return FlickPlan(ts, Q, qd, qdd, sq, push, phases, meta), ""

    def choose_place(self, a, L, b, mass, s=+1, gains=None, places=None):
        """Near-face place XN whose plan keeps the joints furthest from their limits: (XN, plan, why).
        Away: XN in AWAY_PLACES.  Toward: the box is placed far enough that, rolled toward the robot by
        its height b, it stays on the table (XN >= front + TOWARD_ROOM + b), and a little further."""
        if places is None:
            if s > 0:
                places = AWAY_PLACES
            else:
                x0 = star1.TABLE_FRONT + TOWARD_ROOM + b
                places = tuple(math.ceil((x0 + dx) * 1000) / 1000 for dx in TOWARD_EXTRA)
        why, best = "", None
        for XN in places:
            p, w = self.plan(XN, a, L, b, mass, s, gains)
            if p is None:
                why = why or w
            elif best is None or p.meta["margin"] > best[1].meta["margin"] + 0.02:
                best = (XN, p)
        return (best[0], best[1], "") if best else (None, None, why)
