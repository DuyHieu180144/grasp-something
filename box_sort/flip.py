"""Flip a box about its long axis by 90 deg, the turn described by a parameter set (searched by
flip_bank.py, kept in bank/flip_<class>.json).

The box lies with its long side L along the robot's left-right (world y).  Seen from the side its
cross-section is a (depth, world x) by b (height, world z).  The two hands hold the two end faces (the
faces at y = +-L/2), as in the user's video.  Directions:

  s = +1  "away"   (lật ngửa): the top goes away from the robot; the front face ends up on top.
  s = -1  "toward" (lật về):   the top comes toward the robot; the back face ends up on top.

  label on   top -> no flip;  front -> away;  back -> toward;  bottom -> two flips the same way

Size class (by the end face's smaller side e = min(a, b), the face the hands touch) and its hold:

  small   e < 0.08 m   point  each index fingertip pokes its end face at the bottom corner on the
                              lifting side, the other fingers in a fist; lifting that corner tips the
                              box about the opposite bottom edge (it stays on the table) by 90 deg.
  medium  e < 0.22 m   pads   three fingers flat on each end face.
  large   otherwise    palm   both whole open hands flat on the end faces.
  pads / palm: the hands lift the box (its lowest corner H above the table), turn it 90 deg in the air
  about the line through the two contacts (fingers, wrist, forearm, arm: shared as the IK style says),
  and set it down; lift and turn overlap (lam = 0: turn starts at once, 1: lift first, then turn).

A plan is a list of joint waypoints (14 joints: left arm 7, right arm 7; the waist is locked) with hand shape,
duration and a "hold" flag (the executor adds the squeeze force while holding).  Planning only checks
kinematics: reachable, hands above the table, outside the box (except the contact), apart; whether the
box really turns is decided by physics (flipsim.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

import kin
import star1

CLASS_EDGES = (0.08, 0.22)                     # m, end-face smaller side: small | medium | large
MODE_OF = {"small": "point", "medium": "pads", "large": "palm"}
DEPTH = 0.004                                  # m, contact target inside the face (force does the rest)
PRE = 0.05                                     # m, pre-contact distance outside the end face
VIA_UP, SIDE_OUT, SIDE_UP = 0.05, 0.10, 0.10    # m, via: above the pre-contact; side: beyond and above the via
TURN_STEPS = 20
RAMP = 0.3                                     # pads/palm: fraction of the turn time used to lift / lower
TABLE_CLEAR = 0.002
INTRUDE = {"point": 0.006, "pads": 0.008, "palm": 0.012}   # m, allowed extra depth of hand points in the box
HANDS_APART = 0.008
MAX_JUMP = 0.8                                 # rad between two holding waypoints (no IK branch jumps)
PAD_HALF = {"pads": np.array([0.022, 0.036]), "palm": np.array([0.06, 0.05])}   # contact patch half sizes
FACE_EDGE = 0.004

# parameter search space: name -> (low, high)
COMMON_SPACE = {
    "dur": (1.0, 3.0),          # s, the turn
    "kf": (1.2, 3.0),           # squeeze = kf * m g / (2 mu), mu = MU_EST
    "c_wrist": (0.3, 4.0),      # IK cost of wrist pitch + roll
    "c_forearm": (0.3, 4.0),    # IK cost of the forearm twist (elbow yaw)
    "elbow_out": (0.0, 0.7),    # rad, preferred shoulder roll (elbows out)
}
SPACE = {
    "pads": dict(COMMON_SPACE, phi=(-math.pi / 2, math.pi / 2), u=(-0.4, 0.4), w=(-0.4, 0.4),
                 lift=(0.01, 0.25), lam=(0.0, 1.0)),
    "palm": dict(COMMON_SPACE, phi=(-math.pi / 2, math.pi / 2), u=(-0.4, 0.4), w=(-0.4, 0.4),
                 lift=(0.01, 0.25), lam=(0.0, 1.0)),
    "point": dict(COMMON_SPACE, e=(0.008, 0.025), beta=(math.radians(10), math.radians(70)),
                  gamma=(math.radians(-30), math.radians(60)), kappa=(0.0, 1.0)),
}
MU_EST = 0.8
F_MIN, F_MAX = 6.0, 60.0


def size_class(a, b):
    e = min(a, b)
    return "small" if e < CLASS_EDGES[0] else ("medium" if e < CLASS_EDGES[1] else "large")


def squeeze_force(prm, mass):
    return float(np.clip(prm["kf"] * mass * 9.81 / (2 * MU_EST), F_MIN, F_MAX))


@dataclass
class BoxState:
    """Box as the flip sees it (world): centre x / y, depth a (x), length L (y), height b (z), label side."""
    xc: float
    yc: float
    a: float
    L: float
    b: float
    label: str = "x"      # "top" | "front" | "back" | "bottom" | "side"
    mass: float = 1.0
    yaw_err: float = 0.0  # rad, long axis vs world y

    def after(self, s, mode):
        """Predicted state after one flip in direction s (+1 away, -1 toward) with `mode`."""
        nxt = {+1: {"front": "top", "top": "back", "back": "bottom", "bottom": "front"},
               -1: {"back": "top", "top": "front", "front": "bottom", "bottom": "back"}}[s]
        dx = s * (self.a + self.b) / 2 if mode == "point" else 0.0
        return BoxState(self.xc + dx, self.yc, self.b, self.L, self.a, nxt.get(self.label, self.label), self.mass)


def box_state(m, d, box):
    """Read the box pose from the sim (box: boxes.Box)."""
    bid = m.body(box.name).id
    R = d.xmat[bid].reshape(3, 3)
    p = d.xpos[bid]
    ext = np.abs(R) @ box.size
    n = R @ box.label_normal_local
    k = int(np.argmax(np.abs(n)))
    label = {(2, 1): "top", (2, -1): "bottom", (0, -1): "front", (0, 1): "back"}.get((k, int(np.sign(n[k]))), "side")
    ly = R[:, 1]
    yaw_err = math.atan2(-ly[0], ly[1]) if abs(ly[2]) < 0.7 else math.nan
    yaw_err = (yaw_err + math.pi / 2) % math.pi - math.pi / 2
    return BoxState(p[0], p[1], ext[0], ext[1], ext[2], label, box.mass, yaw_err)


def flip_sequences(label):
    return {"top": [[]], "front": [[+1]], "back": [[-1]], "bottom": [[+1, +1], [-1, -1]]}.get(label, [])


def roty(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _ss(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class HandPoints:
    """Sub-sampled mesh points of the hands / forearms, for clearance checks on Kin's data."""
    BODIES = ["elbow_yaw_link", "wrist_pitch_link", "wrist_roll_link", "hand_thumb_bend_link",
              "hand_thumb_rota_link1", "hand_thumb_rota_link2", "hand_index_bend_link",
              "hand_index_rota_link1", "hand_index_rota_link2", "hand_mid_link1", "hand_mid_link2",
              "hand_ring_link1", "hand_ring_link2", "hand_pinky_link1", "hand_pinky_link2"]

    def __init__(self, m, per_body=60, seed=0):
        rng = np.random.default_rng(seed)
        self.items = {s: [] for s in star1.SIDES}
        for s in star1.SIDES:
            for bn in self.BODIES:
                b = m.body(f"{s}_{bn}").id
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                        continue
                    mid = m.geom_dataid[g]
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    v = m.mesh_vert[a:a + n]
                    if len(v) > per_body:
                        v = v[rng.choice(len(v), per_body, replace=False)]
                    self.items[s].append((g, v.copy()))

    def world(self, d, side):
        return np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in self.items[side]])


@dataclass
class Waypoint:
    q: np.ndarray
    shape: str
    dur: float
    tag: str
    hold: float = 0.0      # 0..1: fraction of the squeeze force applied while moving to this waypoint
    lifted: float = 0.0    # 0..1: fraction of the box weight the hands carry


@dataclass
class Plan:
    s: int
    mode: str
    prm: dict
    waypoints: list
    force: float           # N, squeeze per hand
    margin: float
    extra: dict = field(default_factory=dict)


class Planner:
    """Turns (box state, direction, mode, parameters) into joint waypoints."""

    def __init__(self, m, table_top=None):
        self.K = kin.Kin(m)
        self.T = star1.TABLE_TOP if table_top is None else table_top
        self.pts = HandPoints(m)

    # box motion ------------------------------------------------------------------
    def box_pose(self, st, s, mode, theta, lift=0.0):
        """Centre and rotation of the box turned by theta in direction s.  pads / palm: in place, the
        lowest corner `lift` above the table; point: about the bottom edge on the far (s=+1) / near side."""
        Rb = roty(s * theta)
        if mode != "point":
            h = st.a / 2 * abs(math.sin(theta)) + st.b / 2 * abs(math.cos(theta))
            return np.array([st.xc, st.yc, self.T + h + lift]), Rb
        piv = np.array([st.xc + s * st.a / 2, st.yc, self.T])
        c0 = np.array([st.xc, st.yc, self.T + st.b / 2])
        return piv + Rb @ (c0 - piv), Rb

    def contact_offset(self, st, s, mode, prm, side):
        sy = 1.0 if side == "left" else -1.0
        if mode == "point":
            e = min(prm["e"], 0.45 * min(st.a, st.b))
            return np.array([-s * (st.a / 2 - e), sy * st.L / 2, -(st.b / 2 - e)])
        # pads / palm: u, w = fraction of the room left for the contact patch on the face
        ph = prm["phi"]
        hx, hy = PAD_HALF[mode]
        c, sn = abs(math.cos(ph)), abs(math.sin(ph))
        ru = max(0.0, st.a / 2 - FACE_EDGE - (c * hx + sn * hy))
        rw = max(0.0, st.b / 2 - FACE_EDGE - (sn * hx + c * hy))
        return np.array([prm["u"] * 2 * ru, sy * st.L / 2, prm["w"] * 2 * rw])

    def tasks(self, st, s, mode, prm, theta, depth, lift=0.0):
        c, Rb = self.box_pose(st, s, mode, theta, lift)
        out = {}
        for side, sy in (("left", 1.0), ("right", -1.0)):
            n_in = np.array([0.0, -sy, 0.0])
            off = self.contact_offset(st, s, mode, prm, side) + depth * n_in
            t = dict(tool=mode, pos=c + Rb @ off)
            if mode == "point":
                be, ga = prm["beta"], prm["gamma"]
                dn = np.array([-s * math.sin(ga), 0.0, -math.cos(ga)])
                z = n_in * math.cos(be) + dn * math.sin(be)
                z /= np.linalg.norm(z)
                t["zdir"] = roty(s * theta * prm["kappa"]) @ z
            else:
                ph = prm["phi"]
                x = np.array([math.cos(ph), 0.0, math.sin(ph)])
                t["rot"] = Rb @ np.column_stack([x, np.cross(n_in, x), n_in])
            out[side] = t
        return out, c, Rb

    def clear(self, st, c, Rb, depth_ok):
        d = self.K.d
        P = {s: self.pts.world(d, s) for s in star1.SIDES}
        allp = np.vstack(list(P.values()))
        if allp[:, 2].min() < self.T + TABLE_CLEAR:
            return "table"
        loc = (allp - c) @ Rb
        half = np.array([st.a, st.L, st.b]) / 2 - (depth_ok + INTRUDE[self._mode])
        if np.any(np.all(np.abs(loc) < half, axis=1)):
            return "box"
        if st.L < 0.35:
            dl = P["left"][:, None, :] - P["right"][None, ::3, :]
            if np.sqrt((dl ** 2).sum(-1)).min() < HANDS_APART:
                return "hands"
        return ""

    def solve(self, tasks, q0, shape, seeds=True):
        for side in star1.SIDES:
            kin.set_shape(self.K.m, self.K.d, side, shape)
        best = self.K.solve(tasks, q0)
        if seeds and not best[1]:
            r = self.K.solve(tasks, kin.rest_q())
            if (r[1], r[4]) > (best[1], best[4]):
                best = r
            self.K.set_q(best[0])
        return best

    def ready(self):
        """READY: hands raised beside the work zone, palms in."""
        self.K.set_style()
        tasks = {}
        for side, sy in (("left", 1.0), ("right", -1.0)):
            n_in = np.array([0.0, -sy, 0.0])
            ph = math.radians(60)
            x = np.array([math.cos(ph), 0.0, math.sin(ph)])
            tasks[side] = dict(tool="pads", pos=np.array([0.12, sy * 0.42, self.T + 0.30]),
                               rot=np.column_stack([x, np.cross(n_in, x), n_in]))
        return self.solve(tasks, kin.rest_q(), "pads")[0]

    # profiles ----------------------------------------------------------------------
    def turn_profile(self, mode, prm):
        """[(tau, theta, lift_fraction)] for k = 1..TURN_STEPS."""
        out = []
        for k in range(1, TURN_STEPS + 1):
            tau = k / TURN_STEPS
            if mode == "point":
                out.append((tau, math.pi / 2 * _ss(tau), 0.0))
                continue
            bump = min(_ss(tau / RAMP), _ss((1 - tau) / RAMP))
            lam = prm["lam"]
            th = math.pi / 2 * _ss((tau - lam * RAMP) / max(1e-6, 1 - 2 * lam * RAMP))
            out.append((tau, th, bump))
        return out

    # the plan ----------------------------------------------------------------------
    def plan(self, st, s, mode, prm, q_start):
        """(Plan, "") or (None, reason)."""
        self.K.set_style(prm.get("c_waist", 2.0), prm["c_wrist"], prm["c_forearm"], prm["elbow_out"])
        self._mode = mode
        wps, mg = [], np.inf

        def go(tasks, q, tag, dur, c, Rb, depth_ok, hold=0.0, lifted=0.0, seeds=False, check_jump=True):
            nonlocal mg
            qn, ok, ep, er, margin = self.solve(tasks, q, mode, seeds=seeds)
            if not ok:
                return None, f"ik:{tag}"
            if check_jump and np.abs(qn - q).max() > MAX_JUMP:
                return None, f"jump:{tag}"
            why = self.clear(st, c, Rb, depth_ok)
            if why:
                return None, f"{why}:{tag}"
            mg = min(mg, margin)
            wps.append(Waypoint(qn.copy(), mode, dur, tag, hold, lifted))
            return qn, ""

        sgn = {"left": 1.0, "right": -1.0}
        t_pre, c, Rb = self.tasks(st, s, mode, prm, 0.0, -PRE)
        t_via = {k: dict(v, pos=v["pos"] + [0, 0, VIA_UP]) for k, v in t_pre.items()}
        t_side = {k: dict(v, pos=v["pos"] + [0, sgn[k] * SIDE_OUT, SIDE_UP]) for k, v in t_via.items()}
        # approach points: the contact orientation; if not reachable, only the tool z (roll free)
        loose = lambda t: {k: dict(tool=v["tool"], pos=v["pos"], zdir=(v["rot"][:, 2] if "rot" in v else v["zdir"]))
                           for k, v in t.items()}
        q = q_start
        for tasks, tag, dur in ((t_side, "side", 1.0), (t_via, "via", 0.5)):
            n0 = len(wps)
            qn, why = go(tasks, q, tag, dur, c, Rb, 0.0, seeds=True, check_jump=False)
            if qn is None and "rot" in tasks["left"]:
                del wps[n0:]
                qn, why = go(loose(tasks), q, tag, dur, c, Rb, 0.0, seeds=True, check_jump=False)
            if qn is None:
                return None, why
            q = qn
        q, why = go(t_pre, q, "pre", 0.5, c, Rb, 0.0, seeds=True, check_jump=False)
        if q is None:
            return None, why
        t_c, c, Rb = self.tasks(st, s, mode, prm, 0.0, DEPTH)
        q, why = go(t_c, q, "squeeze", 0.4, c, Rb, DEPTH, hold=1.0)
        if q is None:
            return None, why
        H = prm.get("lift", 0.0)
        for tau, th, lf in self.turn_profile(mode, prm):
            t_k, c, Rb = self.tasks(st, s, mode, prm, th, DEPTH, H * lf)
            q, why = go(t_k, q, f"turn{math.degrees(th):.0f}", prm["dur"] / TURN_STEPS, c, Rb, DEPTH,
                        hold=1.0, lifted=(lf if mode != "point" else 0.5))
            if q is None:
                return None, why
        t_r, c, Rb = self.tasks(st, s, mode, prm, math.pi / 2, -PRE)
        q, why = go(t_r, q, "release", 0.4, c, Rb, 0.0)
        if q is None:
            return None, why
        t_up = {k: dict(v, pos=v["pos"] + [0, 0, VIA_UP]) for k, v in t_r.items()}
        q2, why = go(t_up, q, "up", 0.4, c, Rb, 0.0)
        if q2 is not None:
            t_so = {k: dict(v, pos=v["pos"] + [0, sgn[k] * SIDE_OUT, 0]) for k, v in t_up.items()}
            go(t_so, q2, "side_out", 0.5, c, Rb, 0.0)
        return Plan(s, mode, dict(prm), wps, squeeze_force(prm, st.mass), mg), ""


def sample_params(mode, rng):
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in SPACE[mode].items()}


def clip_params(mode, prm):
    return {k: float(np.clip(prm[k], lo, hi)) for k, (lo, hi) in SPACE[mode].items()}
