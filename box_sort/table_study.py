"""Where should the table be (waist locked, arms only)?  Flick feasibility for random boxes.

    python box_sort/table_study.py                       # heights 0.70..1.05, 40 boxes, 18 workers
    python box_sort/table_study.py --heights 0.8 0.85 0.9 --boxes 60

Kinematics only (IK + clearance), no physics.  The flick (user's video): the box lies with its long side L
along the robot's left-right; each hand, open, touches its end face with the index + middle fingertips
near a bottom corner, presses in a little and moves UP and slightly toward the far side along a STRAIGHT
line, so the box rolls over the opposite bottom edge and falls by itself.

  away    contact at the near-bottom corner, pivot = far bottom edge, top goes away from the robot
  toward  contact at the far-bottom corner,  pivot = near bottom edge, top comes toward the robot

The end face's normal is the roll axis, so a fingertip (a point contact) does not need to turn with the
box: the hand only translates.  Release angle theta_r: the hand pushes the corner up to theta_r with
speed V_FLICK, and from there the box must have enough energy (x E_MARGIN) to pass over the pivot edge
by itself (theta_r >= THETA_MIN, <= the static tipping angle atan(a / b)).

Per box (sides S <= M <= L, L along y) two flick kinds:
  stand->flat  box standing on its L x S face (depth a = S, height b = M): one flick (label front/back
               -> up; the drag can yaw the box so the label faces the robot, then the flick is "away")
  flat->stand  box lying on its L x M face (a = M, b = S): the first of the two flicks for label down
For each kind, direction and place of the near face XN on the table the check is:
  approach point (APPROACH outside the face) -> contact (DEPTH into the face) -> N_LINE points on the
  straight line to the release point, all reachable by both hands at once with one finger direction (a
  few candidates tried; the two fingertips side by side on the face, the palm toward the box), consecutive solutions without big joint jumps, hands above the table, outside
  the box (except the fingertips), apart, not in the torso; the box must stay on the table after it
  falls (toward: XN - b >= table front).
Also, for the drag (left hand) and the push (right hand, mirror): the palm, facing down, on the box top
at the side zone (box centre y = 0.20 + L/2) and at the work place (y = 0).

Results per height: fraction of boxes whose 1-flick case / 2-flick case (flat->stand then stand->flat,
the box placed again in between if the second flick needs it) has a plan, the drag fraction, the mean
joint margin, and the best near-face places.  Saved in cache/table_study.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TABLE_FRONT = 0.15                  # m: the body sticks out at most 0.14 m in front of the pelvis
XN_GRID = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)   # m, x of the box's near face
V_FLICK = 1.2                       # m/s, hand speed at release
E_MARGIN = 1.3                      # energy given / energy needed to pass the pivot
THETA_MIN = math.radians(15)
CORNER = 0.03                       # m, fingertips from the two edges of the corner (less on small faces)
DEPTH = 0.004                       # m, fingertips into the face (the squeeze does the rest)
APPROACH = 0.05                     # m, approach point outside the face
N_LINE = 4
MAX_JUMP = 0.6                      # rad between consecutive points
TABLE_CLEAR = 0.003
INTRUDE = 0.008                     # m, fingertips allowed into the cardboard
HANDS_APART = 0.01
TORSO = (0.15, 0.20)                # x < 0.15 and |y| < 0.20 above the table = inside the body
BETAS = (math.radians(40), math.radians(65))     # finger direction: angle from the face normal
SIDE_ZONE_Y = 0.20                  # m, the side zone starts here (box centre at 0.20 + L / 2)
G = 9.81


def release_angle(a, b, rc):
    """Smallest push angle after which the box falls over the pivot by itself (rc: contact radius)."""
    R = 0.5 * math.hypot(a, b)
    phi0 = math.atan2(b, a)                     # CoM direction from the pivot, from the horizontal
    th_star = math.pi / 2 - phi0                # static tipping angle = atan(a / b)
    w = V_FLICK / rc
    need = 1.0 - 2.0 * R * w * w / (3.0 * G * E_MARGIN)
    th = THETA_MIN if need <= math.sin(phi0) else math.asin(min(1.0, need)) - phi0
    return float(np.clip(th, min(THETA_MIN, th_star), th_star)), th_star


class Study:
    def __init__(self, T):
        import flip
        import kin
        import star1
        self.flip, self.kin, self.star1 = flip, kin, star1
        self.T = T
        self.m, _, _ = star1.build()
        self.K = kin.Kin(self.m)
        self.K.set_style()
        self.pts = flip.HandPoints(self.m, per_body=40)
        for side in star1.SIDES:
            kin.set_shape(self.m, self.K.d, side, "flick")

    # geometry ------------------------------------------------------------------------
    def box_at(self, XN, a, L, b, s, theta):
        """Centre, rotation of the box (near face at XN) rolled by theta in direction s."""
        Rb = self.flip.roty(s * theta)
        xc = XN + a / 2
        piv = np.array([xc + s * a / 2, 0.0, self.T])
        c0 = np.array([xc, 0.0, self.T + b / 2])
        return piv + Rb @ (c0 - piv), Rb

    def contact(self, XN, a, L, b, s, theta, side, depth):
        e = min(CORNER, 0.3 * min(a, b))
        sy = 1.0 if side == "left" else -1.0
        c, Rb = self.box_at(XN, a, L, b, s, theta)
        off = np.array([-s * (a / 2 - e), sy * (L / 2 - depth), -(b / 2 - e)])
        return c + Rb @ off

    def zdirs(self, s, side):
        sy = 1.0 if side == "left" else -1.0
        n_in = np.array([0.0, -sy, 0.0])
        out = []
        # in-face directions, most natural first: fingers toward the pivot side, then down
        for dv in ((s, 0, 0), (s, 0, -1), (0, 0, -1), (-s, 0, -1), (s, 0, 1)):
            dv = np.array(dv, float)
            dv /= np.linalg.norm(dv)
            for be in BETAS:
                out.append(n_in * math.cos(be) + dv * math.sin(be))
        return out

    @staticmethod
    def hand_rot(z, side):
        """Tool rotation for finger direction z: the line through the two fingertips (tool y) parallel to
        the face, so both tips touch; the palm (tool x) turned toward the box."""
        sy = 1.0 if side == "left" else -1.0
        n_in = np.array([0.0, -sy, 0.0])
        y = np.cross(n_in, z)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        if x @ n_in < 0:
            x, y = -x, -y
        return np.column_stack([x, y, z])

    # checks --------------------------------------------------------------------------
    def clear(self, XN, a, L, b, s, theta):
        d = self.K.d
        P = {s_: self.pts.world(d, s_) for s_ in self.star1.SIDES}
        allp = np.vstack(list(P.values()))
        if allp[:, 2].min() < self.T + TABLE_CLEAR:
            return "table"
        if np.any((allp[:, 0] < TORSO[0]) & (np.abs(allp[:, 1]) < TORSO[1]) & (allp[:, 2] > self.T)):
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

    def solve(self, tasks, q0):
        q, ok, ep, er, margin = self.K.solve(tasks, q0)
        if not ok:
            q2 = self.K.solve(tasks, self.kin.rest_q())
            if q2[1]:
                q, ok, margin = q2[0], True, q2[4]
                self.K.set_q(q)
        return q, ok, margin

    def flick(self, XN, a, L, b, s):
        """(ok, why, margin, theta_r) for one flick."""
        if s < 0 and XN - b < TABLE_FRONT - 1e-9:
            return False, "falls off", 0.0, 0.0
        e = min(CORNER, 0.3 * min(a, b))
        th_r, _ = release_angle(a, b, math.hypot(a - e, e))
        why = "ik"
        for zi, (zl, zr) in enumerate(zip(self.zdirs(s, "left"), self.zdirs(s, "right"))):
            z = {"left": zl, "right": zr}

            def tasks(p):
                return {sd: dict(tool="flick", pos=p[sd], rot=self.hand_rot(z[sd], sd)) for sd in self.star1.SIDES}

            p0 = {sd: self.contact(XN, a, L, b, s, 0.0, sd, DEPTH) for sd in self.star1.SIDES}
            p1 = {sd: self.contact(XN, a, L, b, s, th_r, sd, DEPTH) for sd in self.star1.SIDES}
            q, ok, mg = self.solve(tasks(p0), self.kin.rest_q())
            if not ok:
                continue
            r = self.clear(XN, a, L, b, s, 0.0)
            if r:
                why = r
                continue
            # approach: straight in along the face normal
            pa = {sd: p0[sd] + (1 if sd == "left" else -1) * np.array([0, APPROACH + DEPTH, 0]) for sd in p0}
            qa, ok, m2 = self.solve(tasks(pa), q)
            if not ok or np.abs(qa - q).max() > MAX_JUMP or self.clear(XN, a, L, b, s, 0.0):
                why = "approach"
                continue
            margin = min(mg, m2)
            good = True
            for k in range(1, N_LINE + 1):
                t = k / N_LINE
                pk = {sd: p0[sd] + t * (p1[sd] - p0[sd]) for sd in p0}
                qk, ok, mk = self.solve(tasks(pk), q)
                if not ok or np.abs(qk - q).max() > MAX_JUMP:
                    why, good = f"line{k}", False
                    break
                r = self.clear(XN, a, L, b, s, t * th_r)
                if r:
                    why, good = f"line{k}:{r}", False
                    break
                q, margin = qk, min(margin, mk)
            if good:
                return True, "", float(margin), th_r
        return False, why, 0.0, th_r

    def drag(self, a, L, b, XN):
        """Left palm down on the box top, at the side zone and at the work place (right hand: mirror)."""
        top = self.T + b + 0.002
        x = XN + min(a / 2, 0.10)
        zd = np.array([0.0, 0.0, -1.0])
        ok_all, mg = True, np.inf
        q = self.kin.rest_q()
        for y in (SIDE_ZONE_Y + L / 2, 0.0):
            q, ok, m = self.solve({"left": dict(tool="palm", pos=np.array([x, y, top]), zdir=zd)}, q)
            ok_all &= ok
            mg = min(mg, m)
        return bool(ok_all), float(mg if ok_all else 0.0)


def run_one(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    T, boxes_ = job
    st = Study(T)
    rows = []
    for (S, M, L) in boxes_:
        r = dict(size=[S, M, L])
        for kind, (a, b) in (("stand_flat", (S, M)), ("flat_stand", (M, S))):
            res = {}
            for s, dn in ((+1, "away"), (-1, "toward")):
                for XN in XN_GRID:
                    ok, why, mg, th = st.flick(XN, a, L, b, s)
                    res[f"{dn}@{XN:.2f}"] = [ok, why, mg, math.degrees(th)]
            r[kind] = res
        r["drag"] = {f"{XN:.2f}": st.drag(M, L, S, XN) for XN in (XN_GRID[0], XN_GRID[2])}
        rows.append(r)
    return T, rows


def summarise(T, rows):
    def best(res, dirs=("away", "toward")):
        c = [(v[2], k) for k, v in res.items() if v[0] and k.split("@")[0] in dirs]
        return max(c) if c else None

    one = [None if x is None else x[0] for x in (best(r["stand_flat"]) for r in rows)]
    two = []
    two_noreplace = 0
    for r in rows:
        b1, b2 = best(r["flat_stand"]), best(r["stand_flat"])
        two.append(None if (b1 is None or b2 is None) else min(b1[0], b2[0]))
        # without placing the box again: away then away from XN + M, or toward then toward from XN - S
        S, M, L = r["size"]
        ok = False
        for XN in XN_GRID:
            for dn, nxt in (("away", XN + M), ("toward", XN - S)):
                if r["flat_stand"].get(f"{dn}@{XN:.2f}", [False])[0]:
                    k2 = min(XN_GRID, key=lambda g: abs(g - nxt))
                    if abs(k2 - nxt) < 0.026 and r["stand_flat"].get(f"{dn}@{k2:.2f}", [False])[0]:
                        ok = True
        two_noreplace += ok
    drag = [any(v[0] for v in r["drag"].values()) for r in rows]
    margins = [x for x in one + two if x is not None]
    places = {}
    for r in rows:
        for kind in ("stand_flat", "flat_stand"):
            for k, v in r[kind].items():
                if v[0]:
                    places[k] = places.get(k, 0) + 1
    return dict(T=T, one=float(np.mean([x is not None for x in one])),
                two=float(np.mean([x is not None for x in two])),
                two_noreplace=float(two_noreplace / len(rows)),
                drag=float(np.mean(drag)),
                margin=float(np.mean(margins)) if margins else 0.0,
                places=dict(sorted(places.items(), key=lambda kv: -kv[1])[:6]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heights", type=float, nargs="+",
                    default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05])
    ap.add_argument("--boxes", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default=os.path.join(HERE, "cache", "table_study.json"))
    args = ap.parse_args()
    import boxes
    rng = np.random.default_rng(args.seed)
    bx = [tuple(float(v) for v in np.sort(boxes.random_box(rng).size)) for _ in range(args.boxes)]
    # sorted (S, M, L): random_box gives (M, L, S) sorted inside as S <= M <= L
    jobs = [(T, bx[i:i + args.chunk]) for T in args.heights for i in range(0, len(bx), args.chunk)]
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(run_one, jobs))
    per_T = {}
    for T, rows in out:
        per_T.setdefault(T, []).extend(rows)
    summ = [summarise(T, per_T[T]) for T in sorted(per_T)]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(settings=dict(V_FLICK=V_FLICK, E_MARGIN=E_MARGIN, XN_GRID=XN_GRID, boxes=bx),
                       summary=summ, rows={str(T): per_T[T] for T in per_T}), f, indent=1)
    print(f"{len(bx)} boxes, {time.time() - t0:.0f} s")
    print(f"{'table':>6} {'1 flick':>8} {'2 flicks':>9} {'2 no re-place':>14} {'drag':>6} {'margin':>7}  most used places")
    for s in summ:
        pl = ", ".join(f"{k} {v}" for k, v in list(s["places"].items())[:4])
        print(f"{s['T']:6.2f} {s['one']:8.2f} {s['two']:9.2f} {s['two_noreplace']:14.2f} {s['drag']:6.2f} "
              f"{s['margin']:7.2f}  {pl}")


if __name__ == "__main__":
    main()
