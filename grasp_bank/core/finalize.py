"""Step 4 helpers: variants of a good grasp (refinement), diversity, and the bank selection rules.

Refinement (variants of one checked plan, object frame):
  centring   the whole hand moved towards the centre of mass by 35 / 70 / 100 % of the vector from
             the squeeze line (thumb contact -> mean of the other contacts) to the centre of mass,
             so that the line passes closer to it (hold nearer the middle); generic, any object
  random     +-3 mm and a turn of up to 5 deg about the palm centre
Each variant goes through the exact check (step 2) again and, if it still grasps, through the
simulation (step 3).

Selection (per transition):
  main       up to MAIN_PER_TRANS, best first by sim.rank_key on the validation runs, each one
             different enough from those already taken (mid-palm point >= DIV_POS apart or the
             hand turned >= DIV_DEG, or another grasp kind); success rate >= MAIN_MIN_RATE
  reserve    up to RESERVE_TOTAL over the whole object: the next best validated grasps that did not
             make it (success rate >= RESERVE_MIN_RATE), taken round-robin over the transitions
"""
from __future__ import annotations

import math

import numpy as np

from . import hand as H
from .candidates import APPROACH, squeeze_lever  # noqa: F401  (squeeze_lever re-exported for callers)
from .objects import rot

MAIN_PER_TRANS = 10
RESERVE_TOTAL = 10
MAIN_MIN_RATE = 0.8
RESERVE_MIN_RATE = 0.6
DIV_POS, DIV_DEG = 0.015, 20.0
CENTRING_STEPS = (0.35, 0.7, 1.0)
N_RANDOM = 9
RAND_POS, RAND_DEG = 0.003, 5.0


def variants(o, plan, rng):
    """[(R, t, label)] around a checked plan (module doc)."""
    R, t = np.asarray(plan["R"], float), np.asarray(plan["t"], float)
    P = {c["finger"]: np.asarray(c["p_obj"], float) for c in plan["contacts"]}
    out = []
    if "thumb" in P and len(P) > 1:
        pt = P["thumb"]
        pf = np.mean([v for f, v in P.items() if f != "thumb"], axis=0)
        u = (pf - pt) / max(np.linalg.norm(pf - pt), 1e-9)
        r = o.com - pt
        perp = r - (r @ u) * u                               # from the squeeze line to the centre of mass
        if np.linalg.norm(perp) > 0.004:
            for f in CENTRING_STEPS:
                out.append((R.copy(), t + f * perp, f"dịch về trọng tâm {int(f * 100)}%"))
    c = t + R @ H.PALM_C                                     # turn about the palm centre
    for _ in range(N_RANDOM):
        Q = rot(rng.normal(size=3), math.radians(rng.uniform(0.0, RAND_DEG)))
        dt = rng.uniform(-RAND_POS, RAND_POS, 3)
        out.append((Q @ R, c + Q @ (t - c) + dt, "lệch nhỏ ngẫu nhiên"))
    return out


def candidate_from_plan(plan, R, t):
    """Step-2 candidate dict for a variant of `plan` (same thumb yaw, resting poses, table directions
    and the insertion directions the plan had free)."""
    poses = sorted(int(k) for k in plan["poses"])
    names = list(APPROACH)
    return dict(R=R, t=t, yaw=float(plan["yaw"]), gap=float(plan.get("gap") or 0.0), poses=poses,
                pose_ok=np.ones(len(poses), bool),
                pose_dir=np.array([plan["poses"][str(k) if str(k) in plan["poses"] else k]["down"] for k in poses]),
                approach=np.array([[n in plan["poses"][str(k) if str(k) in plan["poses"] else k]["approach"]
                                    for n in names] for k in poses]),
                human=float(plan.get("human", 0.0)))


def mid_palm(plan):
    R, t = np.asarray(plan["R"], float), np.asarray(plan["t"], float)
    return t + R @ H.PALM_C


def different(p, q):
    """Two grasps count as different: another kind, or the mid-palm points >= DIV_POS apart, or the
    hands turned >= DIV_DEG against each other."""
    if p["kind"] != q["kind"]:
        return True
    if np.linalg.norm(mid_palm(p) - mid_palm(q)) >= DIV_POS:
        return True
    Rp, Rq = np.asarray(p["R"]), np.asarray(q["R"])
    ang = math.degrees(math.acos(np.clip((np.trace(Rp.T @ Rq) - 1) / 2, -1, 1)))
    return ang >= DIV_DEG
