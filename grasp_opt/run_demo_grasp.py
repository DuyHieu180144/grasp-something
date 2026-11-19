"""Plan a grasp of an object with the right Inspire hand, pick it at A, lift it 20 cm, turn it a
full turn about the wrist axis (holding test), put it down at B (20 cm to the right), check the plan
in simulation, then show the best plans in the MuJoCo viewer.

    python run_demo_grasp.py --object cup_small            # plan + select + open the viewer
    python run_demo_grasp.py --object cup_small --no-view --gif
    python run_demo_grasp.py --object cup_small --replay 0 # viewer on plan #0 of results_cup_small/plans.json
    python run_demo_grasp.py --object cup_small --hold     # force a wrap (palm + fingers)
    python run_demo_grasp.py --object cup_small --pinch    # force a fingertip pinch

Grasp kind (choose_mode; size thresholds measured on the hand by measure_hand.py): an object the
hand can only close around is WRAPPED (palm + thumb + index + middle ...), one it can only span with
the fingertips is PINCHED (thumb against index + middle); if both fit, by mass: up to
demo_grasp.PINCH_MASS_MAX (0.4 kg) pinched, heavier wrapped.  --hold / --pinch force the kind.
The 2-finger pinch only for objects too small for index + middle side by side, or as the very last
resort.  Always 3 fingers or more otherwise.

Search ("try a little, change only after repeated failures"):
  - height bands, the middle first (h = 0.5, +-0.07 still counts as the middle), then 0.4 / 0.6 ...
  - in a band: rounds of SIM_ROUND (3) different hand poses; the band is left after MAX_FAIL_ROUNDS
    (2) rounds in a row without a solid grasp with the thumb OPPOSITE the other fingers
    (>= demo_grasp.OPPOSED_MIN_DEG, like a toy figure's 'C' hand)
  - each kind gets BANDS_PER_TURN (2) bands in a row, then the next kind takes its turn
  - the first solid opposed grasp ends the search: only N_POSES - 1 (2) other hand poses at the
    same place are added (already simulated ones, else one more round), and the 3 are compared.
  STEP 1  wrist poses on a grid at the band's heights, right-hand rule (demo_grasp.wrist_ok), quick
          torch pre-screen (open hand not in the object, >= TABLE_CLEAR from the table, fingers reach)
  STEP 2  exact check per candidate with MuJoCo's own geometry, in parallel (demo_grasp.Evaluator),
          only until there is enough to simulate: close each finger alone until it touches ->
          PLANNED contacts; force LP (one fixed squeeze, incl. the object turned about the wrist
          axis); approach path from the right / front / back / above
  STEP 3  simulate (1 nominal + 8 noisy runs: lift 20 cm, turn 360 deg, carry, place); solid =
          >= 8/9 runs succeed (no drop, slip < 20 mm, placed at B, hand >= 5 mm from the table).
Friction: rubber finger pads scene.MU_FINGER, plastic palm (object's MU_OBJ counts there).
Dots: cyan / yellow = planned contact on the object / hand, red = actual contact, white line =
planned -> actual of the same link, purple (--show-human) = human reference contacts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import mujoco
import numpy as np
import torch

import demo_grasp as dg
import scene

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_demo")
TEMPLATE = os.path.join(HERE, "human_grasp_cup.json")
NOISE = 8
BATCH = 60          # exact checks per batch (20 workers x 3)
SIM_ROUND = 3       # plans simulated per round: 3 different hand poses, strongest by the force LP first
MAX_FAIL_ROUNDS = 2 # a height band is left after this many rounds in a row without a solid grasp
N_POSES = 3         # result: the first solid grasp + up to 2 other hand poses at the same place
BANDS_PER_TURN = 5  # height bands one grasp kind tries in a row before the next kind (all: kind first)
# Hard wrist limits for every object (a human hand cannot do more): the hand may turn 90 deg about
# the palm normal (roll) and tilt down to straight above (tilt), but is never turned over (180 deg).
MAX_ROLL, MAX_TILT = 90.0, 90.0
DEFAULT_TEMPLATE = os.path.join(HERE, "grasp_default.json")
STATS = dict(grid=0, prescreen=0, checked=0, cand_ok=0, cand_fail=0, plans=0, sim_plans=0, runs=0, runs_ok=0)

# ----------------------------------------------------------------------------- log
B, DIM, RST = "\033[1m", "\033[2m", "\033[0m"
CY, GR, YE, RD = "\033[96m", "\033[92m", "\033[93m", "\033[91m"


def step(msg):
    print(f"\n{B}{CY}══ {msg} ══{RST}", flush=True)


def info(msg):
    print(f"   {msg}", flush=True)


def good(msg):
    print(f"{B}{GR}✓ {msg}{RST}", flush=True)


def warn(msg):
    print(f"{B}{YE}⚠ {msg}{RST}", flush=True)


def bad(msg):
    print(f"{B}{RD}✗ {msg}{RST}", flush=True)


def short(link):
    return dg.NAME_OF_LINK.get(link, link.replace("_intermediate", "_int").replace("_proximal", "_prox"))


# ----------------------------------------------------------------------------- workers
_W = {}


def _init(template):
    torch.set_num_threads(1)
    _W["ev"] = dg.Evaluator(template)


def _eval(cand):
    return _W["ev"].evaluate(cand)


def _job(args):
    plan, noise = args
    ev = _W["ev"]
    r = scene.run_task(ev.m, ev.d, ev.I, ev.rest, plan, noise)
    r.pop("contacts_sq", None)
    return r


def _ping(_):
    return True


# ----------------------------------------------------------------------------- grasp kind by size
VI_MODE = {"wrap": "NẮM (lòng bàn tay + ngón cái + trỏ + giữa …)", "pinch": "NHÓN (chỉ đầu ngón, không lòng bàn tay)"}
VI_KIND = {"wrap": "NẮM", "pinch3": "NHÓN 3 NGÓN", "pinch2": "NHÓN 2 NGÓN"}
KINDS = ["wrap", "pinch3", "pinch2"]     # search order of this run (set in main)


def kind_order(c):
    """Grasp kinds to try, in order (c = choose_mode()).  Always 3 fingers or more: wrap (palm +
    thumb + index + middle ...) or the 3-finger pinch; the 2-finger pinch only when the object is
    too small for index + middle side by side, or as the very last resort (main() skips it if a
    grasp with 3 fingers or more holds).  A pinch is never tried on an object too heavy for it."""
    pinch = ["pinch3"] if c["use3"] else []
    if c["forced"] == "wrap":
        return ["wrap"]
    if c["forced"] == "pinch":
        return pinch + ["pinch2"]
    if c["mode"] == "wrap":
        return ["wrap"] + ((pinch + ["pinch2"]) if c["pinch_ok"] and not c["heavy"] else [])
    return pinch + (["wrap"] if c["wrap_ok"] else []) + ["pinch2"]


def width_profile(ev, hs=tuple(np.round(np.arange(0.1, 0.91, 0.1), 2)), res=0.002):
    """Narrowest horizontal width of the object at each height h (fraction of its height), from SDF
    slices of the object at rest: what the hand would have to close around at that height."""
    V = np.vstack(scene.object_vertices(ev.m, mujoco.MjData(ev.m), ev.I))
    Vw = ev.xo + V @ ev.Ro.T
    lo, hi = Vw[:, :2].min(0) - 0.005, Vw[:, :2].max(0) + 0.005
    z0, H = Vw[:, 2].min(), float(np.ptp(Vw[:, 2]))
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], res), np.arange(lo[1], hi[1], res), indexing="ij")
    angs = np.radians(np.arange(0.0, 180.0, 10.0))
    dirs = np.stack([np.cos(angs), np.sin(angs)], 1)
    out = []
    for h in hs:
        P = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0 + h * H)], 1)
        with torch.no_grad():
            sd, _ = ev.field.query(torch.tensor((P - ev.xo) @ ev.Ro))
        ins = P[sd.numpy() < 0, :2]
        out.append((float(h), float(np.ptp(ins @ dirs.T, axis=0).min()) + res if len(ins) >= 3 else float("nan")))
    return out


def choose_mode(ev, T, force=None):
    """Grasp kind from the object's size compared with the hand, then its mass.

    wrap_ok: the hand can close around it (demo_grasp.WRAP_D_MIN..WRAP_D_MAX across,
    WRAP_L_MIN along the fingers' row): side wrap = some height whose width fits and the object
    tall enough for index + middle above the table clearance; wrap from above = the narrow
    horizontal width fits and the long one holds index + middle.
    pinch_ok: the fingertips can span its narrow width (<= demo_grasp.PINCH_D_MAX).
    Both possible: a pinch if the object is light enough for it (demo_grasp.PINCH_MASS_MAX), else
    a wrap.  force = "wrap" (--hold) / "pinch" (--pinch), or the template "mode", forces the kind:
    only that kind is tried, whatever the size and mass rules say."""
    prof = width_profile(ev)
    tall = ev.geo["H"] - dg.TABLE_CLEAR >= dg.WRAP_L_MIN
    side = [h for h, w in prof if tall and dg.WRAP_D_MIN <= w <= dg.WRAP_D_MAX]
    top = dg.WRAP_D_MIN <= ev.axes["L_short"] <= dg.WRAP_D_MAX and ev.axes["L_long"] >= dg.WRAP_L_MIN
    w_min = min([w for _, w in prof if w == w] + [ev.axes["L_short"]])
    c = dict(prof=prof, side=side, top=top, wrap_ok=bool(side or top), pinch_ok=w_min <= dg.PINCH_D_MAX,
             w_min=w_min, m_max=dg.pinch_mass_max(), heavy=ev.mass > dg.pinch_mass_max(),
             use3=ev.axes["L_long"] >= dg.TRIPOD_LEN_MARGIN + 0.018 or ev.axes["H"] >= dg.PINCH3_ROW_MIN,
             forced=force or (T.get("mode") if T.get("mode") in ("wrap", "pinch") else None))
    if c["forced"]:
        c["mode"] = c["forced"]
        c["why"] = (f"ép bằng --{'hold' if force == 'wrap' else 'pinch'}" if force else "template ép")
    elif c["wrap_ok"] and c["pinch_ok"]:
        if c["heavy"]:
            c["mode"], c["why"] = "wrap", (f"nắm và nhón đều vừa; vật {ev.mass:.2f} kg > {c['m_max']:.2f} kg "
                                           f"(nhón giữ được tối đa) → phải nắm")
        else:
            c["mode"], c["why"] = "pinch", (f"nắm và nhón đều vừa; vật {ev.mass:.2f} kg ≤ {c['m_max']:.2f} kg → nhón "
                                            f"(--hold để ép nắm)")
    elif c["wrap_ok"]:
        c["mode"], c["why"] = "wrap", "chỉ nắm vừa"
    elif c["pinch_ok"]:
        c["mode"], c["why"] = "pinch", "chỉ nhón vừa"
    else:
        c["mode"], c["why"] = "wrap", "không kiểu nào vừa theo kích thước → vẫn thử nắm"
    return c


# ----------------------------------------------------------------------------- height bands
BAND_STEP = 0.1          # grasp height bands: the middle (h = 0.5) first, then +-0.1, +-0.2, ...
N_BANDS = 5              # 0.5 | 0.4 0.6 | 0.3 0.7 | 0.2 0.8 | 0.1 0.9  (rim / top: band 5)
ACCEPT_RATE = 8 / 9      # solid = succeeds in >= 8 of the 9 simulated runs (with the 360 deg turn)
ENOUGH_PLANS = SIM_ROUND * MAX_FAIL_ROUNDS   # exact checks of a band stop once this many clean plans exist
N_EVAL = 240             # pre-screened candidates checked per band at most


def band_heights(k):
    return [0.5] if k == 0 else [round(0.5 - k * BAND_STEP, 2), round(0.5 + k * BAND_STEP, 2)]


BAND_TOL = 0.02         # the finger pads land a little off the aimed height: up to 0.07 still counts as the middle


def band_of(h):
    """Height band of a grasp from the mean height of its finger contacts: 0 while within
    BAND_STEP / 2 + BAND_TOL of the middle, then one band per BAND_STEP."""
    return max(0, int(math.ceil((abs(h - 0.5) - BAND_STEP / 2 - BAND_TOL) / BAND_STEP - 1e-9)))


def accepted(x, max_band=99, opposed=False):
    """Solid (>= ACCEPT_RATE of the runs), rules kept, height band <= max_band; opposed=True: the
    thumb must also be opposite the other fingers (demo_grasp.OPPOSED_MIN_DEG)."""
    p, s_ = x[0], x[1]
    return (s_["rate"] >= ACCEPT_RATE - 1e-9 and not p.get("violations") and band_of(p["grasp_h"]) <= max_band
            and (p.get("opposed", False) or not opposed))


# ----------------------------------------------------------------------------- candidates
def _pose_keys(R, t, u):
    return [np.r_[np.round(t[i] * 1000), np.round(R[i].ravel(), 2), np.round(u[i], 2)].tobytes() for i in range(len(t))]


def _new_only(R, t, u, seen):
    """Mask of poses not generated before (in an earlier band); remembers the new ones."""
    keys = _pose_keys(R, t, u)
    keep = np.array([k not in seen for k in keys], dtype=bool)
    seen.update(k for k, m_ in zip(keys, keep) if m_)
    return keep


def soft_select(pre, fingers, rng, n_eval, palm_ok=-0.003, palm_max=None):
    """Pre-screen WITHOUT throwing away near misses.

    Hopeless (dropped): the open hand deep in the object (> 15 mm), the palm in the object
    (> 6 mm), the open hand clearly closer to the table than TABLE_CLEAR, or a needed finger that
    even fully closed stays > 10 mm away from the object.  Everything else is kept and ordered:
    clean poses first (random order), then the near misses, smallest violation first.  palm_max:
    the palm should touch (wrap): a palm farther than this counts as a violation.
    Returns (indices, n_clean, n_near)."""
    rd = np.stack([pre["reach_depth"][f] for f in fingers], 1)          # < 0: reaches
    hopeless = ((pre["open_clear"] < -0.015) | (pre["palm_clear"] < -0.006)
                | (pre["env_clear"] < dg.TABLE_CLEAR - 0.002) | (rd > 0.010).any(1))
    pen = (np.maximum(0, -0.010 - pre["open_clear"]) + np.maximum(0, palm_ok - pre["palm_clear"])
           + np.maximum(0, dg.TABLE_CLEAR - pre["env_clear"]) + np.maximum(0, rd).sum(1))
    if palm_max is not None:
        pen = pen + np.maximum(0, pre["palm_clear"] - palm_max)
    clean = np.where(~hopeless & (pen <= 0))[0]
    near = np.where(~hopeless & (pen > 0))[0]
    idx = np.r_[rng.permutation(clean), near[np.argsort(pen[near])]].astype(int)[:n_eval]
    return idx, len(clean), len(near)


def wrap_grid(T, hs):
    """Wrist-pose grid of a wrap at the heights hs: palm against the object (standoff 0 / 2 mm),
    round the object on the right-hand side (theta, template natural.theta_range_deg, default
    -90 (front) .. 90 (back)), tilted from level to straight down, rolled about the palm normal."""
    nat = T.get("natural", {})
    th_lo, th_hi = nat.get("theta_range_deg", [-90, 90])
    tmax, rmax = nat.get("max_tilt_deg", MAX_TILT), nat.get("max_roll_deg", MAX_ROLL)
    tilts = tuple(nat.get("tilts", (0.0, tmax / 3, 2 * tmax / 3, tmax)))
    rolls = tuple(nat.get("rolls", (-rmax, -rmax / 2, 0.0, rmax / 2, rmax)))
    return dict(thetas=np.arange(th_lo, th_hi + 1, 30.0), hs=tuple(hs), standoffs=(0.0, 0.002),
                tilts=tuple(t for t in tilts if 0 <= t <= MAX_TILT), rolls=tuple(r for r in rolls if abs(r) <= MAX_ROLL),
                yaws=(1.0, 1.3), offsets=[(0.0, -0.045), (0.0, -0.03), (0.0, -0.015), (-0.015, -0.03), (0.015, -0.03)])


def wrap_candidates(ev, T, hs, k, rng, n_eval, seen):
    L = wrap_grid(T, hs)
    R, t, yaw, meta = dg.sample_wrist_poses(ev.field, ev.geo, ev.xo, ev.Ro, thetas=L["thetas"], hs=L["hs"],
                                            standoffs=L["standoffs"], tilts=L["tilts"], rolls=L["rolls"],
                                            yaws=L["yaws"], offsets=L["offsets"],
                                            anchor=T.get("natural", {}).get("anchor", "ray"))
    n_grid = len(t)
    keep = dg.wrist_ok(R) & _new_only(R, t, yaw[:, None], seen)
    R, t, yaw, meta = R[keep], t[keep], yaw[keep], [m_ for m_, k_ in zip(meta, keep) if k_]
    if len(t) == 0:
        return [], n_grid, 0, 0
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, t, yaw)
    idx, n_clean, n_near = soft_select(pre, ("thumb", "index"), rng, n_eval, palm_max=0.004)
    return [dict(source=f"mức {k}", id=int(i), R=R[i].tolist(), pos=t[i].tolist(), u=[0, 0, 0, 0, 0, float(yaw[i])],
                 names=None, meta=dict(meta[i], mode="wrap"), mode="wrap") for i in idx], n_grid, n_clean, n_near


MAX_GRID = 60000                           # wrist poses pre-screened per grasp kind and band at most
PINCH_LIFT_CLEAR = dg.TABLE_CLEAR + 0.0005  # a pinch pose is raised until the hand is this far above the table
PINCH_TIP_BAND = (0.1, 0.9)                # thumb tip and finger tip(s) heights, fraction of the object height


def pinch_candidates(ev, zfracs, k, rng, n_eval, n_fingers, seen):
    """Fingertip-pinch candidates: thumb vs index ("pinch2") or thumb vs index + middle side by
    side ("pinch3"), squeezing across the object's horizontal box axes (dg.sample_pinch_axis), the
    squeeze centred at the heights zfracs.  Each pose is first raised until the hand clears the
    table by PINCH_LIFT_CLEAR; then the thumb tip and finger tip(s) must still be within
    PINCH_TIP_BAND of the object height.  Right-hand wrist rule, torch pre-screen with the pinch
    preshape open and the finger(s) closed a bit past the touch shape, near misses kept."""
    kw = dict(zfracs=tuple(zfracs))
    if n_fingers == 2:
        kw["phis"] = (-10.0, 0.0, 10.0)
    R, t, u_open, meta = dg.sample_pinch_axis(ev.hand.m, ev.axes, n_fingers, **kw)
    keep = dg.wrist_ok(R) if len(t) else np.zeros(0, bool)
    R, t, u_open, meta = R[keep], t[keep], u_open[keep], [m_ for m_, k_ in zip(meta, keep) if k_]
    if len(t) > MAX_GRID:       # bound the pre-screen time: a random part of a very fine grid
        sub = np.sort(rng.choice(len(t), MAX_GRID, replace=False))
        R, t, u_open, meta = R[sub], t[sub], u_open[sub], [meta[i] for i in sub]
    if len(t) == 0:
        return [], 0, 0, 0
    fingers = ("thumb", "index", "middle") if n_fingers == 2 else ("thumb", "index")
    u_closed = u_open.copy()
    for f in fingers[1:]:
        u_closed[:, scene.FINGER_ACT[f]] = np.minimum([m_["index_touch"] + 0.25 for m_ in meta], scene.U_HI[0])
    u_closed[:, 4] = np.minimum([m_["thumb_curl"] + 0.2 for m_ in meta], scene.U_HI[4])
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, t, u_open[:, 5], u_open=u_open, u_closed=u_closed)
    lift = np.maximum(0.0, PINCH_LIFT_CLEAR - pre["minz"])
    zf = np.array([m_.get("zfrac", 0.0) for m_ in meta]) + lift / ev.axes["H"]
    tips = np.stack([np.einsum("nij,nj->ni", R, np.array([m_[k_] for m_ in meta]))
                     for k_ in ("tip_thumb_h", "tip_fingers_h")], 1) + (t + lift[:, None] * [0, 0, 1])[:, None]
    # both ends of the squeeze (thumb tip, index / middle tips) must still face the object's side
    tips_f = (tips[..., 2] - ev.axes["zmin"]) / ev.axes["H"]
    ok = (tips_f >= PINCH_TIP_BAND[0]).all(1) & (tips_f <= PINCH_TIP_BAND[1]).all(1)
    t = t + lift[:, None] * np.array([0, 0, 1.0])
    key = np.c_[np.round(t * 1000), np.round(R.reshape(-1, 9), 2), u_open]
    _, first = np.unique(key, axis=0, return_index=True)          # several heights collapse to one
    first_m = np.zeros(len(t), bool)
    first_m[first] = True
    sel = np.where(ok & first_m)[0]
    sel = sel[_new_only(R[sel], t[sel], u_open[sel], seen)]
    R, u_open, u_closed, t = R[sel], u_open[sel], u_closed[sel], t[sel]
    meta = [dict(meta[i], zfrac=float(zf[i]), lift_mm=float(lift[i] * 1000)) for i in sel]
    if len(t) == 0:
        return [], int(len(ok)), 0, 0
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, t, u_open[:, 5], u_open=u_open, u_closed=u_closed)
    idx, n_clean, n_near = soft_select(pre, fingers, rng, n_eval, palm_ok=0.0)
    return [dict(source=f"mức {k}", id=int(i), R=R[i].tolist(), pos=t[i].tolist(), u=u_open[i].tolist(),
                 names=list(fingers), meta=meta[i], mode="pinch") for i in idx], int(len(ok)), n_clean, n_near


def make_groups(ev, T, kind, hs, k, rng, seen):
    if kind == "wrap":
        return [("nắm (lòng bàn tay + cái + trỏ + giữa …)", wrap_candidates(ev, T, hs, k, rng, N_EVAL, seen))]
    if kind == "pinch3":
        return [("nhón 3 ngón (cái ↔ trỏ + giữa)", pinch_candidates(ev, hs, k, rng, N_EVAL, 2, seen))]
    return [("nhón 2 ngón (cái ↔ trỏ)", pinch_candidates(ev, hs, k, rng, N_EVAL, 1, seen))]


def refine_candidates(plans, rng, n_each=16):
    """Small random changes (+-4 mm, +-4 deg) of the wrist pose of the given plans, same grasp kind."""
    from grasp_optimizer import rotvec_to_mat
    out = []
    for p in plans:
        R0, t0 = np.asarray(p["R"]), np.asarray(p["pos"])
        pinch = p["mode"] == "pinch"
        for k in range(n_each):
            dR = rotvec_to_mat(torch.tensor(rng.normal(0, math.radians(4), 3))[None])[0].numpy()
            dt = rng.normal(0, 0.004, 3)
            if pinch:
                dt[2] = abs(dt[2]) * 0.5            # a pinch already sits low: only nudge it up
            R1 = R0 @ dR
            if not dg.wrist_ok(R1):
                continue
            out.append(dict(source="tinh chỉnh", id=k, R=R1.tolist(), pos=(t0 + dt).tolist(),
                            u=list(p["u_opt"]) if pinch else [0, 0, 0, 0, 0, float(p["meta"].get("yaw", 1.3))],
                            names=list(p["fingers"]) if pinch else None, meta=dict(p.get("meta", {})), mode=p["mode"]))
    return out


# ----------------------------------------------------------------------------- scoring
def summarize(plan, rs):
    errs = [r["align_plan"]["mean_err"] for r in rs if r["align_plan"]["mean_err"] is not None]
    s = dict(rate=float(np.mean([r["success"] for r in rs])),
             push=float(np.median([r["push_mm"] for r in rs])),
             slip=float(np.median([r["slip_mm"] for r in rs])),
             slip_rot=float(np.median([r.get("slip_rot_mm", 0.0) for r in rs])),
             table=float(min(r["table_clear_mm"] for r in rs)),
             err=float(np.median(errs)) * 1000 if errs else 50.0,
             matched=float(np.mean([r["align_plan"]["n_match"] / r["align_plan"]["n_planned"] for r in rs])))
    # lower is better: object pushed / slipping / off plan, squeeze effort; force-LP safety factor as a bonus
    s["cost"] = (s["push"] + s["slip"] + s["slip_rot"] + 0.3 * s["err"] + 2.0 * sum(plan["tau"])
                 - min(plan["stats"]["alpha"], 5.0))
    return s


def plan_kind(p):
    return p["grasp_type"] if p["mode"] == "pinch" else "wrap"


def plan_order(p):
    """Before simulation: plans keeping every rule and without warnings first, then the thumb
    opposite the fingers, the band nearest the middle, the thumb closest to 180 deg (10 deg
    steps), then the strongest by the force LP."""
    return (len(p.get("violations", [])) > 0, len(p.get("warnings", [])) > 0, not p.get("opposed", False),
            band_of(p["grasp_h"]), -round(p.get("thumb_opp_deg", 0.0) / 10.0), -p["stats"]["alpha"])


def rank_key(x):
    """Accepted grasps (solid, rules kept) first: thumb opposite the fingers, the kind order of
    this run, band nearest the middle, then cost.  The others after them: success rate, rules,
    warnings, cost."""
    p, s_ = x[0], x[1]
    if accepted(x):
        kr = KINDS.index(plan_kind(p)) if plan_kind(p) in KINDS else len(KINDS)
        return (0, not p.get("opposed", False), kr, band_of(p["grasp_h"]), s_["cost"])
    return (1, -s_["rate"], len(p.get("violations", [])) > 0, len(p.get("warnings", [])) > 0, s_["cost"])


# ----------------------------------------------------------------------------- diversity
DIV_ROT, DIV_APPROACH, DIV_POS = 25.0, 30.0, 0.025   # deg, deg, m


def plan_diff(p, q):
    """How different two plans are: wrist rotation angle [deg], approach (retreat) direction angle
    [deg], wrist position distance [m]."""
    Rp, Rq = np.asarray(p["R"]), np.asarray(q["R"])
    rot = math.degrees(math.acos(np.clip((np.trace(Rp.T @ Rq) - 1) / 2, -1, 1)))
    ap = math.degrees(math.acos(np.clip(np.dot(p["retreat"], q["retreat"]), -1, 1)))
    pos = float(np.linalg.norm(np.asarray(p["pos"]) - np.asarray(q["pos"])))
    return rot, ap, pos


def is_different(p, q):
    rot, ap, pos = plan_diff(p, q)
    return (rot >= DIV_ROT or ap >= DIV_APPROACH or pos >= DIV_POS or p["grasp_type"] != q["grasp_type"]
            or p.get("thumb_close") != q.get("thumb_close"))


def pick_diverse(items, k, get=lambda x: x, fill=True):
    """Greedy: walk the (already sorted, best first) items and keep one only if it differs from
    every kept one; with fill=True, top up with the next best if fewer than k differ."""
    out = []
    for it in items:
        if all(is_different(get(it), get(o)) for o in out):
            out.append(it)
        if len(out) == k:
            return out
    if fill:
        out += [it for it in items if not any(it is o for o in out)][:k - len(out)]
    return out


def describe_diff(p, q):
    rot, ap, pos = plan_diff(p, q)
    bits = []
    if p["grasp_type"] != q["grasp_type"]:
        bits.append(f"kiểu cầm {q['grasp_type']}")
    if p.get("thumb_close") != q.get("thumb_close"):
        bits.append(f"ngón cái {q['thumb_mode']}")
    bits += [f"cổ tay lệch {rot:.0f}°", f"hướng vào lệch {ap:.0f}°", f"vị trí lệch {pos * 1000:.0f} mm"]
    return ", ".join(bits)


def pick_for_sim(plans, k, tried=()):
    """Up to k plans to simulate next: best first (plan_order), each different from the others and
    from the ones already simulated (another hand pose, not the same one again)."""
    out = []
    for p in sorted(plans, key=plan_order):
        if any(p is q for q in tried):
            continue
        if all(is_different(p, o) for o in list(tried) + out):
            out.append(p)
        if len(out) == k:
            break
    return out


def same_place(p, q):
    """Same grasp place (height within half a band), another hand pose (wrist turned / other approach)."""
    rot, ap, _ = plan_diff(p, q)
    return abs(p["grasp_h"] - q["grasp_h"]) <= BAND_STEP / 2 and (rot >= DIV_ROT or ap >= DIV_APPROACH)


def check_batches(pool, cands, Tm, tag, enough=ENOUGH_PLANS):
    """STEP 2 in batches of BATCH; stops once `enough` clean plans (no warning, no rule violation,
    thumb opposite the fingers) exist or every candidate was checked."""
    plans, why, n, n_ok = [], {}, 0, 0
    t0 = time.perf_counter()
    for b0 in range(0, len(cands), BATCH):
        batch = cands[b0:b0 + BATCH]
        for rs in pool.map(_eval, batch, chunksize=2):
            got = False
            for p, reason in rs:
                if p is None:
                    why[reason] = why.get(reason, 0) + 1
                else:
                    plans.append(p)
                    got = True
            n_ok += got
        n += len(batch)
        n_clean = sum(not p.get("warnings") and not p.get("violations") and p.get("opposed", False) for p in plans)
        info(f"lô {b0 // BATCH + 1}: đã kiểm tra {n}/{len(cands)} tư thế → {GR}đạt {n_ok}{RST}, "
             f"{RD}loại {n - n_ok}{RST} → {len(plans)} kế hoạch ({GR}{n_clean} sạch + cái đối diện{RST}, "
             f"{YE}{len(plans) - n_clean} khác{RST}) {DIM}({time.perf_counter() - t0:.1f} s){RST}")
        if n_clean >= enough:
            break
    Tm[f"{tag}: kiểm tra chính xác {n} ứng viên"] = time.perf_counter() - t0
    STATS["checked"] += n
    STATS["cand_ok"] += n_ok
    STATS["cand_fail"] += n - n_ok
    STATS["plans"] += len(plans)
    if why:
        info(f"{DIM}lý do loại nhiều nhất: " + "; ".join(f"{c} × {r.split(': ', 1)[-1]}" for r, c in
                                                     sorted(why.items(), key=lambda kv: -kv[1])[:3]) + RST)
    return plans, n


def simulate(pool, plans, Tm, tag):
    t0 = time.perf_counter()
    jobs = [(p, None) for p in plans] + [(p, 1000 * k + s_ + len(Tm) * 7919) for k, p in enumerate(plans)
                                         for s_ in range(NOISE)]
    res = pool.map(_job, jobs, chunksize=2)
    Tm[f"{tag}: mô phỏng {len(plans)} kế hoạch × {1 + NOISE}"] = time.perf_counter() - t0
    out = []
    for k, p in enumerate(plans):
        rs = [res[k]] + res[len(plans) + k * NOISE: len(plans) + (k + 1) * NOISE]
        out.append((p, summarize(p, rs), res[k]))
    n_ok = sum(r["success"] for r in res)
    STATS["sim_plans"] += len(plans)
    STATS["runs"] += len(res)
    STATS["runs_ok"] += n_ok
    fails = {}
    for r in res:
        if not r["success"]:
            fails[r["why"]] = fails.get(r["why"], 0) + 1
    info(f"đã mô phỏng {len(plans)} kế hoạch × {1 + NOISE} = {len(res)} lần chạy → {GR}thành công {n_ok}{RST}, "
         f"{RD}thất bại {len(res) - n_ok}{RST}" + (f" {DIM}({'; '.join(f'{c} × {w}' for w, c in fails.items())}){RST}"
                                                  if fails else ""))
    return out


# ----------------------------------------------------------------------------- drawing / viewer
def _cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def _caption(im, top, bottom, color):
    import PIL.ImageDraw
    dr = PIL.ImageDraw.Draw(im)
    W, H = im.size
    dr.rectangle([0, 0, W, 24], fill=(0, 0, 0))
    dr.text((8, 6), top, fill=color)
    if bottom:
        dr.rectangle([0, H - 40, W, H], fill=(0, 0, 0))
        for k, line in enumerate(bottom):
            dr.text((8, H - 36 + 16 * k), line, fill=(235, 235, 235))
    return im


def render_plan(ev, plan, path, label, color, show_human=False):
    import PIL.Image
    import PIL.ImageDraw
    m, d, I, rest = ev.m, ev.d, ev.I, ev.rest
    big, small = mujoco.Renderer(m, 400, 560), mujoco.Renderer(m, 300, 300)
    opt = mujoco.MjvOption()
    m.mat_rgba[I["obj_mat"], 3] = 0.5
    wide = _cam([0.11, 0.0, 0.08], 0.75, 90, -15)
    planned = plan["contacts_planned"]
    human = plan["human_points"] if show_human else None

    def closeups(**kw):
        xo, _ = scene.obj_frame(d, I)
        ims = []
        for az in (-40, 40, 140):
            small.update_scene(d, camera=_cam(xo + [0, 0, 0.05], 0.28, az, -20), scene_option=opt)
            scene.draw_contacts(m, d, I, small.scene, **kw)
            ims.append(small.render())
        return np.hstack(ims)

    scene.preview(m, d, I, rest, dict(plan, u_opt=plan["u_contact"]))
    row_plan = closeups(planned=planned, show_actual=False, human=human)
    frames, row_act = [], [None]
    t_sq = scene.T2["squeeze"][1]

    look = [None]
    phases = []

    def cb(dd, t):
        # the camera follows the object (smoothly): it is lifted 20 cm, turned and carried to B
        xo, _ = scene.obj_frame(dd, I)
        tgt = 0.7 * xo + 0.3 * np.array([0.10, 0.0, 0.06]) + np.array([0, 0, 0.04])
        look[0] = tgt if look[0] is None else look[0] + 0.15 * (tgt - look[0])
        wide.lookat[:] = look[0]
        big.update_scene(dd, camera=wide, scene_option=opt)
        scene.draw_contacts(m, dd, I, big.scene, planned, human=human)
        frames.append(PIL.Image.fromarray(big.render()))
        phases.append(next((n for n, (a_, b_) in scene.T2.items() if a_ <= t < b_), "final"))
        if row_act[0] is None and t >= t_sq - 1e-9:
            row_act[0] = closeups(planned=planned)
    res = scene.run_task(m, d, I, rest, plan, None, cb)
    m.mat_rgba[I["obj_mat"], 3] = 1.0
    al = res["align_plan"]
    lines = ["planned->actual: " + "  ".join(f"{short(k)} {'MISSED' if e is None else f'{e*1000:.0f}mm'}"
                                              for k, e in al["per_link"].items()),
             f"push {res['push_mm']:.1f} mm   unplanned: {', '.join(short(k) for k in al['unplanned']) or 'none'}"]
    for k, im in enumerate(frames):
        frames[k] = _caption(im, f"{label}   t={k*0.04:4.2f}s   {PHASE_VI.get(phases[k], phases[k])}", lines, color)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    sheet = PIL.Image.fromarray(np.vstack([row_plan, row_act[0]]))
    dr = PIL.ImageDraw.Draw(sheet)
    dr.text((8, 6), "PLAN before acting: cyan = on object, yellow = on hand" + (", purple = human" if show_human else ""),
            fill=(255, 255, 255))
    dr.text((8, 306), "ACTUAL after squeeze: red = real contacts, white = planned -> actual", fill=(255, 255, 255))
    sheet.save(path.replace(".gif", "_contacts.png"))
    big.close()
    small.close()


PHASE_VI = {"settle": "chuan bi", "approach": "tiep can", "insert": "dua tay vao", "thumb": "xoay ngon cai",
            "close": "khep ngon", "squeeze": "bop", "lift": "nhac len", "rotate": "xoay 360 quanh co tay",
            "carry": "mang sang B",
            "lower": "ha xuong", "open": "mo tay", "retreat": "rut tay", "final": "kiem tra"}


def _ascii(t):
    """MuJoCo's overlay font has no Vietnamese accents: strip them."""
    import unicodedata
    t = t.replace("đ", "d").replace("Đ", "D").replace("°", " deg")
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()


def _mm(dist):
    """Clearance for display: MuJoCo only measures up to the 12 mm check margin."""
    return "> 12 mm" if not np.isfinite(dist) or dist >= 0.012 else f"{dist * 1000:.0f} mm"


def _direction_words(v):
    """Where the hand comes from, in words (world: +x right, +y back, -y front, +z up)."""
    v = np.asarray(v, dtype=float)
    el = math.degrees(math.asin(np.clip(v[2], -1, 1)))
    horiz = ""
    if np.hypot(v[0], v[1]) > 0.3:
        az = math.degrees(math.atan2(v[1], v[0]))
        names = [(0, "ben phai"), (45, "phai-sau"), (90, "phia sau"), (135, "trai-sau"), (180, "ben trai"),
                 (-135, "trai-truoc"), (-90, "phia truoc"), (-45, "phai-truoc")]
        horiz = min(names, key=lambda n: abs((az - n[0] + 180) % 360 - 180))[1]
    if el > 60:
        return "tu tren xuong"
    if el > 20:
        return f"cheo tu tren, {horiz}"
    return f"ngang, {horiz}" if horiz else "ngang"


WARN_VI = {"a finger skims the table/box": "ngon sat mat ban", "approach grazes": "duong vao sat vat/ban",
           "force LP: cannot balance every disturbance within the finger limits": "tinh luc: chua du chac tren giay",
           "force LP: holds only with full friction and no safety margin": "tinh luc: giu duoc nhung khong du du phong",
           "open hand grazes the object": "tay mo da sat vat", "open hand grazes the table": "tay mo da sat ban"}


def overlay_rows(p, s_, name):
    """Few short rows for the viewer overlay (left label, right value)."""
    R = np.asarray(p["R"])
    palm_down = math.degrees(math.asin(np.clip(-R[2, 0], -1, 1)))      # palm normal below horizontal
    palm = ("up xuong" if palm_down > 60 else f"nghieng xuong {palm_down:.0f} deg" if palm_down > 15 else "huong ngang")
    fingers = {"thumb": "cai", "index": "tro", "middle": "giua", "ring": "ap ut", "pinky": "ut", "palm": "long tay"}
    quality = "tot" if s_["rate"] >= 8 / 9 and s_["slip"] < 5 else ("tam" if s_["rate"] >= 6 / 9 else "kem")
    rows = [
        (name, f"{p['grasp_type']}  -  chac {s_['rate'] * 9:.0f}/9 ({quality})"),
        ("Cam bang", " + ".join(fingers.get(c["finger"], c["finger"]) for c in p["contacts_planned"])
         + f"  (h = {p.get('grasp_h', float('nan')):.2f})"),
        ("Ban tay", f"{palm}, vao {_direction_words(p['retreat'])}"),
        ("Do chinh xac", f"truot khi xoay {s_.get('slip_rot', 0):.0f} mm, sau khi mang {s_['slip']:.0f} mm, "
                         f"day vat {s_['push']:.0f} mm, lech ke hoach {s_['err']:.0f} mm"),
        ("Cach ban", f">= {s_.get('table', float('nan')):.1f} mm"),
        ("Ngon cai doi", f"{p.get('thumb_opp_deg', float('nan')):.0f} deg so voi cac ngon kia (180 = doi dien)"),
        ("Du luc", f"chiu duoc {p['stats']['alpha']:.1f} lan tai"),
    ]
    for w_ in p.get("warnings", []):
        rows.append(("Fail nhe", WARN_VI.get(w_.split(" (")[0], w_)))
    if p.get("violations"):
        rows.append(("Canh bao", "cham sat mep: " + ", ".join(fingers.get(v.split(": ")[-1].split("@")[0], "?")
                                                            for v in p["violations"])))
    return [(_ascii(l), _ascii(r)) for l, r in rows]


def view(ev, plans, show_human=False, labels=None, infos=None):
    """Interactive MuJoCo viewer playing the given plans one after the other, in a loop (close the
    window to quit).  The terminal says which plan is playing."""
    import mujoco.viewer
    if isinstance(plans, dict):
        plans = [plans]
    labels = labels or [f"#{k}" for k in range(len(plans))]
    m, d, I, rest = ev.m, ev.d, ev.I, ev.rest
    m.mat_rgba[I["obj_mat"], 3] = 0.6
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = [0.11, 0.0, 0.08]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.7, 90, -18
        while v.is_running():
            for plan, label in zip(plans, labels):
                if not v.is_running():
                    break
                print(f"   {B}▶ đang chiếu {label}{RST}", flush=True)
                human = plan["human_points"] if show_human else None
                rows = infos[plans.index(plan)] if infos else [("Ke hoach", _ascii(label))]
                t_wall = time.time()

                def cb(dd, t):
                    if not v.is_running():
                        return
                    ph = next((n for n, (a_, b_) in scene.T2.items() if a_ <= t < b_), "final")
                    allrows = rows + [("Dang", f"{PHASE_VI.get(ph, ph)}  ({t:3.1f} s)")]
                    with v.lock():
                        v.user_scn.ngeom = 0
                        scene.draw_contacts(m, dd, I, v.user_scn, plan["contacts_planned"], human=human)
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 "\n".join(r[0] for r in allrows), "\n".join(r[1] for r in allrows)))
                    v.sync()
                    time.sleep(max(0.0, t - (time.time() - t_wall)))
                scene.run_task(m, d, I, rest, plan, None, cb, frame_every=0.01)
                time.sleep(1.0)


# ----------------------------------------------------------------------------- main
def report(out):
    for p, s_, _ in sorted(out, key=rank_key):
        col = GR if accepted((p, s_), opposed=True) else (YE if s_["rate"] >= 0.5 else RD)
        info(f"{col}{p['grasp_type']:7s} h={p['grasp_h']:.2f} (mức {band_of(p['grasp_h'])})  cái đối {p['thumb_opp_deg']:3.0f}°  "
             f"chắc {s_['rate'] * 9:.0f}/9  trượt khi xoay {s_['slip_rot']:5.1f} mm  cách bàn ≥ {s_['table']:4.1f} mm  "
             f"cổ tay: {pose_words(p)}"
             + (f"  vi phạm: {'; '.join(v.split(': ')[-1] for v in p['violations'])}" if p.get("violations") else "")
             + RST)


def pose_words(p):
    m_ = p.get("meta", {})
    bits = []
    if m_.get("tilt") is not None:
        bits.append(f"nghiêng {m_['tilt']:.0f}°")
    if m_.get("roll") is not None:
        bits.append(f"xoay {m_['roll']:.0f}°")
    bits.append(f"vào từ {_direction_words(p['retreat'])}")
    return ", ".join(bits)


def search_band(pool, ev, T, kind, k, rng, seen, Tm, max_band):
    """One height band of one grasp kind: grid + pre-screen, exact checks (only until there is
    enough to simulate), then rounds of SIM_ROUND different hand poses; the band is left after
    MAX_FAIL_ROUNDS rounds in a row without a solid opposed-thumb grasp.
    Returns (simulated triples, the winning triple or None, checked plans, simulated plans)."""
    hs = band_heights(k)
    tag = f"{kind} mức {k}"
    step(f"BƯỚC 1 · {VI_KIND[kind]} · mức độ cao {k}: tâm cầm ở h = {', '.join(f'{h:.1f}' for h in hs)}")
    t0 = time.perf_counter()
    groups = make_groups(ev, T, kind, hs, k, rng, seen)
    for gname, (cs, ng, nc, nn) in groups:
        info(f"{gname:40s} lưới {ng:6d} → lọc nhanh: {GR}đạt {nc}{RST}, {YE}gần đạt {nn}{RST} → kiểm tra tối đa {len(cs)}")
        STATS["grid"] += ng
        STATS["prescreen"] += len(cs)
    Tm[f"{tag}: lưới + lọc nhanh"] = time.perf_counter() - t0
    cands = [c for g in groups for c in g[1][0]]
    if not cands:
        warn("không có tư thế nào để kiểm tra ở mức này")
        return [], None, [], [], []
    step("BƯỚC 2 · Kiểm tra chính xác: khép từng ngón → điểm chạm, lực (cả khi xoay 360°), đường tiếp cận")
    plans, n_chk = check_batches(pool, cands, Tm, tag)
    rest = cands[n_chk:]                            # not checked yet (for more hand poses later)
    if not plans:
        warn("không có kế hoạch hợp lệ ở mức này")
        return [], None, [], [], []
    out, tried = [], []
    for rnd in range(MAX_FAIL_ROUNDS):
        sel = pick_for_sim(plans, SIM_ROUND, tried)
        if not sel:
            break
        tried += sel
        step(f"BƯỚC 3 · Mô phỏng lượt {rnd + 1}/{MAX_FAIL_ROUNDS}: {len(sel)} tư thế tay × {1 + NOISE} lần "
             f"(nhấc {scene.LIFT2 * 100:.0f} cm, xoay {scene.ROT_DEG:.0f}°, mang sang B, đặt xuống)")
        res = simulate(pool, sel, Tm, f"{tag} lượt {rnd + 1}")
        report(res)
        out += res
        win = [x for x in res if accepted(x, max_band, opposed=True)]
        if win:
            return out, sorted(win, key=rank_key)[0], plans, tried, rest
        if rnd + 1 < MAX_FAIL_ROUNDS:
            info(f"{YE}lượt {rnd + 1} chưa có cách nào đạt (≥ {ACCEPT_RATE * 9:.0f}/9, ngón cái đối diện) → thử lượt sau{RST}")
    return out, None, plans, tried, rest


def more_poses(pool, win, plans, tried, rest, scored, Tm, tag):
    """The winner + up to N_POSES - 1 other hand poses of the same grasp kind at the same place
    (same height, wrist turned or another approach): the ones already simulated, then the best
    untested ones (one round; a few more candidates are checked first if there are too few)."""
    poses = [win]
    kind = plan_kind(win[0])
    for x in sorted(scored, key=rank_key):
        if len(poses) < N_POSES and x is not win and plan_kind(x[0]) == kind and same_place(x[0], win[0]) and \
                all(is_different(x[0], q[0]) for q in poses):
            poses.append(x)
    need = N_POSES - len(poses)

    def untested():
        return [p for p in sorted(plans, key=plan_order) if not any(p is q for q in tried) and plan_kind(p) == kind
                and same_place(p, win[0]) and all(is_different(p, q[0]) for q in poses)]
    if need > 0 and len(pick_diverse(untested(), need, fill=False)) < need and rest:
        info(f"{DIM}chưa đủ tư thế tay khác ở chỗ này → kiểm tra thêm {min(len(rest), 2 * BATCH)} ứng viên{RST}")
        more, _ = check_batches(pool, rest[:2 * BATCH], Tm, f"{tag} thêm tư thế", enough=999)
        plans = plans + more
    if need > 0:
        sel = pick_diverse(untested(), need, fill=False)
        if sel:
            step(f"BƯỚC 4 · Đã có cách cầm đạt → thử thêm {len(sel)} tư thế tay khác ở cùng chỗ cầm (h ≈ {win[0]['grasp_h']:.2f})")
            res = simulate(pool, sel, Tm, f"{tag} tư thế khác")
            report(res)
            scored += res
            poses += sorted(res, key=rank_key)
    return poses[:N_POSES]


def main():
    global TEMPLATE, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--object", default=None,
                    help="any folder in objects/ (e.g. one made by add_object.py): uses objects/<name>/grasp.json "
                         "if present, else grasp_default.json; results go to results_<name>/")
    ap.add_argument("--out", default=None)
    ap.add_argument("--replay", type=int, default=None)
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--show-human", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    force = ap.add_mutually_exclusive_group()
    force.add_argument("--hold", action="store_true",
                       help="force a wrap (palm + thumb + index + middle ...), whatever the size / mass rules say")
    force.add_argument("--pinch", action="store_true",
                       help="force a fingertip pinch (3 fingers, 2 only if 3 cannot), whatever the size / mass rules say")
    args = ap.parse_args()
    OUT = os.path.abspath(args.out or (os.path.join(HERE, f"results_{args.object}") if args.object else OUT))
    os.makedirs(OUT, exist_ok=True)
    TEMPLATE = os.path.abspath(args.template)
    if args.object:   # object-only run: default rules + the object name, written next to the results
        own = os.path.join(HERE, "objects", args.object, "grasp.json")
        with open(own if os.path.exists(own) else DEFAULT_TEMPLATE) as f:
            tj = json.load(f)
        tj["object"] = args.object
        TEMPLATE = os.path.join(OUT, "template_used.json")
        with open(TEMPLATE, "w") as f:
            json.dump(tj, f, indent=2)
    torch.set_num_threads(14)

    if args.replay is not None:
        ev = dg.Evaluator(TEMPLATE)
        with open(os.path.join(OUT, "plans.json")) as f:
            e = json.load(f)[args.replay]
        step(f"MỞ MUJOCO VIEWER: kế hoạch #{args.replay} (lặp lại; đóng cửa sổ để thoát)")
        return view(ev, [e["plan"]], args.show_human, [f"kế hoạch #{args.replay}"],
                    infos=[overlay_rows(e["plan"], e["summary"], f"#{args.replay}")])

    rng = np.random.default_rng(args.seed)
    Tm = {}
    with open(TEMPLATE) as f:
        T = json.load(f)
    step(f"BƯỚC 0 · Chuẩn bị: vật '{T['object']}', tay Inspire (phải), 20 tiến trình song song")
    t0 = time.perf_counter()
    ev = dg.Evaluator(TEMPLATE)
    pool = Pool(20, initializer=_init, initargs=(TEMPLATE,))
    pool.map(_ping, range(40))
    t_setup = time.perf_counter() - t0
    info(f"vật: Ø{2 * ev.geo['R'] * 1000:.0f} mm × {ev.geo['H'] * 1000:.0f} mm, {ev.mass:.2f} kg;  nhiệm vụ: cầm ở A, "
         f"nhấc {scene.LIFT2 * 100:.0f} cm, xoay {scene.ROT_DEG:.0f}° quanh trục cổ tay, đặt xuống B cách "
         f"{scene.PLACE_DX * 100:.0f} cm (+x), sai số ≤ {scene.PLACE_TOL * 1000:.0f} mm")
    info(f"luật: tay luôn cách bàn ≥ {dg.TABLE_CLEAR * 1000:.0f} mm khi lập kế hoạch (≥ {scene.SIM_TABLE_CLEAR * 1000:.0f} mm "
         f"khi mô phỏng); tay phải đi vào từ phải / trước / sau / trên, không từ trái, không ngửa lòng bàn tay")
    cm = choose_mode(ev, T, "wrap" if args.hold else "pinch" if args.pinch else None)
    mode = cm["mode"]
    info("bề rộng hẹp nhất theo độ cao: " + "  ".join(f"h{h:.1f}:{w * 1000:.0f}" for h, w in cm["prof"]) + " mm")
    info(f"tay (measure_hand.py): NẮM vật rộng {dg.WRAP_D_MIN * 1000:.0f}–{dg.WRAP_D_MAX * 1000:.0f} mm, dài ≥ "
         f"{dg.WRAP_L_MIN * 1000:.0f} mm → {'VỪA' if cm['wrap_ok'] else 'không vừa'} "
         f"(ngang ở h = {', '.join(f'{h:.1f}' for h in cm['side']) or '-'}, từ trên: {'được' if cm['top'] else 'không'}); "
         f"NHÓN vật rộng ≤ {dg.PINCH_D_MAX * 1000:.0f} mm, nặng ≤ {cm['m_max']:.2f} kg → "
         f"{'VỪA' if cm['pinch_ok'] else 'không vừa'} (rộng {cm['w_min'] * 1000:.0f} mm, nặng {ev.mass:.2f} kg"
         f"{', nặng quá để nhón' if cm['heavy'] else ''})")
    good(f"kiểu cầm chính: {VI_MODE[mode]} — {cm['why']}")
    info(f"{DIM}khởi động {t_setup:.1f} s (một lần, không tính vào thời gian lập kế hoạch){RST}")

    t_plan0 = time.perf_counter()
    scored, seen = [], set()
    KINDS[:] = kind_order(cm)
    info(f"thứ tự thử: {' → '.join(VI_KIND[k_] for k_ in KINDS)}; mỗi kiểu: giữa vật trước, "
         f"{MAX_FAIL_ROUNDS} lượt × {SIM_ROUND} tư thế tay hỏng liên tiếp mới nới lên / xuống")
    # A band is left only after MAX_FAIL_ROUNDS rounds without a solid grasp WITH THE THUMB OPPOSITE
    # THE FINGERS; a kind is left only when no band gives one; grasps without an opposed thumb are
    # taken only when no opposed one holds anywhere.
    # schedule: each kind gets BANDS_PER_TURN height bands in a row (middle first), then the next
    # kind takes its turn; the 2-finger pinch only after every 3-finger kind, and only if no grasp
    # with 3 fingers or more holds at all
    three = [k_ for k_ in KINDS if k_ != "pinch2"]
    sched = [(k_, b) for b0 in range(0, N_BANDS, BANDS_PER_TURN) for k_ in three
             for b in range(b0, min(N_BANDS, b0 + BANDS_PER_TURN))]
    sched += [("pinch2", b) for b in range(N_BANDS)] if "pinch2" in KINDS else []
    win, prev = None, None
    for kind, k in sched:
        if kind == "pinch2" and three and any(accepted(x) for x in scored):
            break                                   # a grasp with 3 fingers or more holds: no 2-finger pinch
        if prev is not None and prev[0] != kind:
            warn(f"{VI_KIND[prev[0]]}: {BANDS_PER_TURN if prev[1] % BANDS_PER_TURN else 1} mức liền không đạt → "
                 f"chuyển sang {VI_KIND[kind]} (mức {k})")
        elif prev is not None:
            info(f"{YE}mức {prev[1]}: {MAX_FAIL_ROUNDS} lượt không đạt → nới "
                 f"{'thêm lên / xuống' if prev[1] else 'ra khỏi giữa'}: mức {k} (h = {', '.join(f'{h:.1f}' for h in band_heights(k))}){RST}")
        prev = (kind, k)
        lim = k if k < N_BANDS - 1 else 99          # last band: rim / top grasps count too
        out, w_, plans, tried, rest = search_band(pool, ev, T, kind, k, rng, seen, Tm, lim)
        scored += out
        if w_ is not None:
            good(f"Đạt: {w_[0]['grasp_type']} ở h = {w_[0]['grasp_h']:.2f}, ngón cái đối {w_[0]['thumb_opp_deg']:.0f}°, "
                 f"chắc {w_[1]['rate'] * 9:.0f}/9 → chỉ thử thêm tư thế tay khác ở chỗ này rồi dừng")
            win = (w_, plans, tried, rest, f"{kind} mức {k}")
            break
    poses = more_poses(pool, *win[:4], scored, Tm, win[4]) if win is not None else []
    if win is None and any(accepted(x) for x in scored):
        warn("Không có cách nào với ngón cái đối diện đạt → dùng cách đạt tốt nhất có ngón cái không đối diện")
    pool.close()
    t_plan = time.perf_counter() - t_plan0

    step("KẾT QUẢ")
    for k, v in Tm.items():
        info(f"{k:48s} {v:5.1f} s")
    info(f"{B}{'TỔNG THỜI GIAN LẬP KẾ HOẠCH':48s} {t_plan:5.1f} s{RST}")
    S_ = STATS
    print(f"\n   {B}THỐNG KÊ{RST}")
    info(f"tư thế cổ tay trong lưới            {S_['grid']:7d}")
    info(f"qua lọc nhanh (torch)              {S_['prescreen']:7d}")
    info(f"kiểm tra chính xác (MuJoCo)        {S_['checked']:7d}   → {GR}đạt {S_['cand_ok']}{RST}, {RD}loại {S_['cand_fail']}{RST}")
    info(f"kế hoạch hợp lệ                    {S_['plans']:7d}")
    info(f"kế hoạch đã mô phỏng               {S_['sim_plans']:7d}   ({1 + NOISE} lần mỗi kế hoạch)")
    info(f"lần chạy mô phỏng                  {S_['runs']:7d}   → {GR}thành công {S_['runs_ok']}{RST}, "
         f"{RD}thất bại {S_['runs'] - S_['runs_ok']}{RST}")
    if not scored:
        bad("Không tìm được cách cầm nào thỏa luật (không tự nới tiêu chuẩn).")
        return
    ranked = sorted(scored, key=rank_key)
    if poses:
        poses = sorted(poses, key=rank_key)
        print(f"\n   {B}{len(poses)} TƯ THẾ TAY Ở CÙNG CHỖ CẦM (h ≈ {poses[0][0]['grasp_h']:.2f}), mỗi tư thế {1 + NOISE} lần chạy:{RST}")
        for r_, (p, s_, _) in enumerate(poses):
            col = GR if accepted((p, s_), opposed=True) else (YE if s_["rate"] >= 0.5 else RD)
            info(f"{col}{'ABC'[r_]}  {p['grasp_type']:7s} cái đối {p['thumb_opp_deg']:3.0f}°  chắc {s_['rate'] * 9:.0f}/9  "
                 f"trượt khi xoay {s_['slip_rot']:4.1f} mm  đẩy {s_['push']:.1f} mm  cách bàn ≥ {s_['table']:.1f} mm  "
                 f"α={p['stats']['alpha']:.1f}  cổ tay: {pose_words(p)}{RST}")
        ranked = poses + [x for x in ranked if not any(x is q for q in poses)]
    print(f"\n   {B}#  kiểu     h    mức  đối  chắc  trượt-xoay trượt  đẩy    cách bàn  α     ngón cái            tiếp cận (rút tay về)   vi phạm / cảnh báo{RST}")
    for r_, (p, s_, _) in enumerate(ranked[:(len(poses) or 8)]):
        col = GR if accepted((p, s_)) else (YE if s_["rate"] >= 0.5 else RD)
        vi = "; ".join([v.split(": ")[-1] for v in p.get("violations", [])] + p.get("warnings", [])) or "-"
        info(f"{col}{r_:2d} {p['grasp_type']:7s} {p['grasp_h']:.2f} {band_of(p['grasp_h']):3d}  {p['thumb_opp_deg']:3.0f}° {s_['rate'] * 9:.0f}/9 "
             f"{s_['slip_rot']:6.1f}mm {s_['slip']:5.1f}mm {s_['push']:5.1f}mm {s_['table']:5.1f}mm  {p['stats']['alpha']:4.1f}  "
             f"{p['thumb_mode']:18s}  {p['approach']['insert_name']:12s} {_ascii(_direction_words(p['retreat'])):13s} {vi}{RST}")
    pb, sb, rb = ranked[0]
    if not accepted((pb, sb)):
        warn("Không có kế hoạch nào đạt (≥ 8/9 và đúng luật) — đây là cái tốt nhất tìm được")
    (good if accepted((pb, sb)) else bad)(
        f"CHỌN: {pb['grasp_type']} ({pb['label']}) ở h = {pb['grasp_h']:.2f}, ngón cái đối {pb['thumb_opp_deg']:.0f}° — "
        f"chắc {sb['rate'] * 9:.0f}/9, "
        f"ngón cái {pb['thumb_mode']}, đi vào '{pb['approach']['insert_name']}' từ {_ascii(_direction_words(pb['retreat']))}")
    info(f"{B}điểm chạm             kế hoạch→thực tế   lực KH   lực thật{RST}")
    for c in pb["contacts_planned"]:
        ea = rb["align_plan"]["per_link"].get(c["link"])
        info(f"{c['finger']:7s} ({short(c['link']):12s})  {'  LỆCH/MẤT' if ea is None else f'{ea * 1000:6.1f} mm'}       "
             f"{c['N']:5.1f} N   {rb['link_force'].get(c['link'], 0.0):5.1f} N")
    info(f"đẩy vật khi khép {rb['push_mm']:.1f} mm, trượt khi xoay {rb.get('slip_rot_mm', 0):.1f} mm, trượt sau khi mang "
         f"{rb['slip_mm']:.1f} mm, đặt lệch B {rb['final_off_mm']:.0f} mm, nghiêng {rb['final_tilt_deg']:.1f}°, "
         f"tay cách bàn ≥ {rb['table_clear_mm']:.1f} mm; chạm ngoài kế hoạch: {rb['align_plan']['unplanned'] or 'không'}")
    with open(os.path.join(OUT, "plans.json"), "w") as f:
        json.dump([dict(plan=p, summary=s_, nominal=r) for p, s_, r in ranked[:20]], f, indent=1, default=float)
    info(f"{DIM}đã lưu {os.path.join(OUT, 'plans.json')}{RST}")
    if args.gif:
        for fn in os.listdir(OUT):
            if fn.endswith((".gif", "_contacts.png")):
                os.remove(os.path.join(OUT, fn))
        for k, (p, s_, r) in enumerate(ranked[:3]):
            path = os.path.join(OUT, f"{k}_{p['grasp_type']}.gif")
            render_plan(ev, p, path, f"#{k} {p['grasp_type']} h={p['grasp_h']:.2f} robust {s_['rate'] * 9:.0f}/9",
                        (90, 255, 90) if r["success"] else (255, 90, 90), args.show_human)
            info(f"{DIM}đã lưu {path}{RST}")
    if not args.no_view:
        top3 = poses or pick_diverse(ranked, 3, get=lambda x: x[0])
        step(f"MỞ MUJOCO VIEWER: {len(top3)} cách cầm tốt nhất KHÁC NHAU, lần lượt và lặp lại "
             f"(chuột để xoay / phóng to; đóng cửa sổ để thoát)")
        labels = []
        for k, (p, s_, _) in enumerate(top3):
            labels.append(f"kiểu {'ABC'[k]}: {p['grasp_type']} h={p['grasp_h']:.2f} — {s_['rate'] * 9:.0f}/9")
            info(f"{B}kiểu {'ABC'[k]}{RST}: {labels[-1].split(': ', 1)[1]}" +
                 ("" if k == 0 else f"   {DIM}khác kiểu A: {describe_diff(top3[0][0], p)}{RST}"))
        view(ev, [x[0] for x in top3], args.show_human, labels,
             infos=[overlay_rows(p, s_, f"Kieu {'ABC'[k]}") for k, (p, s_, _) in enumerate(top3)])


if __name__ == "__main__":
    main()
