"""Pick the mug from the table and put it on the box: plan contacts first, then check them in physics.

    python run_grasp_opt.py                 # full pipeline + timing + images/GIFs in results/
    python run_grasp_opt.py --replay 0      # watch plan #0 of results/plans.json in the MuJoCo viewer
    python run_grasp_opt.py --check-fk      # torch kinematics == MuJoCo kinematics?

Pipeline:
  1. start poses   palm towards a surface point of the allowed region, random roll/standoff/thumb
  2. optimise      grasp_optimizer.optimize (dex-retargeting style cost + autograd), which also
                   gives the PLANNED contacts: per contact link a point on the mug and on the link
  3. keep          contacts touch (< 6 mm), no penetration (< 4 mm), clear of table and box
  4. approach      first collision-free (retreat direction x finger opening), kinematic check
  5. physics       1 nominal run of the task: approach, close, lift above the box, carry, lower
                   onto the box, open, retreat, settle.  Planned vs actual contacts at the end of
                   the closing phase.
  6. robustness    8 noisy runs (mug pose +-3 mm / 3 deg, friction -30 %, mass +20 %)
Images: cyan dot = planned contact on the mug, yellow = planned contact on the hand, red = actual
contact, white line = planned point -> mean actual contact of the same link.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
from multiprocessing import Pool  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import scene  # noqa: E402
from grasp_optimizer import GraspCost, ObjectField, TorchHand, optimize, rotvec_to_mat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CONTACT_LINKS = ["hand_base_link", "thumb_distal", "index_intermediate", "middle_intermediate",
                 "ring_intermediate", "pinky_intermediate"]
SHORT = {"hand_base_link": "palm", "thumb_distal": "thumb", "index_intermediate": "index",
         "middle_intermediate": "middle", "ring_intermediate": "ring", "pinky_intermediate": "pinky"}
GRASP_TYPES = {  # which contact links must touch
    "power": [1, 1, 1, 1, 1, 1],     # palm + 5 fingers
    "tripod": [0, 1, 1, 1, 0, 0],    # thumb + index + middle
}
PALM_C = np.array([0.0196, 0.0, 0.09])   # palm surface centre in the base frame
EXEC = dict(squeeze=0.5, pre_open=0.5)   # execution: how far past the contact pose to close, how far to open


def short(link):
    return SHORT.get(link, link.replace("_intermediate", "").replace("_proximal", "_prox"))


# ----------------------------------------------------------------------------- starts
def ray_obj(m, d, I, o, v):
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, o, v, np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, gid)
    if dist < 0 or m.geom_bodyid[gid[0]] != I["obj"]:
        return None
    return o + dist * v


def in_region(p_obj, geo):
    rel = p_obj[:2] - np.array(geo["center"])
    h = (p_obj[2] - geo["zmin"]) / geo["H"]
    cosang = rel @ np.array(geo["handle_dir"]) / (np.linalg.norm(rel) + 1e-9)
    return 0.15 < h < 0.9 and np.linalg.norm(rel) < geo["R"] + 0.008 and cosang < math.cos(math.radians(55))


def sample_starts(m, d, I, rest, geo, B, rng):
    """Palm facing a random point of the allowed region, random roll / standoff / thumb."""
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    d.qpos[q:q + 7] = rest
    mujoco.mj_forward(m, d)
    xo, Ro = scene.obj_frame(d, I)
    axis_c = xo + Ro @ np.array([geo["center"][0], geo["center"][1], 0.0])
    t0, R0, u0 = [], [], []
    while len(t0) < B:
        th, e = rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.8)
        h = geo["zmin"] + rng.uniform(0.15, 0.9) * geo["H"]
        outdir = np.array([math.cos(th) * math.cos(e), math.sin(th) * math.cos(e), math.sin(e)])
        o = axis_c + Ro @ np.array([0, 0, h]) + 0.3 * outdir
        p = ray_obj(m, d, I, o, -outdir)
        if p is None or not in_region(Ro.T @ (p - xo), geo):
            continue
        a = -outdir
        u = np.cross(a, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        psi = rng.uniform(0, 2 * np.pi)
        z = math.cos(psi) * u + math.sin(psi) * v
        R = np.column_stack([a, np.cross(z, a), z])
        pc = PALM_C + np.array([0, 0, rng.uniform(-0.03, 0.01)])
        t0.append(p - a * rng.uniform(0.015, 0.04) - R @ pc)
        R0.append(R)
        u0.append([0.2, 0.2, 0.2, 0.2, 0.1, rng.uniform(0.3, 1.3)])
    return (torch.tensor(np.array(t0)), torch.tensor(np.array(R0)), torch.tensor(np.array(u0)))


# ----------------------------------------------------------------------------- plans
def make_plan(R, pos, u, pre_open=None, retreat=None, contacts_planned=None, grasp_type=None):
    """Optimised pose -> executable plan: approach with the fingers opened a bit (pre_open rad less
    than the grasp pose), then close past the grasp pose (squeeze) and let the torque limit stop
    the fingers, like the real hand closing to a force threshold."""
    u = np.asarray(u, dtype=np.float64)
    lo = np.zeros(6)
    hi = np.array([1.47, 1.47, 1.47, 1.47, 0.6, 1.308])
    sq = EXEC["squeeze"]
    po = EXEC["pre_open"] if pre_open is None else pre_open
    u_close = np.clip(u + np.array([sq, sq, sq, sq, 0.6 * sq, 0.0]), lo, hi)
    u_pre = np.clip(u - np.array([po, po, po, po, po, 0.0]), lo, hi)
    plan = dict(R=np.asarray(R).tolist(), pos=np.asarray(pos).tolist(), u_pre=u_pre.tolist(),
                u_close=u_close.tolist(), u_opt=u.tolist(), grasp_type=grasp_type,
                contacts_planned=contacts_planned or [])
    if retreat is not None:
        plan["retreat"] = np.asarray(retreat).tolist()
    return plan


def plan_approach(m, d, I, rest, R, pos, u, **kw):
    """Choose how to come in: try a few retreat directions x finger openings, keep the first whose
    straight approach path is collision free (kinematic check).  None if every option collides."""
    R = np.asarray(R)
    x, z, up = R[:, 0], R[:, 2], np.array([0, 0, 1.0])
    dirs = [("palm normal", -x), ("palm normal + along fingers", -x - z), ("along fingers", -z),
            ("from above", up), ("palm normal + above", -x + up)]
    for po in (EXEC["pre_open"], 1.47):
        for name, v in dirs:
            v = v / np.linalg.norm(v)
            plan = make_plan(R, pos, u, pre_open=po, retreat=v, **kw)
            if not scene.path_collides(m, d, I, rest, plan):
                plan["approach_name"] = name
                return plan
    return None


# ----------------------------------------------------------------------------- workers
_W = {}


def _init(rest):
    m, d, I = scene.build()
    _W.update(m=m, d=d, I=I, rest=np.asarray(rest))


def _job(args):
    plan, noise = args
    r = scene.trial(_W["m"], _W["d"], _W["I"], _W["rest"], plan, noise)
    r.pop("contacts_closed", None)
    return r


def _ping(_):
    return True


# ----------------------------------------------------------------------------- rendering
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


def align_lines(al):
    if al is None:
        return []
    parts = [f"{short(k)} {'MISSED' if e is None else f'{e*1000:.0f}mm'}" for k, e in al["per_link"].items()]
    extra = ", ".join(short(k) for k in al["unplanned"]) or "none"
    return ["planned vs actual contact:  " + "   ".join(parts),
            f"matched (<10 mm) {al['n_match']}/{al['n_planned']}     unplanned contacts: {extra}"]


def _cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def render_plan(m, d, I, rest, plan, path, label, color):
    """GIF of the whole task + one PNG: [planned grasp (kinematic preview) | actual at the end of
    the closing phase], two close-up views each."""
    import PIL.Image
    big = mujoco.Renderer(m, 400, 560)
    small = mujoco.Renderer(m, 300, 300)
    opt = mujoco.MjvOption()
    m.mat_rgba[I["obj_mat"], 3] = 0.5          # see-through mug, so the dots behind it show
    a = np.asarray(plan["R"])[:, 0]
    az0 = math.degrees(math.atan2(a[1], a[0]))
    wide = _cam([0.11, 0.0, 0.11], 0.8, 90, -18)
    planned = plan["contacts_planned"]

    def closeups(show_actual):
        xo, _ = scene.obj_frame(d, I)
        ims = []
        # two views from the side away from the box (+x), the one nearer the hand first
        views = sorted((-70, -25, 25, 70), key=lambda z: abs(((z - (az0 + 180)) + 180) % 360 - 180))[:2]
        for az in views:
            small.update_scene(d, camera=_cam(xo + [0, 0, 0.06], 0.3, az, -20), scene_option=opt)
            scene.draw_contacts(m, d, I, small.scene, planned, show_actual)
            ims.append(small.render())
        return np.hstack(ims)

    scene.preview(m, d, I, rest, plan)
    plan_img = closeups(False)
    frames, actual_img = [], [None]
    t_close = scene.T_AT["close"][1]

    def cb(dd, t):
        big.update_scene(dd, camera=wide, scene_option=opt)
        scene.draw_contacts(m, dd, I, big.scene, planned)
        frames.append(PIL.Image.fromarray(big.render()))
        if actual_img[0] is None and t >= t_close - 1e-9:
            actual_img[0] = closeups(True)
    res = scene.trial(m, d, I, rest, plan, None, cb)
    m.mat_rgba[I["obj_mat"], 3] = 1.0
    lines = align_lines(res.get("align"))
    for k, im in enumerate(frames):
        frames[k] = _caption(im, f"{label}   t={k*0.04:4.2f}s", lines, color)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    sheet = PIL.Image.fromarray(np.vstack([plan_img, actual_img[0]]))
    import PIL.ImageDraw
    dr = PIL.ImageDraw.Draw(sheet)
    dr.text((8, 6), "PLANNED (before acting): cyan = on mug, yellow = on hand", fill=(255, 255, 255))
    dr.text((8, 306), "ACTUAL after closing: red = real contacts, white = planned -> actual", fill=(255, 255, 255))
    sheet.save(path.replace(".gif", "_contacts.png"))
    big.close()
    small.close()
    return res


# ----------------------------------------------------------------------------- main
def check_fk():
    hm = scene.hand_only_model()
    th = TorchHand(hm, CONTACT_LINKS)
    d = mujoco.MjData(hm)
    rng = np.random.default_rng(1)
    err = 0
    for _ in range(20):
        u = rng.uniform(th.u_lo.numpy(), th.u_hi.numpy())
        t = rng.normal(0, 0.1, 3)
        r = rng.normal(0, 1, 3)
        R = rotvec_to_mat(torch.tensor(r)[None])[0].numpy()
        b = hm.jnt_qposadr[0]
        d.qpos[b:b + 3] = t
        d.qpos[b + 3:b + 7] = scene.quat_of(R)
        for name, v in scene.mimic_full(u).items():
            d.qpos[hm.jnt_qposadr[hm.joint(name).id]] = v
        mujoco.mj_kinematics(hm, d)
        Rb, xb = th.fk(torch.tensor(t)[None], torch.tensor(R)[None], torch.tensor(u)[None])
        err = max(err, np.abs(xb[0].numpy() - d.xpos).max(), np.abs(Rb[0].numpy().reshape(-1, 9) - d.xmat).max())
    print(f"torch FK vs MuJoCo: max error {err:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=256)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--pts", type=int, default=25, help="surface points per hand body")
    ap.add_argument("--replay", type=int, default=None)
    ap.add_argument("--check-fk", action="store_true")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    if args.check_fk:
        return check_fk()
    os.makedirs(OUT, exist_ok=True)
    if args.replay is not None:
        return replay(args.replay)

    T = {}
    rng = np.random.default_rng(0)
    torch.set_num_threads(14)
    m, d, I = scene.build()
    rest, geo = scene.analyse_object(m, d, I)
    t0 = time.perf_counter()
    field = ObjectField(scene.object_vertices(m, d, I))
    T["object SDF grid (once per object, offline)"] = time.perf_counter() - t0
    pool = Pool(20, initializer=_init, initargs=(rest.tolist(),))
    pool.map(_ping, range(40))

    # 1. starts
    t0 = time.perf_counter()
    B = args.starts
    ts, Rs, us = sample_starts(m, d, I, rest, geo, B, rng)
    names = list(GRASP_TYPES)
    gtype = np.array([k % len(names) for k in range(B)])
    masks = torch.tensor(np.array([GRASP_TYPES[names[g]] for g in gtype]), dtype=torch.float64)
    T["1 start poses"] = time.perf_counter() - t0

    # 2. optimise (this also produces the planned contacts)
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    d.qpos[q:q + 7] = rest
    mujoco.mj_forward(m, d)
    xo, Ro = scene.obj_frame(d, I)
    hand = TorchHand(scene.hand_only_model(), CONTACT_LINKS, pts_per_body=args.pts)
    cost = GraspCost(hand, field, xo, Ro, geo, masks, boxes=[])
    t0 = time.perf_counter()
    log = lambda k, E: print(f"   iter {k:3d}: cost median {E.median():9.3f}  best {E.min():8.4f}")  # noqa: E731
    tf, rf, uf, E, det = optimize(cost, ts, Rs, us, iters=args.iters, log=log)
    T[f"2 optimise {B} starts x {args.iters} iters"] = time.perf_counter() - t0
    Rf = Rs @ rotvec_to_mat(rf)

    # 3+4. keep the converged ones, plan the approach, attach the planned contacts
    ok = ((det["max_contact_gap"] < 0.006) & (det["pen_depth"] < 0.004) & (det["min_z"] > -0.002)
          & (det["env"] < 1e-5)).numpy()
    t0 = time.perf_counter()
    plans = {}
    for i in range(B):
        if not ok[i]:
            continue
        cpl = [dict(link=CONTACT_LINKS[c], p_obj=det["contact_surface"][i, c].tolist(),
                    p_link=det["contact_local"][i, c].tolist())
               for c in range(len(CONTACT_LINKS)) if masks[i, c] > 0]
        p = plan_approach(m, d, I, rest, Rf[i].numpy(), tf[i].numpy(), uf[i].numpy(),
                          contacts_planned=cpl, grasp_type=names[gtype[i]])
        if p is not None:
            plans[i] = p
    keep = list(plans)
    T["3+4 keep converged + plan approach + planned contacts"] = time.perf_counter() - t0

    # 5. physics, nominal
    t0 = time.perf_counter()
    nom = pool.map(_job, [(plans[i], None) for i in keep])
    T[f"5 physics: {len(keep)} plans x 1 task run"] = time.perf_counter() - t0
    nom_of = dict(zip(keep, nom))
    succ = [i for i in keep if nom_of[i]["success"]]

    # 6. robustness
    top = sorted(succ, key=lambda i: nom_of[i]["slip_mm"])[:30]
    NOISE = 8
    t0 = time.perf_counter()
    rob = pool.map(_job, [(plans[i], 1000 * i + s) for i in top for s in range(NOISE)])
    T[f"6 physics: top {len(top)} x {NOISE} noisy task runs"] = time.perf_counter() - t0
    rate = {i: np.mean([r["success"] for r in rob[k * NOISE:(k + 1) * NOISE]]) for k, i in enumerate(top)}
    pool.close()

    # ------------------------------------------------------------------ report
    print("\n=== timing ===")
    tot = 0.0
    for k, v in T.items():
        print(f"  {k:52s} {v:6.2f} s")
        tot += v if k[0].isdigit() else 0
    print(f"  {'PLANNING TOTAL (1-6)':52s} {tot:6.2f} s")
    print(f"\n=== funnel ({B} starts) ===")
    print(f"  converged {ok.sum()} -> collision-free approach {len(keep)} -> task success {len(succ)} "
          f"({100*len(succ)/max(1,len(keep)):.0f} % of the planned grasps)")
    for nm in names:
        sel = [i for i in keep if plans[i]["grasp_type"] == nm]
        print(f"     {nm:7s}: {sum(nom_of[i]['success'] for i in sel)}/{len(sel)} succeed")
    why = {}
    for i in keep:
        if not nom_of[i]["success"]:
            why[nom_of[i]["why"]] = why.get(nom_of[i]["why"], 0) + 1
    print(f"  failures: {why}")
    rs = list(rate.values())
    print(f"  robustness of the top {len(top)}: 8/8 -> {sum(r == 1 for r in rs)}, >=6/8 -> {sum(r >= 0.75 for r in rs)}")

    print("\n=== planned vs actual contacts (end of closing) ===")
    for grp, sel in (("successful plans", succ), ("failed plans", [i for i in keep if i not in succ])):
        if not sel:
            continue
        A = [nom_of[i]["align"] for i in sel]
        npl = sum(a["n_planned"] for a in A)
        ntc = sum(a["n_touch"] for a in A)
        nma = sum(a["n_match"] for a in A)
        errs = [e for a in A for e in a["per_link"].values() if e is not None]
        unp = np.mean([len(a["unplanned"]) for a in A])
        print(f"  {grp:17s}: planned links touching {ntc}/{npl} ({100*ntc/npl:.0f} %), within 10 mm "
              f"{nma}/{npl} ({100*nma/npl:.0f} %), median error of touching links "
              f"{np.median(errs)*1000 if errs else float('nan'):.0f} mm, unplanned links per grasp {unp:.1f}")
    per_link = {}
    for i in keep:
        for k, e in nom_of[i]["align"]["per_link"].items():
            per_link.setdefault(k, []).append(e)
    print("  per link (all plans): " + ",  ".join(
        f"{short(k)} touches {sum(e is not None for e in v)}/{len(v)}, "
        f"median {np.median([e for e in v if e is not None])*1000 if any(e is not None for e in v) else float('nan'):.0f} mm"
        for k, v in per_link.items()))

    if args.no_gif:
        return
    # ------------------------------------------------------------------ images
    ranked = sorted(top, key=lambda i: (-rate[i], nom_of[i]["slip_mm"]))
    picks = []
    for nm in names:   # best of each grasp type first
        picks += [("ok", i) for i in ranked if plans[i]["grasp_type"] == nm][:1]
    picks += [("ok", i) for i in ranked if ("ok", i) not in picks][:3 - len(picks)]
    fails = [i for i in keep if not nom_of[i]["success"]]
    seen = set()
    for i in fails:
        if nom_of[i]["why"] not in seen:
            seen.add(nom_of[i]["why"])
            picks.append(("fail", i))
    picks += [("fail", i) for i in fails if ("fail", i) not in picks][:max(0, 6 - len(picks))]
    for f in os.listdir(OUT):
        if f.endswith((".gif", ".png")):
            os.remove(os.path.join(OUT, f))
    saved = []
    for kind, i in picks[:6]:
        r = nom_of[i]
        p = plans[i]
        if kind == "ok":
            label = f"SUCCESS  {p['grasp_type']}  robust {rate.get(i, 0)*8:.0f}/8  approach: {p['approach_name']}"
            color = (90, 255, 90)
        else:
            label = f"FAIL: {r['why']}  ({p['grasp_type']}, approach: {p['approach_name']})"
            color = (255, 90, 90)
        path = os.path.join(OUT, f"{len(saved)}_{kind}_{p['grasp_type']}_start{i}.gif")
        render_plan(m, d, I, rest, p, path, label, color)
        saved.append(dict(file=os.path.basename(path), kind=kind, start=int(i), label=label, plan=p,
                          nominal={k: v for k, v in r.items()}, robust_rate=float(rate.get(i, -1))))
        print(f"  saved {path} (+ _contacts.png)")
    with open(os.path.join(OUT, "plans.json"), "w") as f:
        json.dump(saved, f, indent=1, default=float)


def replay(idx):
    import mujoco.viewer
    with open(os.path.join(OUT, "plans.json")) as f:
        plans = json.load(f)
    p = plans[idx]
    print(p["label"])
    m, d, I = scene.build()
    rest, _ = scene.analyse_object(m, d, I)
    m.mat_rgba[I["obj_mat"], 3] = 0.5
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            t_wall = time.time()

            def cb(dd, t):
                with v.lock():
                    v.user_scn.ngeom = 0
                    scene.draw_contacts(m, dd, I, v.user_scn, p["plan"]["contacts_planned"])
                v.sync()
                time.sleep(max(0.0, t - (time.time() - t_wall)))
            scene.trial(m, d, I, rest, p["plan"], None, cb, frame_every=0.01)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
