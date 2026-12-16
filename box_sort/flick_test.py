"""Flick many box sizes in physics, with a GIF for each case.

    python box_sort/flick_test.py                         # edge-case boxes + 30 random, both kinds, 18 workers
    python box_sort/flick_test.py --random 10 --gains '{"E": 3.0}' --out out/flick_E3

Boxes: a few edge cases (smallest, largest, bar, plate, ...) and random boxes (boxes.random_box: each side
BOX_MIN..BOX_MAX, mass from a random density, at most 3 kg).  Each box twice:
  stand_flat   standing on its L x S face (label in front), one flick lays it flat: label up
  flat_stand   lying on its L x M face (label down), the first of the two flicks: label comes to the front
The robot chooses where the box's near face goes (flick.Planner.choose_place) and plans the flick from
the size and mass alone (flick.py); flicksim.py runs it.

Each case is run as an away flick and as a toward flick (--dirs).
Output in --out: <nn>_<dir>_<kind>_<S>x<M>x<L>cm_<ok|FAIL>.gif, results.json, log.txt, sheet_<dir>.png
(one still per case: the moment of release and the end, side view).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DENSITY_EDGE = 150.0        # kg / m^3 for the edge-case boxes
EDGE_BOXES = [              # (S, M, L) m
    (0.10, 0.10, 0.10), (0.50, 0.50, 0.50), (0.10, 0.10, 0.50), (0.10, 0.50, 0.50), (0.10, 0.30, 0.50),
    (0.25, 0.25, 0.50), (0.30, 0.40, 0.50), (0.15, 0.20, 0.25), (0.20, 0.35, 0.40), (0.10, 0.25, 0.30),
]
_PLANNER = {}


def boxes_list(n_random, seed):
    import boxes
    out = []
    for S, M, L in EDGE_BOXES:
        out.append((S, M, L, float(np.clip(DENSITY_EDGE * S * M * L, boxes.MASS_MIN, boxes.MASS_MAX)), "edge"))
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        bx = boxes.random_box(rng)
        S, M, L = (float(v) for v in np.sort(bx.size))
        out.append((S, M, L, bx.mass, "random"))
    return out


def job(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import flick
    import flicksim
    import star1
    i, (S, M, L, mass, src), kind, sdir, gains, out_dir, gif = task
    if "p" not in _PLANNER:
        _PLANNER["p"] = flick.Planner(star1.TABLE_TOP)
    P = _PLANNER["p"]
    a, b = (S, M) if kind == "stand_flat" else (M, S)
    t0 = time.time()
    XN, plan, why = P.choose_place(a, L, b, mass, sdir, gains)
    dname = "away" if sdir > 0 else "toward"
    name = f"{i:02d}_{dname}_{kind}_{S * 100:.0f}x{M * 100:.0f}x{L * 100:.0f}cm"
    res = dict(i=i, name=name, kind=kind, dir=dname, S=S, M=M, L=L, mass=mass, src=src)
    if plan is None:
        res.update(ok=False, planned=False, why=why, wall=time.time() - t0)
        return res, None
    sim = flicksim.FlickSim(S, M, L, mass, kind, XN, render=gif, s=sdir)
    frames = [] if gif else None
    met = sim.run(plan, frames)
    res.update(planned=True, XN=XN, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in met.items()},
               **{f"plan_{k}": (float(v) if isinstance(v, (float, np.floating, int)) else v)
                  for k, v in plan.meta.items() if k not in ("gains", "hand")}, wall=time.time() - t0)
    still = None
    if gif:
        tag = "ok" if met["ok"] else "FAIL"
        cap = (f"{name} {mass:.2f}kg  push to {plan.meta['theta_r']:.0f}deg at {plan.meta['v_hand']:.2f}m/s "
               f"squeeze {plan.meta['squeeze']:.0f}N -> turned {met['turn']:.0f}deg {tag}")
        flicksim.save_gif(frames, os.path.join(out_dir, f"{name}_{tag}.gif"), cap)
        # stills for the sheet: release moment and the last frame (side view = left half)
        t_rel = plan.phases[2][2]
        k = min(len(frames) - 1, int(round(t_rel * flicksim.GIF_FPS)))
        w = flicksim.GIF_SIZE[0]
        still = (np.asarray(frames[k])[:, :w].copy(), np.asarray(frames[-1])[:, :w].copy(), name, tag, dname)
    return res, still


def sheet(stills, path):
    from PIL import Image, ImageDraw
    if not stills:
        return
    h, w = stills[0][0].shape[:2]
    cols = 4
    rows = math.ceil(len(stills) / cols)
    im = Image.new("RGB", (cols * 2 * w, rows * h), (255, 255, 255))
    for n, (a, b, name, tag, _) in enumerate(stills):
        r, c = divmod(n, cols)
        im.paste(Image.fromarray(a), (c * 2 * w, r * h))
        im.paste(Image.fromarray(b), (c * 2 * w + w, r * h))
        dr = ImageDraw.Draw(im)
        dr.rectangle([c * 2 * w, r * h, (c + 1) * 2 * w - 1, (r + 1) * h - 1],
                     outline=(40, 160, 60) if tag == "ok" else (220, 40, 40), width=3)
        dr.text((c * 2 * w + 6, r * h + h - 28), name, fill=(20, 20, 20))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gains", default="{}")
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "flick"))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--dirs", nargs="+", default=["away", "toward"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gains = json.loads(args.gains)
    bx = boxes_list(args.random, args.seed)
    dirs = [{"away": +1, "toward": -1}[d] for d in args.dirs]
    tasks = [(i, b, kind, sd, gains, args.out, not args.no_gif) for sd in dirs for i, b in enumerate(bx)
             for kind in ("stand_flat", "flat_stand")]
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(job, tasks))
    res = [r for r, _ in out]
    stills = [s for _, s in out if s is not None]
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(dict(gains=gains, results=res), f, indent=1)
    for dn in args.dirs:
        sheet([st for st in stills if st[4] == dn], os.path.join(args.out, f"sheet_{dn}.png"))
    lines = [f"{len(res)} cases, gains {gains or 'default'}, {time.time() - t0:.0f} s"]
    for dn, kind in itertools.product(args.dirs, ("stand_flat", "flat_stand")):
        rr = [r for r in res if r["kind"] == kind and r["dir"] == dn]
        ok = [r for r in rr if r["ok"]]
        planned = [r for r in rr if r["planned"]]
        off = [r for r in planned if not r["on_table"]]
        mean = lambda xs: float(np.nanmean(xs)) if xs else float("nan")
        lines.append(f"{dn:6s} {kind:11s} ok {len(ok)}/{len(rr)}  (planned {len(planned)}, off table {len(off)})  "
                     f"flick time {mean([r['plan_t_total'] for r in planned]):.2f} s  "
                     f"box at rest after {mean([r['t_rest'] for r in ok]):.2f} s  "
                     f"peak hand force {mean([r['fmax'] for r in planned]):.0f} N")
    lines.append("failures:")
    for r in res:
        if not r["ok"]:
            if not r["planned"]:
                lines.append(f"  {r['name']:32s} no plan ({r['why']})")
            else:
                lines.append(f"  {r['name']:32s} {r['mass']:.2f}kg turned {r['turn']:5.0f} tilt {r['tilt']:3.0f} "
                             f"push {r['plan_theta_r']:.0f}/{r['plan_theta_star']:.0f}deg v {r['plan_v_hand']:.2f} "
                             f"on_table {r['on_table']} rest {r['t_rest']:.2f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out, "log.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
