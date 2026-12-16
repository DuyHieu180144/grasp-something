"""Tune the flick's few gains (flick.DEFAULT_GAINS) in physics over many boxes.

    python box_sort/flick_tune.py                 # edge boxes + 30 random (seed 23, not the test seed), grid
    python box_sort/flick_tune.py --random 20 --jobs 18

The flick is computed from the box (flick.py); only these numbers are tuned:
  E     energy margin at release (the box must have E x what it needs to pass over the pivot edge)
  kf    squeeze = kf x the friction needed for the push
  dth   extra push angle (deg) at the same speed (the hand lags behind its plan)
  tip   boxes with a tipping angle below this (deg) are pushed slowly over the tipping point instead
  arc   flick path: 0 straight chord, 1 the contact's arc about the pivot
Each case (box x kind) picks its place and hand orientation once (default gains), then runs every gain
set of the grid.  Score of a gain set: cases flipped (both kinds), then mean time until the box is at rest.
Output: cache/flick_tune.json and a table of the best sets, overall and per kind.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GRID = dict(E=[3.0, 4.5], kf=[2.0], dth=[0.0, 6.0], tip=[35.0], arc=[0.0, 0.5, 1.0])
# grid 1 (2026-11-27): E [2, 3, 4.5] x kf [2, 4] x dth [0, 6, 12] x tip [0, 35] -> best E 3, kf 2, dth 0, tip 35 (68/78)
_PLANNER = {}


def job(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import flick
    import flicksim
    import star1
    i, (S, M, L, mass, src), kind, grid = task
    if "p" not in _PLANNER:
        _PLANNER["p"] = flick.Planner(star1.TABLE_TOP)
    P = _PLANNER["p"]
    a, b = (S, M) if kind == "stand_flat" else (M, S)
    XN, plan0, why = P.choose_place(a, L, b, mass)
    out = dict(i=i, kind=kind, S=S, M=M, L=L, mass=mass, src=src, planned=plan0 is not None, runs=[])
    if plan0 is None:
        return out
    sim = flicksim.FlickSim(S, M, L, mass, kind, XN)
    for g in grid:
        p, why = P.plan(XN, a, L, b, mass, +1, g, hand=plan0.meta["hand"])
        if p is None:
            out["runs"].append(dict(ok=False, why=why))
            continue
        met = sim.run(p)
        out["runs"].append(dict(ok=met["ok"], turn=float(met["turn"]), t_rest=float(met["t_rest"]),
                                fmax=float(met["fmax"]), t_plan=float(p.meta["t_total"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default=os.path.join(HERE, "cache", "flick_tune.json"))
    args = ap.parse_args()
    import flick
    import flick_test
    keys = list(GRID)
    grid = [dict(flick.DEFAULT_GAINS, **dict(zip(keys, vals))) for vals in itertools.product(*GRID.values())]
    bx = flick_test.boxes_list(args.random, args.seed)
    tasks = [(i, b, kind, grid) for i, b in enumerate(bx) for kind in ("stand_flat", "flat_stand")]
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(job, tasks))
    with open(args.out, "w") as f:
        json.dump(dict(grid=grid, cases=res), f, indent=1)
    cases = [r for r in res if r["planned"]]
    print(f"{len(res)} cases ({len(cases)} planned) x {len(grid)} gain sets, {time.time() - t0:.0f} s")

    def table(sel, title):
        rows = []
        for gi, g in enumerate(grid):
            runs = [c["runs"][gi] for c in sel]
            ok = [r for r in runs if r["ok"]]
            rows.append((len(ok), -np.mean([r["t_rest"] for r in ok]) if ok else -99, gi))
        rows.sort(reverse=True)
        print(f"\n{title}: best gain sets (of {len(sel)} cases)")
        for n_ok, mt, gi in rows[:6]:
            g = grid[gi]
            print(f"  ok {n_ok:3d}  rest {-mt:4.2f}s   " + "  ".join(f"{k} {g[k]:g}" for k in keys))
        return rows

    table(cases, "all")
    for kind in ("stand_flat", "flat_stand"):
        table([c for c in cases if c["kind"] == kind], kind)
    # cases no gain set flips
    never = [c for c in cases if not any(r["ok"] for r in c["runs"])]
    print(f"\ncases no gain set flips: {len(never)}")
    for c in never:
        print(f"  {c['kind']:11s} {c['S'] * 100:.0f}x{c['M'] * 100:.0f}x{c['L'] * 100:.0f}cm {c['mass']:.2f}kg  "
              f"turns {[round(r.get('turn', 0)) for r in c['runs']][:12]}")


if __name__ == "__main__":
    main()
