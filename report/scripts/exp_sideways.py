"""Experiment of section B2: sideways (palm vertical, fingers flat) 3-finger pinches at mid-height on cup_small and
cup_small_tall: how many hit the table, pass the exact check, and hold through the 360 deg test.

    cd grasp_opt && python ../report/scripts/exp_sideways.py
"""
import os
import sys, collections, json
sys.path.insert(0, os.getcwd())
import numpy as np
from multiprocessing import Pool
import scene, demo_grasp as dg, run_demo_grasp as r
_W = {}
def init(t): _W["ev"] = dg.Evaluator(t)
def ev_(c): return _W["ev"].evaluate(c)
def sim(a):
    p, n = a
    ev = _W["ev"]
    x = scene.run_task(ev.m, ev.d, ev.I, ev.rest, p, n)
    return x["success"], x.get("why"), x.get("slip_rot_mm", 0), x["table_clear_mm"]
if __name__ == "__main__":
    out = {}
    for obj in ("cup_small", "cup_small_tall"):
        tpl = os.path.join(os.getcwd(), f"results_{obj}", "template_used.json")
        ev = dg.Evaluator(tpl)
        for nf, name in ((2, "pinch3"),):
            R, t, u_open, meta = dg.sample_pinch_axis(ev.hand.m, ev.axes, nf, zfracs=(0.5,), phis=(-10.0, 0.0, 10.0) if nf == 2 else None)
            horiz = (np.abs(R[:, 2, 0]) < 0.25) & (np.abs(R[:, 2, 2]) < 0.35)
            ok_w = dg.wrist_ok(R)
            sel = np.where(horiz & ok_w)[0]
            pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R[sel], t[sel], u_open[sel, 5], u_open=u_open[sel], u_closed=u_open[sel])
            env = pre["env_clear"]
            print(f"== {obj} {name} at h=0.5: grid {len(t)}, horizontal+right-hand {len(sel)}; open hand vs table: "
                  f"min {env.min()*1000:.0f} mm, median {np.median(env)*1000:.0f} mm, < 6 mm: {(env < 0.006).sum()}/{len(sel)}")
            cands = [dict(source="h", id=int(i), R=R[i].tolist(), pos=t[i].tolist(), u=u_open[i].tolist(), names=["thumb", "index", "middle"],
                          meta=meta[i], mode="pinch") for i in sel]
            with Pool(20, initializer=init, initargs=(tpl,)) as pool:
                res = pool.map(ev_, cands[:400], chunksize=2)
                why = collections.Counter(); plans = []
                for rs in res:
                    for p, rr in rs:
                        (plans.append(p) if p is not None else why.update([rr.split(': ', 1)[-1][:60]]))
                print(f"   exact check of {min(400, len(cands))}: {len(plans)} plans; rejected: " + "; ".join(f"{c}x {w}" for w, c in why.most_common(4)))
                if plans:
                    plans = sorted(plans, key=lambda p: -p["thumb_opp_deg"])
                    sel3 = r.pick_diverse(plans, 3, fill=False)
                    o = pool.map(sim, [(p, n) for p in sel3 for n in [None] + list(range(1, 9))])
                    for k, p in enumerate(sel3):
                        oo = o[9 * k:9 * k + 9]
                        print(f"   sim: h={p['grasp_h']:.2f} opp {p['thumb_opp_deg']:.0f} deg palm-z {np.asarray(p['R'])[2,0]:+.2f} -> {sum(x[0] for x in oo)}/9, slip {np.median([x[2] for x in oo]):.1f} mm, table >= {min(x[3] for x in oo):.1f} mm, why {collections.Counter(x[1] for x in oo if x[1]).most_common(1)}")
                    out[obj] = sel3[0]
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "horiz_plans.json"), "w"), default=float)
