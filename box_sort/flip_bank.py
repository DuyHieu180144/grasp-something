"""Search the best way to flip boxes of each size class (like grasp_bank's bank): thousands of physics
rollouts, scored by flipsim.score, kept in bank/flip_<class>.json.

    python box_sort/flip_bank.py                         # all 3 classes x 2 directions, 18 workers
    python box_sort/flip_bank.py --classes large --rounds 4 --jobs 8

Per class (a cube of the class's typical size) and per direction (away / toward):
  round 0   random parameter sets until N0 of them are reachable (unreachable ones cost only the IK
            check), each run once in physics
  rounds    cross-entropy search: new sets drawn around the best ones so far (Gaussian over the elite)
  robust    the best ROBUST_TOP sets re-run ROBUST_RUNS times with the box disturbed (place +-1.5 cm,
            yaw +-3 deg, mass x0.7..1.3, friction 0.3..0.5); robust score = mean with the worst third
            counted twice; also the fraction of runs that flipped
  general   GENERAL_BOXES random boxes of the class's size range (end face sides in the range, long side
            up to 0.7 m, mass from density), each with the robust sets tried in order until one is
            reachable (as the robot will use the bank)
After every round the best set so far is filmed: out/progress/<class>_<dir>_rNN.gif (+ _latest.gif),
and a line goes to out/progress/log.txt.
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
OUT = os.path.join(HERE, "out", "progress")
BANK = os.path.join(HERE, "bank")

CLASSES = {
    "small": dict(cube=0.065, mass=0.10, range=(0.05, 0.08)),
    "medium": dict(cube=0.14, mass=1.0, range=(0.08, 0.22)),
    "large": dict(cube=0.32, mass=3.0, range=(0.22, 0.70)),
}
DIRS = {+1: "away", -1: "toward"}
N0, MAX_TRIES0 = 60, 1500
PER_ROUND = 90
ELITE = 12
ROBUST_TOP, ROBUST_RUNS = 10, 8
GENERAL_BOXES = 12

_SIMS = {}


def _sim(key):
    """Per-worker cache of FlipSim by (a, L, b, mass, render)."""
    import flipsim
    if key not in _SIMS:
        if len(_SIMS) > 6:
            _SIMS.clear()
        _SIMS[key] = flipsim.FlipSim(*key)
    return _SIMS[key]


def job(task):
    """Worker: one rollout.  task = dict(cls, s, prm, dims, mass, perturb, gif)."""
    import flip
    import flipsim
    mode = flip.MODE_OF[task["cls"]]
    a, L, b = task["dims"]
    sim = _sim((a, L, b, task["mass"], bool(task.get("gif"))))
    frames = [] if task.get("gif") else None
    met = flipsim.evaluate(sim, mode, task["s"], task["prm"], task.get("perturb"), frames)
    if frames:
        cap = task.get("caption", "")
        flipsim.save_gif(frames, task["gif"], cap + f"  score {met['score']:.0f}")
    out = {k: (float(v) if isinstance(v, (int, float, np.floating, bool)) and not isinstance(v, str) else v)
           for k, v in met.items()}
    out["ok"] = bool(met.get("ok", False))
    return out


def random_perturb(rng):
    return dict(dx=float(rng.uniform(-0.015, 0.015)), dy=float(rng.uniform(-0.015, 0.015)),
                dyaw=float(rng.uniform(-1, 1) * math.radians(3)), mass_scale=float(rng.uniform(0.7, 1.3)),
                box_friction=float(rng.uniform(0.3, 0.5)))


def robust_score(scores):
    s = np.sort(np.asarray(scores))
    k = max(1, len(s) // 3)
    w = np.ones(len(s))
    w[:k] = 2.0
    return float((s * w).sum() / w.sum())


class Search:
    def __init__(self, cls, s, seed):
        import flip
        self.cls, self.s, self.mode = cls, s, flip.MODE_OF[cls]
        self.space = flip.SPACE[self.mode]
        self.keys = list(self.space)
        c = CLASSES[cls]
        self.dims = (c["cube"],) * 3
        self.mass = c["mass"]
        self.rng = np.random.default_rng(seed)
        self.archive = []          # (prm, metrics)
        self.tries = 0

    @property
    def name(self):
        return f"{self.cls}_{DIRS[self.s]}"

    def task(self, prm, perturb=None, gif=None, dims=None, mass=None, caption=""):
        return dict(cls=self.cls, s=self.s, prm=prm, dims=dims or self.dims, mass=mass or self.mass,
                    perturb=perturb, gif=gif, caption=caption)

    def sample_uniform(self, n):
        import flip
        return [flip.sample_params(self.mode, self.rng) for _ in range(n)]

    def sample_elite(self, n):
        import flip
        good = sorted([a for a in self.archive if a[1]["score"] > 0], key=lambda a: -a[1]["score"])[:ELITE]
        if len(good) < 3:
            return self.sample_uniform(n)
        X = np.array([[p[k] for k in self.keys] for p, _ in good])
        lo = np.array([self.space[k][0] for k in self.keys])
        hi = np.array([self.space[k][1] for k in self.keys])
        mu, sd = X.mean(0), np.maximum(X.std(0), 0.04 * (hi - lo))
        out = []
        for i in range(n):
            if i < n // 6:                         # some fresh random sets keep the search open
                out.append(flip.sample_params(self.mode, self.rng))
            else:
                x = self.rng.normal(mu, sd)
                out.append(flip.clip_params(self.mode, dict(zip(self.keys, x))))
        return out

    def best(self, k=1):
        return sorted(self.archive, key=lambda a: -a[1]["score"])[:k]

    def n_feasible(self):
        return sum(1 for _, m in self.archive if not m.get("why"))

    def n_ok(self):
        return sum(1 for _, m in self.archive if m.get("ok"))


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a") as f:
        f.write(msg + "\n")


def film(ex, searches, tag):
    tasks, who = [], []
    for S in searches:
        if not S.archive:
            continue
        prm, met = S.best()[0]
        if met["score"] <= 0:
            continue
        path = os.path.join(OUT, f"{S.name}_{tag}.gif")
        tasks.append(S.task(prm, gif=path, caption=f"{S.name} {tag}"))
        who.append((S, path))
    for (S, path), met in zip(who, ex.map(job, tasks)):
        latest = os.path.join(OUT, f"{S.name}_latest.gif")
        try:
            if os.path.lexists(latest):
                os.remove(latest)
            os.symlink(os.path.basename(path), latest)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=list(CLASSES))
    ap.add_argument("--dirs", nargs="+", type=int, default=[+1, -1])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=N0, help="reachable random sets per search in round 0")
    ap.add_argument("--per-round", type=int, default=PER_ROUND)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(BANK, exist_ok=True)
    searches = [Search(c, s, args.seed + 17 * i) for i, (c, s) in
                enumerate([(c, s) for c in args.classes for s in args.dirs])]
    t0 = time.time()
    log(f"=== flip_bank start {time.strftime('%Y-%m-%d %H:%M')}: {[S.name for S in searches]}")
    with ProcessPoolExecutor(args.jobs) as ex:
        # round 0: random until N0 reachable sets per search
        while True:
            todo = [S for S in searches if S.n_feasible() < args.n0 and S.tries < MAX_TRIES0]
            if not todo:
                break
            tasks, who = [], []
            for S in todo:
                for prm in S.sample_uniform(60):
                    tasks.append(S.task(prm))
                    who.append((S, prm))
            for (S, prm), met in zip(who, ex.map(job, tasks, chunksize=2)):
                S.tries += 1
                S.archive.append((prm, met))
        for S in searches:
            b = S.best()[0][1]["score"] if S.archive else 0
            log(f"[r00 {time.time() - t0:6.0f}s] {S.name:14s} tried {S.tries:5d}  reachable {S.n_feasible():4d}"
                f"  flipped {S.n_ok():4d}  best {b:5.1f}")
        film(ex, searches, "r00")
        # CEM rounds
        for r in range(1, args.rounds + 1):
            tasks, who = [], []
            for S in searches:
                for prm in S.sample_elite(args.per_round):
                    tasks.append(S.task(prm))
                    who.append((S, prm))
            for (S, prm), met in zip(who, ex.map(job, tasks, chunksize=2)):
                S.tries += 1
                S.archive.append((prm, met))
            for S in searches:
                prm, met = S.best()[0]
                log(f"[r{r:02d} {time.time() - t0:6.0f}s] {S.name:14s} tried {S.tries:5d}  reachable {S.n_feasible():4d}"
                    f"  flipped {S.n_ok():4d}  best {met['score']:5.1f} (turn err {met.get('turn_err', 0):.1f} deg,"
                    f" drift {met.get('drift', 0) * 100:.1f} cm, force {met.get('fmax', 0):.0f} N,"
                    f" slip {met.get('slip', 0):.0f} mm, drag {met.get('table_drag', 0):.0f} N)")
            film(ex, searches, f"r{r:02d}")
        # robustness
        results = {S.name: dict(cls=S.cls, s=S.s, mode=S.mode, tries=S.tries, reachable=S.n_feasible(),
                                flipped=S.n_ok()) for S in searches}
        tasks, who = [], []
        for S in searches:
            seen = []
            for prm, met in S.best(40):
                if met["score"] <= 0 or len(seen) >= ROBUST_TOP:
                    continue
                v = np.array([prm[k] for k in S.keys])
                if any(np.abs(v - u).max() < 1e-6 for u in seen):
                    continue
                seen.append(v)
                for i in range(ROBUST_RUNS):
                    tasks.append(S.task(prm, perturb=random_perturb(S.rng)))
                    who.append((S, len(seen) - 1, prm, met))
        rob = {}
        for (S, i, prm, met0), met in zip(who, ex.map(job, tasks, chunksize=2)):
            r = rob.setdefault((S.name, i), dict(prm=prm, nominal=met0, runs=[]))
            r["runs"].append(met)
        for S in searches:
            cands = [v for (n, i), v in rob.items() if n == S.name]
            for c in cands:
                sc = [m["score"] for m in c["runs"]]
                c["robust"] = robust_score(sc)
                c["flip_rate"] = float(np.mean([m.get("ok", False) for m in c["runs"]]))
            cands.sort(key=lambda c: -c["robust"])
            results[S.name]["candidates"] = [dict(prm=c["prm"], nominal_score=c["nominal"]["score"],
                                                  robust=c["robust"], flip_rate=c["flip_rate"]) for c in cands]
            if cands:
                log(f"[robust {time.time() - t0:6.0f}s] {S.name:14s} best robust {cands[0]['robust']:5.1f}"
                    f"  flipped {cands[0]['flip_rate'] * 100:.0f}% of {ROBUST_RUNS} disturbed runs")
        # generalisation: the best robust set on random boxes of the class's size range
        import boxes as bx
        tasks, who = [], []
        for S in searches:
            cands = results[S.name].get("candidates")
            if not cands:
                continue
            lo, hi = CLASSES[S.cls]["range"]
            for i in range(GENERAL_BOXES):
                a, b = S.rng.uniform(lo, hi, 2)
                L = S.rng.uniform(max(a, b), bx.BOX_MAX)
                mass = float(np.clip(S.rng.uniform(*bx.DENSITY_RANGE) * a * b * L, bx.MASS_MIN, bx.MASS_MAX))
                tasks.append(S.task([c["prm"] for c in cands], dims=(round(a, 3), round(L, 3), round(b, 3)), mass=mass))
                who.append((S, (a, L, b, mass)))
        gen = {}
        for (S, box), met in zip(who, ex.map(job, tasks)):
            gen.setdefault(S.name, []).append(dict(box=[float(v) for v in box], score=met["score"],
                                                   ok=met.get("ok", False), why=met.get("why", ""),
                                                   used=met.get("used", -1)))
        for S in searches:
            g = gen.get(S.name, [])
            if g:
                results[S.name]["general"] = dict(rate=float(np.mean([x["ok"] for x in g])),
                                                  mean_score=float(np.mean([x["score"] for x in g])), runs=g)
                log(f"[general {time.time() - t0:6.0f}s] {S.name:14s} flipped {sum(x['ok'] for x in g)}/{len(g)}"
                    f" random boxes of its size range, mean score {np.mean([x['score'] for x in g]):.1f}")
        film(ex, searches, "final")
    for c in {S.cls for S in searches}:
        path = os.path.join(BANK, f"flip_{c}.json")
        old = json.load(open(path)) if os.path.exists(path) else {}
        old.update({k: v for k, v in results.items() if v["cls"] == c})
        with open(path, "w") as f:
            json.dump(old, f, indent=1)
    log(f"=== done in {time.time() - t0:.0f} s; bank in {BANK}")


if __name__ == "__main__":
    main()
