"""Build the grasp bank of one object.

    python grasp_bank/build_bank.py beer_can
    python grasp_bank/build_bank.py grasp_opt/objects/mug --review 16

Stages (README section 4; the time budget is shared between them):
  0  object analysis: mass, symmetry, resting poses                         [done]
  1  candidate grid + pre-screen + human-likeness, ordered list for step 2  [done]
  2  exact check in MuJoCo (closing, contacts, forces, approach)            [done]
  3  simulation of the transitions, score                                   [done]
  4  refine + final validation, save the bank                               [done]

Outputs in bank/<name>/:
  candidates.npz         stage 1: the ordered list for stage 2
  review/candidates.png  stage 1: the most human-like candidates, fingers closed by the SDF
  checked.json           stage 2: every candidate that passed, as a plan (contacts, squeeze torques,
                         usable resting poses with their insertion directions, force grade per
                         transition i>j), plus the rejection counts
  review/checked.png     stage 2: the best plans with their MuJoCo contacts (cyan)
  sims.json              stage 3: per (plan, transition) every run (seed, measurements, score) and
                         the grasp score; replay any run with view_bank.py
  review/sims.png        stage 3: the best grasp of each transition
  bank.json              stage 4: THE BANK: per transition the main grasps (validated with
                         VALID_RUNS runs, seeds saved) and a small reserve; every grasp as a full plan
  review/bank.png        stage 4: the main grasps of each transition

    python grasp_bank/build_bank.py beer_can --skip1      # stage 2 again on the saved candidates
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import candidates as cd  # noqa: E402
from core import checks as ck  # noqa: E402
from core import finalize as fz  # noqa: E402
from core import sim as sm  # noqa: E402
from core import human  # noqa: E402
from core import objects as ob  # noqa: E402
from core import render as rd  # noqa: E402
from core.torch_geom import ObjectField, TorchHand  # noqa: E402

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank")
N_ORDER = 1500           # candidates handed to stage 2 at most (human-like first, diverse)
WORKERS = 20
STAGE2_TIME = 180.0      # seconds at most for stage 2
STAGE3_TIME = 240.0      # seconds at most for stage 3
SCREEN_PER_TRANS = 150   # stage 3a: plans per transition given one nominal run
NOISY_RUNS = 8           # stage 3b: noisy runs added to a plan that passed its nominal run
SEED_BASE = 100000
STAGE4_TIME = 240.0      # seconds at most for stage 4
REFINE_TOP = 5           # per transition: refine around this many of the best ...
REFINE_CENTRED = 5       # ... and this many centred grasps that are not perfect yet
VALID_PER_TRANS = 12     # per transition: grasps validated with VALID_RUNS runs
VALID_RUNS = 30
REFINE_SEED, VALID_SEED = 5_000_000, 9_000_000
GRADES = ["chắc", "vừa đủ (không còn dư)", "chỉ giữ tĩnh (xoay / lắc có thể tuột)",
          "chưa chắc theo tính toán (để mô phỏng quyết)"]


def pose_name(o, k):
    k = int(k)
    return o.poses[k].get("name", str(k)) if k < len(o.poses) else str(k)


def approach_words(w_up):
    return "vào ngang" if w_up < 0.35 else ("vào chếch từ trên" if w_up < 0.8 else "vào từ trên")


def review(o, sc, order, th, field, path, n):
    """Contact sheet of the n most human-like candidates (more diverse than the stage-2 order)."""
    pick = cd.stage2_order(sc, n, pos_tol=0.02, ang_tol_deg=30.0)
    g = sc.grid
    u, touched = sc.u_touch[pick], sc.touched[pick]
    scene = rd.Scene(o, with_hand=True, width=480, height=400)
    tiles = []
    for r, i in enumerate(pick):
        j = sc.best_pose[i]
        d = sc.pose_dir[i, j]
        Rw = ob.rest_rotation(d)
        p = np.array([0.0, 0.0, -(o.hull_pts @ Rw.T)[:, 2].min()])
        scene.set_object(Rw, p)
        scene.set_hand(Rw @ g.R[i], Rw @ g.t[i] + p, u[r])
        ww = Rw @ g.w[i]
        hz = np.array([ww[0], ww[1]])
        if np.linalg.norm(hz) < 0.3:
            az = 225.0
        else:
            a = math.atan2(hz[1], hz[0]) + math.radians(40)
            az = math.degrees(math.atan2(-math.sin(a), -math.cos(a)))
        img = np.concatenate([scene.render(Rw @ o.com + p, dist=0.45, az=az, el=-25),
                              scene.render(Rw @ o.com + p, dist=0.45, az=az + 180.0, el=-25)], axis=1)
        up = -d
        fingers = "+".join(n_ for n_, k in zip(["cái", "trỏ", "giữa", "nhẫn", "út"], touched[r]) if k)
        kind = sc.kind[i]
        roll = sc.pose_roll[i, j]
        opp = "—" if np.isnan(sc.opp[i]) else f"{sc.opp[i]:.0f}°" + ("" if sc.thumb_side[i] else " (qua đầu vật)")
        appr = [nm for nm, ok in zip(cd.APPROACH, sc.approach[i, j]) if ok]
        tiles.append(rd.caption(img, [
            (f"#{r + 1}  {human.KIND_NAMES[kind]} ({fingers}) · cái đối {opp} · giống người {sc.human[i]:.2f}", rd.WHITE),
            f"tư thế {sc.poses[j]} · {approach_words(float(g.w[i] @ up))} · hở lòng bàn tay {g.gap[i] * 1000:.0f} mm"
            f" · {'tay chữ C' if g.yaw[i] == cd.C_YAW else 'ngón cái dự phòng'}",
            "đường vào: " + ", ".join(appr),
            f"cổ tay roll {'không xét' if np.isnan(roll) else f'{roll:.0f}°'} · ngón cái yaw {g.yaw[i]:.1f}"
            f" · dùng được ở tư thế {[sc.poses[k] for k in np.nonzero(sc.pose_ok[i])[0]]}",
        ], size=15))
    rd.sheet(tiles, 3, f"{o.name}: ứng viên giống người nhất (ngón khép tới khi chạm, xem trước bằng SDF) · mỗi ô 2 phía").save(path)


def stage1(o, out, th, field, poses, n_review, T):
    t0 = time.perf_counter()
    g = cd.build_grid(o, th, field, poses)
    T["1a lưới ứng viên"] = time.perf_counter() - t0
    sc = cd.prescreen(o, g, th, field, poses)
    T["1b lọc nhanh"] = sc.timing["prescreen"]
    cd.refine_by_closing(o, sc, th, field)
    T["1c khép ngón (SDF), góc đối ngón cái"] = sc.timing["closing"]
    cd.approach_check(o, sc, th, field)
    T["1d đường vào thẳng"] = sc.timing["approach"]
    t0 = time.perf_counter()
    order = cd.stage2_order(sc, N_ORDER)
    T["1e xếp thứ tự"] = time.perf_counter() - t0
    rj = sc.timing["reject"]
    print(f"   lưới {sc.timing['n_grid']} tư thế tay → qua lọc nhanh {sc.timing['n_kept']} → khép ngón vẫn chạm "
          f"{sc.timing['n_closed']} → có đường vào {sc.timing['n_approach']} → danh sách cho bước 2: {len(order)}")
    nC = int((sc.grid.yaw[order] == cd.C_YAW).sum())
    print(f"   trong danh sách: tay chữ C (ngón cái đối diện sẵn) {nC} xếp trước, ngón cái dự phòng {len(order) - nC} xếp sau")
    for nm, k in zip(cd.APPROACH, range(len(cd.APPROACH))):
        print(f"   đường vào '{nm}' dùng được: {int(sc.approach[order][:, :, k].any(1).sum())}")
    print(f"   loại: ngón cái vướng vật {rj['thumb_blocked']}, tay mở cắm vào vật {rj['open_hand_inside']}, "
          f"ngón cái không chạm {rj['thumb_misses']}, không ngón nào khác chạm {rj['fingers_miss']}, "
          f"không tư thế nằm yên nào dùng được (bàn / cổ tay) {rj['no_resting_pose']}  (một tư thế có thể bị nhiều lý do)")
    kinds = {human.KIND_NAMES[k]: int((sc.kind[order] == k).sum()) for k in range(len(human.KIND_NAMES))}
    print("   kiểu cầm dự đoán trong danh sách:", kinds)
    for j, k in enumerate(sc.poses):
        print(f"   dùng được ở tư thế {k}: {int(sc.pose_ok[order, j].sum())}")
    g2 = sc.grid
    opp_ok = (sc.opp[order] >= 150) & sc.thumb_side[order]
    print(f"   ngón cái đối diện ≥ 150° (như ảnh lon bia): {int(opp_ok.sum())}, trong đó 5 ngón: "
          f"{int((opp_ok & (sc.kind[order] == 0)).sum())}")
    np.savez_compressed(os.path.join(out, "candidates.npz"), R=g2.R[order], t=g2.t[order], yaw=g2.yaw[order],
                        gap=g2.gap[order], w=g2.w[order], kind=sc.kind[order], reach=sc.reach[order],
                        touched=sc.touched[order], u_touch=sc.u_touch[order], opp=sc.opp[order],
                        thumb_side=sc.thumb_side[order], approach=sc.approach[order],
                        human=sc.human[order], poses=np.array(sc.poses), pose_ok=sc.pose_ok[order],
                        pose_dir=sc.pose_dir[order], pose_roll=sc.pose_roll[order], pose_clear=sc.pose_clear[order])
    t0 = time.perf_counter()
    review(o, sc, order, th, field, os.path.join(out, "review", "candidates.png"), n_review)
    T["(ảnh duyệt 1)"] = time.perf_counter() - t0


# ------------------------------------------------------------------------------------ stage 2
_CHK = None


def _w_init(obj, cache):
    global _CHK
    torch.set_num_threads(1)
    _CHK = ck.Checker(ob.load(obj), cache)


def _w_check(arg):
    k, c = arg
    try:
        plan, why = _CHK.check(c)
    except Exception as e:                                   # noqa: BLE001  (a bad candidate must not stop the run)
        plan, why = None, f"lỗi: {type(e).__name__}: {e}"
    return k, plan, why


def plan_key(p):
    """Best first: 'C' hand, thumb opposed on the side, firmest force grade, human-like, alpha."""
    g = min(GRADES.index(v["grade"]) for v in p["transitions"].values())
    a = max(v["alpha_static"] for v in p["transitions"].values())
    return (not p["c_shape"], not (p["thumb_side"] and p["opp"] >= 150), g, -p["human"], -a)


def stage2(o, obj_arg, out, budget, n_review, T):
    z = np.load(os.path.join(out, "candidates.npz"))
    poses = [int(x) for x in z["poses"]]
    cands = [(k, dict(R=z["R"][k], t=z["t"][k], yaw=float(z["yaw"][k]), gap=float(z["gap"][k]), poses=poses,
                      pose_ok=z["pose_ok"][k], pose_dir=z["pose_dir"][k], approach=z["approach"][k],
                      human=float(z["human"][k]))) for k in range(len(z["R"]))]
    t0 = time.perf_counter()
    plans, reasons, n_done = [], {}, 0
    with Pool(WORKERS, initializer=_w_init, initargs=(obj_arg, os.path.join(out, "cache"))) as pool:
        for k, plan, why in pool.imap(_w_check, cands, chunksize=4):
            n_done += 1
            if plan is not None:
                plan["rank1"] = int(k)
                plans.append(plan)
            else:
                reasons[why] = reasons.get(why, 0) + 1
            if time.perf_counter() - t0 > budget:
                pool.terminate()
                break
    T["2 kiểm tra chính xác (MuJoCo)"] = time.perf_counter() - t0
    plans.sort(key=plan_key)
    print(f"   bước 2: kiểm {n_done}/{len(cands)} ứng viên → qua {len(plans)}")
    for why, n in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"      loại {n}: {why}")
    trans = sorted({k for p in plans for k in p["transitions"]})
    for tr in trans:
        cnt = {g: 0 for g in GRADES}
        for p in plans:
            if tr in p["transitions"]:
                cnt[p["transitions"][tr]["grade"]] += 1
        i, j = tr.split(">")
        print(f"      lấy ở tư thế {i} → đặt ở tư thế {j}: " + ", ".join(f"{g.split(' (')[0]} {n}" for g, n in cnt.items()))
    good = [p for p in plans if p["c_shape"] and p["thumb_side"] and p["opp"] >= 150]
    print(f"      tay chữ C + ngón cái đối ≥ 150° trên thân: {len(good)} "
          f"({sum(p['kind'] == 0 for p in good)} kiểu 5 ngón)")
    with open(os.path.join(out, "checked.json"), "w") as f:
        json.dump(dict(object=o.name, mujoco=__import__("mujoco").__version__, n_checked=n_done,
                       n_candidates=len(cands), rejected=reasons, plans=plans), f)
    t0 = time.perf_counter()
    review2(o, plans, os.path.join(out, "review", "checked.png"), n_review)
    T["(ảnh duyệt 2)"] = time.perf_counter() - t0


def review2(o, plans, path, n):
    """The best plans (plan_key), interleaved over the sets of usable resting poses."""
    groups = {}
    for p in plans:
        groups.setdefault(tuple(sorted(p["poses"])), []).append(p)
    lists = [groups[k] for k in sorted(groups, key=lambda k: (-len(k), k))]
    pick, r = [], 0
    while len(pick) < n and any(r < len(x) for x in lists):
        for x in lists:
            if r < len(x) and len(pick) < n:
                pick.append(x[r])
        r += 1
    scene = rd.Scene(o, with_hand=True, width=480, height=400)
    tiles = []
    for r, p in enumerate(pick):
        k = sorted(p["poses"], key=lambda k: GRADES.index(p["transitions"][f"{k}>{k}"]["grade"]))[0]
        d = np.asarray(p["poses"][k]["down"])
        Rw = ob.rest_rotation(d)
        pw = np.array([0.0, 0.0, -(o.hull_pts @ Rw.T)[:, 2].min()])
        R, t = np.asarray(p["R"]), np.asarray(p["t"])
        scene.set_object(Rw, pw)
        scene.set_hand(Rw @ R, Rw @ t + pw, np.asarray(p["u_contact"]))
        mk = [(Rw @ np.asarray(c["p_obj"]) + pw, (0.0, 1.0, 1.0, 1.0), 0.004) for c in p["contacts"]]
        w = (Rw @ (t + R[:, 2] * 0.09 - o.com))
        a_ = math.atan2(w[1], w[0]) + math.radians(40) if np.hypot(w[0], w[1]) > 0.02 else math.radians(45)
        az = math.degrees(math.atan2(-math.sin(a_), -math.cos(a_)))
        look = Rw @ o.com + pw
        img = np.concatenate([scene.render(look, dist=0.45, az=az, el=-25, markers=mk),
                              scene.render(look, dist=0.45, az=az + 180.0, el=-25, markers=mk)], axis=1)
        tr = "  ".join(f"{kk.replace('>', '→')}: {v['grade'].split(' (')[0]}" for kk, v in p["transitions"].items())
        fingers = "+".join({"thumb": "cái", "index": "trỏ", "middle": "giữa", "ring": "nhẫn", "pinky": "út"}[f]
                           for f in p["fingers"])
        palm = "> 12" if p["palm_dist"] is None else f"{p['palm_dist'] * 1000:.0f}"
        tiles.append(rd.caption(img, [
            (f"#{r + 1}  {p['kind_name']} ({fingers}) · cái đối {p['opp']:.0f}°"
             + ("" if p["thumb_side"] else " (qua đầu vật)") + f" · giống người {p['human']:.2f}", rd.WHITE),
            f"hở lòng bàn tay {palm} mm"
            f" · {'tay chữ C' if p['c_shape'] else 'ngón cái dự phòng'}"
            f" · hiển thị ở tư thế {k}",
            "lực: " + tr,
            "đường vào: " + "; ".join(f"tư thế {kk}: {', '.join(v['approach'])}" for kk, v in p["poses"].items()),
        ], size=14))
    rd.sheet(tiles, 3, f"{o.name}: bước 2 (MuJoCo) · điểm chạm xanh = chỗ ngón chạm đầu tiên khi khép · mỗi ô 2 phía").save(path)


# ------------------------------------------------------------------------------------ stage 3
_SIM = None
_PLANS = None


def _s_init(obj, plans_path):
    global _SIM, _PLANS
    torch.set_num_threads(1)
    _SIM = sm.Sim(ob.load(obj))
    with open(plans_path) as f:
        _PLANS = json.load(f)["plans"]


def run_seed(plan_idx, trans_idx, run):
    """Seed of run `run` of (plan, transition); run 0 is the nominal run (no noise)."""
    return None if run == 0 else SEED_BASE * (1 + plan_idx) + 100 * trans_idx + run


def _s_run(arg):
    pi, tr, ti, run = arg
    i, j = map(int, tr.split(">"))
    try:
        r = _SIM.run(_PLANS[pi], i, j, seed=run_seed(pi, ti, run))
    except Exception as e:                                   # noqa: BLE001
        r = dict(success=False, score=0.0, why=f"lỗi: {type(e).__name__}: {e}")
    r["run"] = run
    return pi, tr, r


def stage3(o, obj_arg, out, budget, n_review, T):
    t0 = time.perf_counter()
    path = os.path.join(out, "checked.json")
    with open(path) as f:
        plans = json.load(f)["plans"]
    trans = sorted({k for p in plans for k in p["transitions"]})
    tindex = {tr: k for k, tr in enumerate(trans)}
    # 3a: one nominal run for the first SCREEN_PER_TRANS plans of every transition (plans are sorted
    # best first by stage 2), interleaved so that every transition is covered early
    queues = {tr: [pi for pi, p in enumerate(plans) if tr in p["transitions"]][:SCREEN_PER_TRANS] for tr in trans}
    jobs, r_ = [], 0
    while any(r_ < len(q) for q in queues.values()):
        for tr in trans:
            if r_ < len(queues[tr]):
                jobs.append((queues[tr][r_], tr, tindex[tr], 0))
        r_ += 1
    runs = {}
    with Pool(WORKERS, initializer=_s_init, initargs=(obj_arg, path)) as pool:
        done_a = 0
        for pi, tr, r in pool.imap(_s_run, jobs, chunksize=2):
            runs.setdefault((pi, tr), []).append(r)
            done_a += 1
            if time.perf_counter() - t0 > 0.4 * budget:
                pool.terminate()
                break
    T["3a sàng: 1 lần chuẩn"] = time.perf_counter() - t0
    # 3b: noisy runs for the pairs that passed, best nominal score first
    t1 = time.perf_counter()
    passed = sorted([k for k, v in runs.items() if v[0]["success"]], key=lambda k: -runs[k][0]["score"])
    jobs = [(pi, tr, tindex[tr], rr) for pi, tr in passed for rr in range(1, NOISY_RUNS + 1)]
    done_b = 0
    with Pool(WORKERS, initializer=_s_init, initargs=(obj_arg, path)) as pool:
        for pi, tr, r in pool.imap(_s_run, jobs, chunksize=2):
            runs[(pi, tr)].append(r)
            done_b += 1
            if time.perf_counter() - t0 > budget:
                pool.terminate()
                break
    T["3b chấm điểm: 8 lần có nhiễu"] = time.perf_counter() - t1
    results = []
    for (pi, tr), rr in runs.items():
        rr.sort(key=lambda r: r["run"])
        full = len(rr) == 1 + NOISY_RUNS
        sc = sm.grasp_score([r["score"] for r in rr]) if full else 0.0
        lever = plans[pi].get("lever_mm", 0.0)
        results.append(dict(plan=pi, transition=tr, n_runs=len(rr), complete=full,
                            success=sum(r["success"] for r in rr), score=sc, lever_mm=lever,
                            rank=sm.rank_score(sc, lever) if full else -1e9, runs=rr))
    half = 0.5 * cd.shape_info(o)["half_len"] * 2000                  # half length [mm]
    for x in results:
        x["centred"] = bool((x["lever_mm"] or 0.0) <= sm.CENTRED_FRAC * half)
    results.sort(key=lambda x: sm.rank_key(x, half, plans[x["plan"]]["human"]))
    with open(os.path.join(out, "sims.json"), "w") as f:
        json.dump(dict(object=o.name, mujoco=__import__("mujoco").__version__, seed_base=SEED_BASE,
                       noisy_runs=NOISY_RUNS, transitions=trans, results=results), f)
    print(f"   bước 3: {done_a} lần chạy chuẩn ({len(runs)} cặp cách cầm × chuyển đổi), qua {len(passed)} → "
          f"{done_b} lần có nhiễu")
    for tr in trans:
        rs = [x for x in results if x["transition"] == tr and x["complete"]]
        good = [x for x in rs if x["success"] == 1 + NOISY_RUNS]
        best = rs[0] if rs else None
        i, j = tr.split(">")
        print(f"      {pose_name(o, i)} → {pose_name(o, j)} ({i}-{j}): đủ 9 lần {len(rs)}, chắc 9/9 {len(good)}"
              + (f", xếp đầu: cách cầm #{best['plan']} điểm {best['score']:.0f} ({best['success']}/9), lệch tâm "
                 f"{best['lever_mm']:.0f} mm" + (" (cầm giữa)" if best.get("centred") else "") if best else ""))
    review3(o, plans, results, trans, os.path.join(out, "review", "sims.png"), n_review)


def rerank(o, out, n_review):
    """Re-sort a saved sims.json with the current ranking rule and redraw its review sheet."""
    with open(os.path.join(out, "checked.json")) as f:
        plans = json.load(f)["plans"]
    with open(os.path.join(out, "sims.json")) as f:
        S = json.load(f)
    half = 0.5 * cd.shape_info(o)["half_len"] * 2000
    for x in S["results"]:
        x["lever_mm"] = plans[x["plan"]].get("lever_mm", 0.0)
        x["rank"] = sm.rank_score(x["score"], x["lever_mm"]) if x["complete"] else -1e9
        x["centred"] = bool(x["lever_mm"] <= sm.CENTRED_FRAC * half)
    S["results"].sort(key=lambda x: sm.rank_key(x, half, plans[x["plan"]]["human"]))
    with open(os.path.join(out, "sims.json"), "w") as f:
        json.dump(S, f)
    for tr in S["transitions"]:
        best = next((x for x in S["results"] if x["transition"] == tr and x["complete"]), None)
        if best:
            print(f"   {tr}: xếp đầu cách cầm #{best['plan']} điểm {best['score']:.0f} ({best['success']}/9), "
                  f"lệch tâm {best['lever_mm']:.0f} mm" + (" (cầm giữa)" if best["centred"] else ""))
    review3(o, plans, S["results"], S["transitions"], os.path.join(out, "review", "sims.png"), n_review)


# ------------------------------------------------------------------------------------ stage 4
_W4 = None


def _w4_init(obj, cache):
    global _W4
    torch.set_num_threads(1)
    o = ob.load(obj)
    _W4 = (ck.Checker(o, cache), sm.Sim(o))


def _w4_job(job):
    kind = job[0]
    try:
        if kind == "check":
            _, key, cand = job
            plan, why = _W4[0].check(cand)
            return kind, key, (plan, why)
        _, key, plan, tr, seed = job
        i, j = map(int, tr.split(">"))
        r = _W4[1].run(plan, i, j, seed=seed)
        return kind, key, r
    except Exception as e:                                   # noqa: BLE001
        return kind, job[1], (None, f"lỗi: {type(e).__name__}: {e}") if kind == "check" else \
            dict(success=False, score=0.0, why=f"lỗi: {e}", seed=job[4])


def _entry(gid, plan, tr, runs, half):
    """Result record of one grasp for one transition (scores over its runs)."""
    runs = sorted(runs, key=lambda r: (r.get("seed") is not None, r.get("seed") or 0))
    n = len(runs)
    succ = sum(r["success"] for r in runs)
    sc = sm.grasp_score([r["score"] for r in runs])
    lever = plan.get("lever_mm", 0.0)
    return dict(grasp=gid, transition=tr, n_runs=n, complete=True, success=succ, score=sc, lever_mm=lever,
                rank=sm.rank_score(sc, lever), centred=bool(lever <= sm.CENTRED_FRAC * half), runs=runs)


def stage4(o, obj_arg, out, budget, n_review, T):
    t0 = time.perf_counter()
    with open(os.path.join(out, "checked.json")) as f:
        checked = json.load(f)["plans"]
    with open(os.path.join(out, "sims.json")) as f:
        S = json.load(f)
    half = 0.5 * cd.shape_info(o)["half_len"] * 2000
    trans = S["transitions"]
    plans = {f"c{x['plan']}": checked[x["plan"]] for x in S["results"]}           # every simulated plan
    entries = {tr: [] for tr in trans}
    for x in S["results"]:
        if x["complete"]:
            e = dict(x, grasp=f"c{x['plan']}")
            entries[x["transition"]].append(e)
    hum = lambda gid: plans[gid].get("human", 0.0)  # noqa: E731
    for tr in trans:
        entries[tr].sort(key=lambda e: sm.rank_key(e, half, hum(e["grasp"])))
    # 4a: refinement around the best and the centred-but-not-perfect grasps
    rng = np.random.default_rng(0)
    seeds, var = [], {}
    for tr in trans:
        top = entries[tr][:REFINE_TOP]
        cen = [e for e in entries[tr] if e["centred"] and not sm.is_perfect(e["success"], e["n_runs"])][:REFINE_CENTRED]
        for e in top + [c for c in cen if c not in top]:
            seeds.append((e["grasp"], tr))
    jobs = []
    for gid, tr in seeds:
        for k, (R, t, label) in enumerate(fz.variants(o, plans[gid], rng)):
            key = f"{gid}v{k}@{tr}"
            var[key] = dict(parent=gid, tr=tr, label=label)
            jobs.append(("check", key, fz.candidate_from_plan(plans[gid], R, t)))
    n_var, n_ok, n_nom, n_full = len(jobs), 0, 0, 0
    refined = {}
    with Pool(WORKERS, initializer=_w4_init, initargs=(obj_arg, os.path.join(out, "cache"))) as pool:
        checked_v = {}
        for _, key, (plan, why) in pool.imap_unordered(_w4_job, jobs, chunksize=2):
            if plan is not None and var[key]["tr"] in plan["transitions"]:
                plan = json.loads(json.dumps(plan, default=float))       # same form as checked.json (str keys)
                plan["source"] = f"tinh chỉnh từ {var[key]['parent']} ({var[key]['label']})"
                checked_v[key] = plan
        n_ok = len(checked_v)
        sim_jobs = [("sim", key, plan, var[key]["tr"], None) for key, plan in checked_v.items()]
        nominal = {}
        for _, key, r in pool.imap_unordered(_w4_job, sim_jobs, chunksize=2):
            nominal[key] = r
        good = [k for k, r in nominal.items() if r["success"]]
        n_nom = len(good)
        noisy = [("sim", k, checked_v[k], var[k]["tr"], REFINE_SEED + 1000 * g + rr)
                 for g, k in enumerate(good) for rr in range(1, NOISY_RUNS + 1)]
        runs = {k: [nominal[k]] for k in good}
        for _, key, r in pool.imap_unordered(_w4_job, noisy, chunksize=2):
            runs[key].append(r)
            if time.perf_counter() - t0 > 0.45 * budget:
                pool.terminate()
                break
    for key, rr in runs.items():
        if len(rr) == 1 + NOISY_RUNS:
            gid = "r" + key.split("@")[0][1:]
            plans[gid] = checked_v[key]
            e = _entry(gid, checked_v[key], var[key]["tr"], rr, half)
            entries[var[key]["tr"]].append(e)
            refined[gid] = e
            n_full += 1
    T["4a tinh chỉnh"] = time.perf_counter() - t0
    # the grasps to validate: best first, each different enough from those already taken (variants of
    # one grasp are near-duplicates: only the best of them goes on)
    better = {tr: 0 for tr in trans}
    to_valid = {}
    for tr in trans:
        entries[tr].sort(key=lambda e: sm.rank_key(e, half, hum(e["grasp"])))
        pick = []
        for e in entries[tr]:
            if len(pick) >= VALID_PER_TRANS:
                break
            if all(fz.different(plans[e["grasp"]], plans[q["grasp"]]) for q in pick):
                pick.append(e)
        to_valid[tr] = pick
        better[tr] = sum(e["grasp"].startswith("r") for e in pick)
    # 4b: validation, VALID_RUNS new noisy runs for the best VALID_PER_TRANS of each transition
    t1 = time.perf_counter()
    vjobs, vkey = [], {}
    for tr in trans:
        for e in to_valid[tr]:
            k = len(vkey)
            vkey[(e["grasp"], tr)] = k
            vjobs += [("sim", (e["grasp"], tr), plans[e["grasp"]], tr, VALID_SEED + 1000 * k + rr)
                      for rr in range(VALID_RUNS)]
    vruns = {}
    with Pool(WORKERS, initializer=_w4_init, initargs=(obj_arg, os.path.join(out, "cache"))) as pool:
        for _, key, r in pool.imap_unordered(_w4_job, vjobs, chunksize=4):
            vruns.setdefault(tuple(key), []).append(r)
            if time.perf_counter() - t0 > budget:
                pool.terminate()
                break
    T["4b xác nhận 30 lần"] = time.perf_counter() - t1
    # 4c: the bank
    valid = {tr: [] for tr in trans}
    for (gid, tr), rr in vruns.items():
        if len(rr) == VALID_RUNS:
            e = _entry(gid, plans[gid], tr, rr, half)
            screen = next(x for x in entries[tr] if x["grasp"] == gid)
            e["screening"] = dict(success=screen["success"], n_runs=screen["n_runs"], score=screen["score"],
                                  runs=screen["runs"])
            valid[tr].append(e)
    bank = dict(object=o.name, mujoco=__import__("mujoco").__version__, created=time.strftime("%Y-%m-%d %H:%M"),
                mass=o.mass, com=o.com.tolist(), symmetry=o.symmetry.describe(),
                poses={str(k): dict(name=pose_name(o, k), down=np.asarray(o.poses[k]["down"]).tolist(), prob=o.poses[k]["prob"],
                                    tilt_deg=o.poses[k]["tilt_deg"], rolls_freely=bool(o.poses[k]["free_axes"]))
                       for k in cd.pose_set(o)},
                accelerations=dict(vertical=sm.SHAKE_ACC[0], horizontal=sm.SHAKE_ACC[1]),
                rules=dict(main_per_transition=fz.MAIN_PER_TRANS, main_min_rate=fz.MAIN_MIN_RATE,
                           reserve_total=fz.RESERVE_TOTAL, validation_runs=VALID_RUNS,
                           centred_frac=sm.CENTRED_FRAC), transitions={}, reserve=[], grasps={})
    left = []
    for tr in trans:
        valid[tr].sort(key=lambda e: sm.rank_key(e, half, hum(e["grasp"])))
        main = []
        for e in valid[tr]:
            if len(main) >= fz.MAIN_PER_TRANS or e["success"] < fz.MAIN_MIN_RATE * e["n_runs"]:
                left.append(e)
                continue
            if all(fz.different(plans[e["grasp"]], plans[m["grasp"]]) for m in main):
                main.append(e)
            else:
                left.append(e)
        bank["transitions"][tr] = main
    r_ = 0
    pools = {tr: [e for e in left if e["transition"] == tr and e["success"] >= fz.RESERVE_MIN_RATE * e["n_runs"]]
             for tr in trans}
    while len(bank["reserve"]) < fz.RESERVE_TOTAL and any(r_ < len(v) for v in pools.values()):
        for tr in trans:
            if r_ < len(pools[tr]) and len(bank["reserve"]) < fz.RESERVE_TOTAL:
                bank["reserve"].append(pools[tr][r_])
        r_ += 1
    used = {e["grasp"] for v in bank["transitions"].values() for e in v} | {e["grasp"] for e in bank["reserve"]}
    for gid in used:
        p = dict(plans[gid])
        p.setdefault("source", f"bước 2, cách cầm #{gid[1:]}" if gid.startswith("c") else p.get("source", ""))
        bank["grasps"][gid] = p
    with open(os.path.join(out, "bank.json"), "w") as f:
        json.dump(bank, f)
    print(f"   bước 4: tinh chỉnh quanh {len(seeds)} cách cầm: {n_var} biến thể → qua kiểm tra {n_ok} → qua lần chuẩn "
          f"{n_nom} → đủ 9 lần {n_full}")
    print(f"           xác nhận {len(vruns)} cách cầm × {VALID_RUNS} lần")
    for tr in trans:
        main = bank["transitions"][tr]
        i, j = tr.split(">")
        b = main[0] if main else None
        print(f"      {pose_name(o, i)} → {pose_name(o, j)} ({i}-{j}): ngân hàng {len(main)} cách (trong {len(to_valid[tr])} cách đem xác nhận, "
              f"{better[tr]} là biến thể tinh chỉnh)"
              + (f" · đứng đầu {b['grasp']}: {b['success']}/{b['n_runs']}, điểm {b['score']:.0f}, lệch tâm "
                 f"{b['lever_mm']:.0f} mm" + (" (cầm giữa)" if b["centred"] else "") if b else " · KHÔNG có cách đạt"))
    print(f"      dự bị: {len(bank['reserve'])} cách")
    review4(o, bank, os.path.join(out, "review", "bank.png"))


def review4(o, bank, path, per_trans=3):
    """The first per_trans main grasps of every transition."""
    rows = []
    for tr, main in bank["transitions"].items():
        rows += main[:per_trans]
    if not rows:
        return
    scene = rd.Scene(o, with_hand=True, width=480, height=400)
    tiles = []
    for e in rows:
        p = bank["grasps"][e["grasp"]]
        i, j = e["transition"].split(">")
        d = np.asarray(p["poses"][i]["down"])
        Rw = ob.rest_rotation(d)
        pw = np.array([0.0, 0.0, -(o.hull_pts @ Rw.T)[:, 2].min()])
        R, t = np.asarray(p["R"]), np.asarray(p["t"])
        scene.set_object(Rw, pw)
        scene.set_hand(Rw @ R, Rw @ t + pw, np.asarray(p["u_contact"]))
        w = Rw @ (t + R[:, 2] * 0.09 - o.com)
        a_ = math.atan2(w[1], w[0]) + math.radians(40) if np.hypot(w[0], w[1]) > 0.02 else math.radians(45)
        az = math.degrees(math.atan2(-math.sin(a_), -math.cos(a_)))
        look = Rw @ o.com + pw
        img = np.concatenate([scene.render(look, dist=0.45, az=az, el=-25),
                              scene.render(look, dist=0.45, az=az + 180.0, el=-25)], axis=1)
        sc = e.get("screening", {})
        tiles.append(rd.caption(img, [
            (f"{i} → {j} · {e['grasp']} · {e['success']}/{e['n_runs']} lần · điểm {e['score']:.0f}"
             f" · lệch tâm {e['lever_mm']:.0f} mm" + (" (cầm giữa)" if e["centred"] else ""),
             rd.GREEN if e["success"] == e["n_runs"] else rd.WHITE),
            f"{p['kind_name']} · cái đối {p['opp']:.0f}° · giống người {p.get('human', 0):.2f}"
            f" · sàng: {sc.get('success', '?')}/{sc.get('n_runs', '?')}",
            (p.get("source") or ""),
            f"xem: python grasp_bank/view_bank.py {o.name} --grasp {e['grasp']} --tr {i}-{j} --all",
        ], size=14))
    rd.sheet(tiles, 3, f"{o.name}: NGÂN HÀNG (bước 4) · {per_trans} cách đầu của mỗi chuyển đổi, đã xác nhận 30 lần").save(path)


def review3(o, plans, results, trans, path, n):
    """Per transition the best scored grasps (complete runs), round-robin over transitions."""
    lists = [[x for x in results if x["transition"] == tr and x["complete"]] for tr in trans]
    pick, r = [], 0
    while len(pick) < n and any(r < len(x) for x in lists):
        for x in lists:
            if r < len(x) and len(pick) < n:
                pick.append(x[r])
        r += 1
    if not pick:
        return
    scene = rd.Scene(o, with_hand=True, width=480, height=400)
    tiles = []
    for x in pick:
        p = plans[x["plan"]]
        i, j = x["transition"].split(">")
        d = np.asarray(p["poses"][i]["down"])
        Rw = ob.rest_rotation(d)
        pw = np.array([0.0, 0.0, -(o.hull_pts @ Rw.T)[:, 2].min()])
        R, t = np.asarray(p["R"]), np.asarray(p["t"])
        scene.set_object(Rw, pw)
        scene.set_hand(Rw @ R, Rw @ t + pw, np.asarray(p["u_contact"]))
        w = Rw @ (t + R[:, 2] * 0.09 - o.com)
        a_ = math.atan2(w[1], w[0]) + math.radians(40) if np.hypot(w[0], w[1]) > 0.02 else math.radians(45)
        az = math.degrees(math.atan2(-math.sin(a_), -math.cos(a_)))
        look = Rw @ o.com + pw
        img = np.concatenate([scene.render(look, dist=0.45, az=az, el=-25),
                              scene.render(look, dist=0.45, az=az + 180.0, el=-25)], axis=1)
        rr = x["runs"]
        mean = lambda k: float(np.mean([r_.get(k, 0) for r_ in rr if r_["success"]] or [0]))  # noqa: E731
        fails = {}
        for r_ in rr:
            if not r_["success"]:
                fails[r_["why"]] = fails.get(r_["why"], 0) + 1
        tiles.append(rd.caption(img, [
            (f"lấy ở tư thế {i} → đặt ở tư thế {j} · cách cầm #{x['plan']} · ĐIỂM {x['score']:.0f} · thành công {x['success']}/9"
             f" · lệch tâm {x['lever_mm']:.0f} mm" + (" (cầm giữa)" if x.get("centred") else ""),
             rd.GREEN if x["success"] == 9 else rd.WHITE),
            f"{p['kind_name']} · cái đối {p['opp']:.0f}° · giống người {p['human']:.2f} · lực (bước 2): "
            f"{p['transitions'][x['transition']]['grade'].split(' (')[0]}",
            f"trung bình khi thành công: trượt {mean('slip_mm'):.1f} mm / {mean('slip_deg'):.1f}° · điểm chạm trượt "
            f"{mean('contact_slip_mm'):.1f} mm · đặt lệch {mean('place_mm'):.0f} mm / {mean('place_deg'):.0f}°",
            ("thất bại: " + ", ".join(f"{k} ×{v}" for k, v in fails.items())) if fails else "không lần nào thất bại",
            f"xem lại: python grasp_bank/view_bank.py {o.name} --plan {x['plan']} --tr {x['transition'].replace('>', '-')} --all",
        ], size=14))
    rd.sheet(tiles, 3, f"{o.name}: bước 3 (mô phỏng) · cách cầm điểm cao nhất của mỗi chuyển đổi · hình: lúc cầm, 2 phía").save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--budget", type=float, default=900.0, help="seconds for all stages")
    ap.add_argument("--review", type=int, default=12, help="candidates drawn in the review sheets")
    ap.add_argument("--skip1", action="store_true", help="reuse the saved candidates.npz")
    ap.add_argument("--skip2", action="store_true", help="reuse the saved checked.json (with --skip1: stage 3 only)")
    ap.add_argument("--rerank", action="store_true", help="only re-sort the saved sims.json and redraw review/sims.png")
    ap.add_argument("--skip3", action="store_true", help="reuse the saved sims.json (with --skip1 --skip2: stage 4 only)")
    a = ap.parse_args()
    torch.set_num_threads(cd.TORCH_THREADS)
    T = {}
    T_start = time.perf_counter()
    t0 = time.perf_counter()
    o = ob.load(a.object)
    out = os.path.join(BANK, o.name)
    os.makedirs(os.path.join(out, "review"), exist_ok=True)
    th = TorchHand()
    field = ObjectField([p[0] for p in o.parts], cache_dir=os.path.join(out, "cache"))
    poses = cd.pose_set(o)
    T["0 phân tích vật + SDF"] = time.perf_counter() - t0
    print(f"== {o.name}: {o.mass:.3f} kg · {'; '.join(o.symmetry.describe())}"
          + (" · tư thế lấy từ poses.json" if o.poses and "name" in o.poses[0] else " · (chưa có poses.json: chạy add_object.py)"))
    for k in poses:
        p = o.poses[k]
        print(f"   tư thế {k} ({pose_name(o, k)}): {p['prob'] * 100:.1f}%, nghiêng {p['tilt_deg']:.0f}° mới đổ"
              + (", lăn tự do" if p["free_axes"] else ""))
    if a.rerank:
        rerank(o, out, a.review)
        return
    if not (a.skip1 and os.path.exists(os.path.join(out, "candidates.npz"))):
        stage1(o, out, th, field, poses, a.review, T)
    if not (a.skip2 and os.path.exists(os.path.join(out, "checked.json"))):
        left = a.budget - (time.perf_counter() - T_start)
        stage2(o, a.object, out, min(STAGE2_TIME, max(30.0, left)), a.review, T)
    if not (a.skip3 and os.path.exists(os.path.join(out, "sims.json"))):
        left = a.budget - (time.perf_counter() - T_start)
        stage3(o, a.object, out, min(STAGE3_TIME, max(60.0, left)), a.review, T)
    left = a.budget - (time.perf_counter() - T_start)
    stage4(o, a.object, out, min(STAGE4_TIME, max(90.0, left)), a.review, T)
    print("   thời gian:", ", ".join(f"{k} {v:.1f} s" for k, v in T.items()),
          f"· tổng {time.perf_counter() - T_start:.0f} s")
    print(f"   Đã lưu {out}/: bank.json (ngân hàng), candidates.npz, checked.json, sims.json, review/")


if __name__ == "__main__":
    main()
