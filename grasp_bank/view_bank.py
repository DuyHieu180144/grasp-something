"""Look at / replay the grasp bank of an object.

    python grasp_bank/view_bank.py beer_can                                # the bank: grasps per transition
    python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1           # viewer: validation run 0
    python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --run 5   # viewer: run 5 (its saved seed)
    python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --all     # viewer: all 30 runs, one after another
    python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --rerun   # no window: simulate every saved run again
                                                                           # and compare with the saved numbers
    python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --seeds 20  # no window: 20 NEW noisy runs
    python grasp_bank/view_bank.py beer_can --plan 66 --tr 1-0 --all       # a stage-3 result (screening runs)

--tr i-j = pick in resting pose i, put down in pose j.  (Not 1>0 unquoted: the shell reads '>' as a
redirection.  "1>0" in quotes, 1:0 and 1,0 are accepted too.)
Every saved run carries its seed (none = the nominal run): with the same MuJoCo version and model
files it replays exactly; the comparison prints any difference.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import objects as ob  # noqa: E402
from core import sim as sm  # noqa: E402

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank")
SHOW = [("score", "điểm", "{:.0f}"), ("success", "thành công", "{}"), ("why", "lý do", "{}"),
        ("slip_mm", "trượt mm", "{:.1f}"), ("slip_deg", "trượt °", "{:.1f}"), ("contact_slip_mm", "chạm trượt mm", "{:.1f}"),
        ("fingers_lost", "ngón mất", "{}"), ("push_mm", "đẩy mm", "{:.1f}"), ("place_mm", "đặt lệch mm", "{:.1f}"),
        ("place_deg", "đặt lệch °", "{:.1f}"), ("table_clear_mm", "cách bàn mm", "{:.1f}")]


def fmt(r, k, f):
    v = r.get(k)
    return "—" if v is None else (f.format(v) if not isinstance(v, str) else (v or "—"))


def table(rows, header):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    print("  ".join(h.ljust(n) for h, n in zip(header, w)))
    for r in rows:
        print("  ".join(str(x).ljust(n) for x, n in zip(r, w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--grasp", help="a grasp of the bank (bank.json), e.g. c27 or r76v0")
    ap.add_argument("--plan", type=int, help="a stage-3 result (sims.json / checked.json index)")
    ap.add_argument("--tr", help="transition i-j: pick in resting pose i, put down in pose j")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    a = ap.parse_args()
    if a.tr is not None:
        a.tr = re.sub(r"\s*(-|:|,|→|>|to)\s*", ">", a.tr.strip())
    name = os.path.basename(os.path.normpath(a.object))
    out = os.path.join(BANK, name)
    bank_path = os.path.join(out, "bank.json")
    B = None
    if os.path.exists(bank_path):
        with open(bank_path) as f:
            B = json.load(f)
    if a.plan is None and a.grasp is None:
        if B is None:
            sys.exit("chưa có bank.json: chạy build_bank.py, hoặc xem kết quả bước 3 bằng --plan N --tr i-j")
        print(f"NGÂN HÀNG {name} (tạo {B['created']}, MuJoCo {B['mujoco']}): mỗi cách đã chạy {B['rules']['validation_runs']} lần")
        for tr, main in B["transitions"].items():
            i, j = tr.split(">")
            ni, nj = B["poses"].get(i, {}).get("name", i), B["poses"].get(j, {}).get("name", j)
            print(f"\n== lấy ở tư thế {i} ({ni}) → đặt ở tư thế {j} ({nj}), --tr {i}-{j}: {len(main)} cách")
            g = B["grasps"]
            table([[e["grasp"], f"{e['success']}/{e['n_runs']}", f"{e['score']:.0f}",
                    f"{e['lever_mm']:.0f} mm" + (" giữa" if e["centred"] else ""), g[e["grasp"]]["kind_name"],
                    f"{g[e['grasp']]['opp']:.0f}°", f"{g[e['grasp']].get('human', 0):.2f}"] for e in main],
                  ["cách cầm", "thành công", "điểm", "lệch tâm", "kiểu", "cái đối", "giống người"])
        print("\n== dự bị")
        table([[e["grasp"], e["transition"].replace(">", "-"), f"{e['success']}/{e['n_runs']}", f"{e['score']:.0f}",
                f"{e['lever_mm']:.0f} mm"] for e in B["reserve"]], ["cách cầm", "chuyển đổi", "thành công", "điểm", "lệch tâm"])
        print("\nxem: python grasp_bank/view_bank.py", name, "--grasp ID --tr i-j [--run k | --all | --rerun | --seeds n]")
        return
    if a.grasp is not None:                                  # a grasp of the bank (validation runs)
        if B is None:
            sys.exit("chưa có bank.json")
        res = next((e for e in list(B["reserve"]) + [e for v in B["transitions"].values() for e in v]
                    if e["grasp"] == a.grasp and e["transition"] == a.tr), None)
        if res is None:
            sys.exit(f"cách cầm {a.grasp} không có trong ngân hàng cho chuyển đổi {a.tr}")
        plan, label, mjv = B["grasps"][a.grasp], a.grasp, B["mujoco"]
    else:                                                    # a stage-3 result (screening runs)
        with open(os.path.join(out, "sims.json")) as f:
            S = json.load(f)
        with open(os.path.join(out, "checked.json")) as f:
            plans = json.load(f)["plans"]
        res = next((x for x in S["results"] if x["plan"] == a.plan and x["transition"] == a.tr), None)
        if res is None:
            sys.exit(f"không có kết quả mô phỏng cho cách cầm {a.plan}, chuyển đổi {a.tr}")
        plan, label, mjv = plans[a.plan], f"#{a.plan}", S.get("mujoco")
    runs = res["runs"]                                       # each run carries its seed (None = nominal)
    i, j = map(int, a.tr.split(">"))
    o = ob.load(a.object)
    if mjv != __import__("mujoco").__version__:
        print(f"chú ý: kết quả lưu bằng MuJoCo {mjv}, đang chạy {__import__('mujoco').__version__}: có thể lệch")

    if a.rerun or a.seeds:
        sim = sm.Sim(o)
        rows = []
        if a.rerun:
            for k, r in enumerate(runs):
                r2 = sim.run(plan, i, j, seed=r.get("seed"))
                same = all(abs(float(r.get(q, 0)) - float(r2.get(q, 0))) < 1e-6 for q in ("score", "slip_mm", "place_mm"))
                rows.append([k, r.get("seed"), fmt(r, "score", "{:.0f}"), fmt(r2, "score", "{:.0f}"),
                             "giống" if same else "KHÁC", fmt(r2, "slip_mm", "{:.1f}"), fmt(r2, "place_mm", "{:.1f}"),
                             fmt(r2, "why", "{}")])
            table(rows, ["lần", "seed", "điểm đã lưu", "điểm chạy lại", "", "trượt mm", "đặt lệch mm", "lý do"])
        if a.seeds:
            sc = []
            for k in range(a.seeds):
                seed = 777000 + k
                r2 = sim.run(plan, i, j, seed=seed)
                sc.append(r2["score"])
                print(f"seed {seed}: điểm {r2['score']:.0f} {'' if r2['success'] else '(' + r2['why'] + ')'}")
            print(f"{a.seeds} lần mới: thành công {sum(x > 0 for x in sc)}/{a.seeds}, điểm cách cầm {sm.grasp_score(sc):.0f}"
                  f" (đã lưu: {res['score']:.0f})")
        return

    import mujoco.viewer
    sim = sm.Sim(o, visual=True)
    pick = list(range(len(runs))) if a.all else [a.run]
    with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.7, -20.0, 150.0
        v.cam.lookat[:] = [0.1, 0.0, 0.08]
        for k in pick:
            stored = runs[k]
            print(f"\n== cách cầm {label}, {a.tr.replace('>', ' → ')}, lần {k} (seed {stored.get('seed')})")
            t_wall = time.perf_counter()

            def cb(d, t):
                if not v.is_running():
                    raise KeyboardInterrupt
                v.sync()
                lag = t / a.speed - (time.perf_counter() - t_wall)
                if lag > 0:
                    time.sleep(lag)
            try:
                r2 = sim.run(plan, i, j, seed=stored.get("seed"), frame_cb=cb, frame_every=0.02)
            except KeyboardInterrupt:
                return
            table([[lbl, fmt(stored, q, f_), fmt(r2, q, f_)] for q, lbl, f_ in SHOW], ["", "đã lưu", "vừa chạy"])
            time.sleep(1.0)
        print("\nđóng cửa sổ viewer để thoát")
        while v.is_running():
            time.sleep(0.1)


if __name__ == "__main__":
    main()
