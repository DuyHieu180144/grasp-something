"""MuJoCo renders and GIFs of the report (run from anywhere with the dex-retargeting venv):

    python report/scripts/renders.py [name ...]      # all figures, or only the named ones

Writes report/media/r_*.png / r_*.gif.  Uses the planner's own code (grasp_opt/) and the plans
saved by `run_demo_grasp.py --object <obj> --gif` in grasp_opt/results_<obj>/plans.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GO = os.path.join(ROOT, "grasp_opt")
OUT = os.path.join(ROOT, "report", "media")
sys.path.insert(0, GO)
os.chdir(GO)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import demo_grasp as dg  # noqa: E402
import run_demo_grasp as rdg  # noqa: E402
import scene  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CYAN, YELLOW, RED, GREEN, WHITE = (0, 1, 1, 1), (1, 0.85, 0, 1), (0.9, 0.15, 0.1, 1), (0.2, 0.8, 0.3, 1), (1, 1, 1, 1)
EV = {}


def ev_of(obj):
    if obj not in EV:
        EV[obj] = dg.Evaluator(os.path.join(GO, f"results_{obj}", "template_used.json"))
    return EV[obj]


def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def add_geom(scn, typ, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, typ, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                        (np.eye(3) if mat is None else np.asarray(mat)).reshape(-1), np.asarray(rgba, np.float32))
    scn.ngeom += 1
    return g


def add_arrow(scn, p, q, rgba, width=0.004):
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, [1, 1, 1], [0, 0, 0], rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(p, float), np.asarray(q, float))


def add_line(scn, p, q, rgba, width=2.0):
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_LINE, [1, 1, 1], [0, 0, 0], rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(p, float), np.asarray(q, float))


def add_dot(scn, p, rgba, r=0.005):
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], p, rgba)
    if g is not None:
        g.emission = 0.6


def pose(ev, R, pos, u, model="m", hide_obj=False):
    """Object at rest, hand at (R, pos) with actuated values u, kinematics only."""
    m, d, I = (ev.m, ev.d, ev.I) if model == "m" else (ev.mc, ev.dc, ev.Ic)
    q = I["obj_q"]
    mujoco.mj_resetData(m, d)
    d.qpos[q:q + 7] = ev.rest
    if hide_obj:
        d.qpos[q:q + 3] = [3.0, 3.0, -1.0]
    scene.set_hand(m, d, I, np.asarray(R), np.asarray(pos), np.asarray(u, float))
    mujoco.mj_forward(m, d)
    return m, d, I


def render(m, d, c, w=640, h=480, groups=(0, 1, 2), extra=None, obj_alpha=None, I=None):
    r = mujoco.Renderer(m, h, w)
    opt = mujoco.MjvOption()
    for k in range(6):
        opt.geomgroup[k] = 1 if k in groups else 0
    old = None
    if obj_alpha is not None:
        old = float(m.mat_rgba[I["obj_mat"], 3])
        m.mat_rgba[I["obj_mat"], 3] = obj_alpha
    r.update_scene(d, camera=c, scene_option=opt)
    if extra:
        extra(r.scene)
    img = r.render()
    if old is not None:
        m.mat_rgba[I["obj_mat"], 3] = old
    r.close()
    return Image.fromarray(img)


def label(im, text, xy=(10, 8), sz=20, color=(30, 30, 30), bg=(255, 255, 255, 210), bold=True):
    import re as _re
    text = _re.sub(r"(\d)\.(\d)", r"\1,\2", text)        # Vietnamese decimal comma
    im = im.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f = font(sz, bold)
    lines = text.split("\n")
    wmax = max(dr.textlength(t, font=f) for t in lines)
    dr.rounded_rectangle([xy[0] - 6, xy[1] - 4, xy[0] + wmax + 6, xy[1] + (sz + 6) * len(lines) + 2], 6, fill=bg)
    for k, t in enumerate(lines):
        dr.text((xy[0], xy[1] + k * (sz + 6)), t, font=f, fill=color)
    return Image.alpha_composite(im, ov).convert("RGB")


def hstack(ims, gap=6):
    H = max(i.size[1] for i in ims)
    W = sum(i.size[0] for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.size[0] + gap
    return out


def vstack(ims, gap=6):
    W = max(i.size[0] for i in ims)
    H = sum(i.size[1] for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.size[1] + gap
    return out


def save(im, name):
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, name))
    print("wrote", name)


def hand_frame_world(R, pos):
    return np.asarray(pos), np.asarray(R)


# =========================================================================== 2. hand model
def fig_hand():
    ev = ev_of("cup_small")
    R = dg.hand_frame_at(0.0, 0.0, 0.0)
    pos = np.array([0.0, 0.0, 0.30])
    u = [0.3, 0.3, 0.3, 0.3, 0.0, 0.6]
    m, d, I = pose(ev, R, pos, u)
    pc = pos + R @ dg.PALM_C
    c = cam(pc + R @ np.array([0, 0, 0.03]), 0.38, 160, -15)

    def axes(scn):
        o = pos
        for k, col in enumerate(((0.9, 0.1, 0.1, 1), (0.1, 0.75, 0.1, 1), (0.1, 0.3, 0.95, 1))):
            add_arrow(scn, o, o + R[:, k] * 0.08, col, 0.004)
    a = render(m, d, c, 560, 520, groups=(0, 2), extra=axes)
    b = render(m, d, c, 560, 520, groups=(0, 3), extra=axes)
    a = label(a, "Mesh hiển thị (group 2)")
    b = label(b, "Khối va chạm (group 3): MuJoCo\nchỉ dùng khối này để tính chạm")
    b = label(b, "x đỏ: pháp tuyến lòng bàn tay\ny xanh lá: phía ngón cái\nz xanh dương: dọc ngón", (10, 440), 15,
              bold=False)
    save(hstack([a, b]), "r_hand.png")


# =========================================================================== 3. object model
def fig_object():
    ev = ev_of("mug") if os.path.exists(os.path.join(GO, "results_mug", "template_used.json")) else None
    if ev is None:
        import shutil
        os.makedirs(os.path.join(GO, "results_mug"), exist_ok=True)
        shutil.copy(os.path.join(GO, "grasp_default.json"), os.path.join(GO, "results_mug", "template_used.json"))
        tj = json.load(open(os.path.join(GO, "results_mug", "template_used.json")))
        tj["object"] = "mug"
        json.dump(tj, open(os.path.join(GO, "results_mug", "template_used.json"), "w"), indent=2)
        ev = ev_of("mug")
    m, d, I = pose(ev, np.eye(3), [0.5, 0.5, 0.8], np.zeros(6))
    xo = d.xpos[I["obj"]].copy()
    c = cam(xo + [0, 0, 0.06], 0.32, 135, -25)
    a = render(m, d, c, 480, 440, groups=(0, 2))
    # convex parts: each its own colour
    rng = np.random.default_rng(3)
    old = m.geom_rgba.copy()
    for g in I["obj_geoms"]:
        m.geom_rgba[g] = np.r_[rng.uniform(0.25, 0.95, 3), 1.0]
    b = render(m, d, c, 480, 440, groups=(0, 3))
    m.geom_rgba[:] = old
    a = label(a, "model.obj (hiển thị)")
    b = label(b, f"{len(I['obj_geoms'])} mảnh lồi (CoACD)\n= hình MuJoCo dùng để tính chạm")
    # SDF slice through the middle (vertical plane through the handle)
    f = ev.field
    V = np.vstack(scene.object_vertices(ev.m, mujoco.MjData(ev.m), ev.I))
    lo, hi = V.min(0) - 0.02, V.max(0) + 0.02
    xs = np.linspace(lo[0], hi[0], 220)
    zs = np.linspace(lo[2], hi[2], 220)
    X, Z = np.meshgrid(xs, zs)
    yc = 0.5 * (V[:, 1].min() + V[:, 1].max())
    P = np.stack([X.ravel(), np.full(X.size, yc), Z.ravel()], 1)
    with torch.no_grad():
        sd, _ = f.query(torch.tensor(P))
    S = sd.numpy().reshape(X.shape) * 1000
    fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=100)
    im = ax.contourf(X * 1000, Z * 1000, S, levels=np.linspace(-20, 30, 26), cmap="RdBu_r", extend="both")
    ax.contour(X * 1000, Z * 1000, S, levels=[0], colors="k", linewidths=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title("SDF: khoảng cách tới bề mặt\n(âm = trong vật, đường đen = bề mặt)", fontsize=10)
    fig.colorbar(im, ax=ax, label="mm", shrink=0.8)
    fig.tight_layout()
    tmp = os.path.join(OUT, "_sdf.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    cimg = Image.open(tmp).convert("RGB")
    cimg = cimg.resize((int(cimg.size[0] * 440 / cimg.size[1]), 440))
    os.remove(tmp)
    save(hstack([a, b, cimg]), "r_object.png")


# =========================================================================== 4. scene + allowed directions
def fig_scene():
    ev = ev_of("cup_small")
    p = json.load(open(os.path.join(GO, "results_cup_small", "plans.json")))[0]["plan"]
    R, G = np.asarray(p["R"]), np.asarray(p["pos"])
    _, P_, Ip, _ = scene.plan_points(p)
    m, d, I = pose(ev, R, P_, p["u_pre"])
    xo = d.xpos[I["obj"]].copy()

    def marks(scn):
        add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [scene.PLACE_TOL, 0.0012, 0], xo * [1, 1, 0] + [0, 0, 0.001],
                 (0.95, 0.6, 0.1, 0.7))
        add_arrow(scn, xo * [1, 1, 0] + [0.04, 0, 0.012], xo * [1, 1, 0] + [scene.PLACE_DX - 0.025, 0, 0.012],
                  (0.85, 0.2, 0.1, 1), 0.006)
    a = render(m, d, cam([0.1, 0.0, 0.11], 0.82, 115, -22), 760, 470, groups=(0, 2), extra=marks)
    a = label(a, "A: chỗ vật đứng  →  B (đĩa xanh lá) = A + 20 cm theo +x\ntay ở tư thế chuẩn bị, trước khi đi vào")
    # top view of the allowed approach directions
    fig, ax = plt.subplots(figsize=(4.7, 4.7), dpi=100, subplot_kw=dict(projection="polar"))
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.bar(0, 1, width=np.radians(208), color="#3ea65a", alpha=0.35)
    ax.bar(np.pi, 1, width=np.radians(152), color="#d0453a", alpha=0.3)
    for v in dg.approach_dirs():
        if abs(v[2]) > 0.99:
            continue
        ax.plot([0, math.atan2(v[1], v[0])], [0, math.cos(math.asin(v[2]))], color="#2b7a43", lw=1.2)
    ax.set_yticklabels([])
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["phải (+x, phía B)", "sau (+y)", "trái", "trước (−y)"], fontsize=9)
    ax.set_title("Hướng tay được đi vào (nhìn từ trên)\nxanh: được · đỏ: cấm (từ trái)\n+ thẳng từ trên xuống",
                 fontsize=9.5)
    fig.tight_layout()
    tmp = os.path.join(OUT, "_dirs.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    b = Image.open(tmp).convert("RGB")
    b = b.resize((int(b.size[0] * 470 / b.size[1]), 470))
    os.remove(tmp)
    save(hstack([a, b]), "r_scene.png")


FIGS = {"hand": fig_hand, "object": fig_object, "scene": fig_scene}  # more added below



# =========================================================================== 10. contact search GIF
VI_F = {"thumb": "ngón cái", "index": "ngón trỏ", "middle": "ngón giữa", "ring": "ngón áp út", "pinky": "ngón út",
        "palm": "lòng bàn tay"}


def reason_vi(r):
    for k, v in (("open pinch hand is inside", "tay mở đã cắm vào vật"),
                 ("thumb cannot be placed opposite", "ngón cái không đặt đối diện được\n(nó sẽ cắm vào vật)"),
                 ("palm does not touch", "lòng bàn tay không chạm vật"),
                 ("table rule", "ngón đi sát bàn hơn 6 mm"),
                 ("cannot even squeeze", "các điểm chạm không cân được lực bóp"),
                 ("no approach", "không có đường đưa tay vào"),
                 ("at least", "chạm ít hơn 3 ngón")):
        if k in r:
            return v
    if "never touches" in r:
        fs = r.split(": ")[-1].replace(" never touches", "").split(",")
        return " + ".join(VI_F.get(f, f) for f in fs) + " khép hết\nvẫn không chạm vật"
    return r


def pen_points(ev, R, pos, u, bodies, thr=-0.0015):
    """World points where the given hand bodies are inside the object (MuJoCo contacts, check model)."""
    _, dc, Ic = pose(ev, R, pos, u, model="c")
    out = []
    for i in range(dc.ncon):
        c = dc.contact[i]
        b1, b2 = ev.mc.geom_bodyid[c.geom1], ev.mc.geom_bodyid[c.geom2]
        if ((b1 in bodies and b2 == Ic["obj"]) or (b2 in bodies and b1 == Ic["obj"])) and c.dist < thr:
            out.append((c.pos.copy(), float(c.dist)))
    return out


def _cands(ev, kind, hs, n, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "wrap":
        cs, *_ = rdg.wrap_candidates(ev, ev.T, hs, 0, rng, n, set())
    else:
        cs, *_ = rdg.pinch_candidates(ev, hs, 0, rng, n, 2 if kind == "pinch3" else 1, set())
    return cs


def sweep_gif(obj, kind, hs, name, n_ok=3, n_bad=2, az=None, seed=0):
    ev = ev_of(obj)
    cs = _cands(ev, kind, hs, 120, seed)
    ok, bad, seen_r = [], [], set()
    for c in cs:
        res = ev.evaluate(c)
        p = next((x for x, _ in res if x is not None), None)
        if p is not None:
            if len(ok) < n_ok and p["thumb_opp_deg"] >= 150 and all(rdg.is_different(p, q) for q in ok):
                ok.append(p)
        else:
            r = res[0][1]
            key = reason_vi(r).split("\n")[0]
            visual = any(k in r for k in ("inside the object", "cannot be placed opposite", "never touches",
                                          "palm does not touch", "table rule"))
            if visual and len(bad) < n_bad and key not in seen_r:
                seen_r.add(key)
                bad.append((c, r))
        if len(ok) >= n_ok and len(bad) >= n_bad:
            break
    print(f"{name}: {len(ok)} ok, {len(bad)} rejected")
    seq = [("ok", p) for p in ok]
    if bad:                                   # rejected ones in between the good ones
        seq.insert(1, ("bad", bad[0]))
    if len(bad) > 1:
        seq.insert(3, ("bad", bad[1]))
    frames, keys = [], []
    W, H = 600, 450
    xo, Ro = ev.xo, ev.Ro
    fb = scene.finger_body_ids(ev.mc)
    base = mujoco.mj_name2id(ev.mc, mujoco.mjtObj.mjOBJ_BODY, "h_thumb_proximal_base")
    look = xo + Ro @ np.array([0, 0, ev.geo["zmin"] + 0.5 * ev.geo["H"]])

    def shot(R, pos, u, dots, head, sub, sub_col=(30, 30, 30)):
        m, d, I = pose(ev, R, pos, u)

        def extra(scn):
            for pw, col in dots:
                add_dot(scn, pw, col, 0.0055)
                if col[0] > 0.9 and col[1] < 0.2:          # penetration: a big translucent halo, visible outside the link
                    add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], pw, (1.0, 0.1, 0.05, 0.35))
        a = az if az is not None else math.degrees(math.atan2(-R[1, 0], -R[0, 0])) + 75
        im = render(m, d, cam(look, 0.36, a, -22), W, H, groups=(0, 2), extra=extra, obj_alpha=0.45, I=I)
        im = label(im, head, (10, 8), 19)
        return label(im, sub, (10, H - 30 - 25 * sub.count("\n")), 17, color=sub_col)

    for k, (typ, item) in enumerate(seq, 1):
        if typ == "bad":
            c, r = item
            R, pos, u = np.asarray(c["R"]), np.asarray(c["pos"]), np.asarray(c["u"], float)
            head = f"Tư thế #{k}: {'nhón 3 ngón' if kind == 'pinch3' else 'nắm'} — kiểm tra trong MuJoCo"
            RED_ = (0.95, 0.1, 0.05, 1)
            if "cannot be placed opposite" in r:
                # the thumb is turned in (yaw) to stand opposite the fingers: at every angle tried it goes into the object
                for yv in np.linspace(0.0, 1.3, 12):
                    frames.append(shot(R, pos, [0, 0, 0, 0, 0, yv], [], head,
                                       f"xoay ngón cái vào để đối diện các ngón… ({yv:.2f} rad)"))
                for yt in (1.3, 1.0, 0.7, 0.4):
                    uu = [0, 0, 0, 0, 0, yt]
                    pts = pen_points(ev, R, pos, uu, fb["thumb"] | {base})
                    depth = -min([dd for _, dd in pts] + [0.0])
                    frames += [shot(R, pos, uu, [(q, RED_) for q, _ in pts], head,
                                    f"thử góc xoay {yt:.1f} rad: ngón cái LÚN {depth * 1000:.1f} mm vào vật (chấm đỏ)",
                                    (200, 30, 20))] * 6
                img = shot(R, pos, [0, 0, 0, 0, 0, 1.3], [(q, RED_) for q, _ in pen_points(ev, R, pos, [0, 0, 0, 0, 0, 1.3],
                                                                                           fb["thumb"] | {base})], head,
                           "LOẠI: ở cả 4 góc thử, ngón cái đều lún vào vật\n→ không đặt được ngón cái đối diện", (200, 30, 20))
            elif "inside the object" in r:
                pts = pen_points(ev, R, pos, u, ev.Ic["hand_bodies"])
                depth = -min([dd for _, dd in pts] + [0.0])
                frames += [shot(R, pos, u, [], head, "đặt tay (đang mở) vào tư thế này…")] * 6
                img = shot(R, pos, u, [(q, RED_) for q, _ in pts], head,
                           f"LOẠI: tay còn đang mở đã lún {depth * 1000:.1f} mm vào vật\n(chấm đỏ: chỗ lún)", (200, 30, 20))
            elif "palm does not touch" in r:
                _, dc_, Ic_ = pose(ev, R, pos, [0, 0, 0, 0, 0, u[5]], model="c")
                dpalm = dg._dists(ev.mc, dc_, Ic_, {ev.palm_body})[0]
                img = shot(R, pos, u, [], head, f"LOẠI (kiểu nắm): lòng bàn tay cách vật {min(dpalm, 0.012) * 1000:.1f}"
                           f"{'+' if dpalm >= 0.012 else ''} mm\n(nắm cần lòng bàn tay áp sát vật: ≤ 3,0 mm)", (200, 30, 20))
            else:                              # a finger closes all the way without touching / comes near the table
                f = (r.split(": ")[-1].replace(" never touches", "").split(",")[0] if "never touches" in r else "index")
                j = dg.ACT_OF.get(f, 0)
                for v in np.linspace(u[j], scene.U_HI[j], 14):
                    uu = u.copy()
                    uu[j] = v
                    _, dc_, Ic_ = pose(ev, R, pos, uu, model="c")
                    do, de, _ = dg._dists(ev.mc, dc_, Ic_, fb.get(f, set()))
                    txt = (f"{VI_F.get(f, f)} khép dần — cách vật {'> 12' if do >= 0.012 else f'{do * 1000:.1f}'} mm"
                           if "never touches" in r else
                           f"{VI_F.get(f, f)} khép dần — cách BÀN {'> 12' if de >= 0.012 else f'{de * 1000:.1f}'} mm")
                    frames.append(shot(R, pos, uu, [], head, txt))
                img = shot(R, pos, uu, [], head, "LOẠI: " + reason_vi(r), (200, 30, 20))
            frames += [img] * 16
            keys.append(img)
            continue
        p = item
        R, pos = np.asarray(p["R"]), np.asarray(p["pos"])
        u = np.asarray(p["u_pre"], float).copy()
        uc = np.asarray(p["u_contact"], float)
        dots = []
        head = f"Tư thế #{k}: {'nhón 3 ngón' if p['mode'] == 'pinch' else 'nắm'} — kiểm tra trong MuJoCo"
        planned = {c["finger"]: c for c in p["contacts_planned"]}
        if "palm" in planned:
            c = planned["palm"]
            dots.append((xo + Ro @ np.asarray(c["p_obj"]), CYAN))
            frames += [shot(R, pos, u, dots, head, "lòng bàn tay áp vào vật (≤ 3 mm): điểm chạm 1")] * 6
        order = [f for f in ("thumb", "index", "middle", "ring", "pinky") if f in planned]
        for f in order:
            j = dg.ACT_OF[f] if not (f == "thumb" and p["thumb_close"] == "yaw") else 5
            u0 = u[j]
            for sg in 1 - (1 - np.linspace(0, 1, 16)) ** 2.5:      # more frames close to the touch
                u[j] = u0 + sg * (uc[j] - u0)
                _, dc_, Ic_ = pose(ev, R, pos, u, model="c")
                bodies = fb[f] | ({base} if f == "thumb" else set())
                dist = dg._dists(ev.mc, dc_, Ic_, bodies)[0]
                txt = f"{VI_F[f]} khép dần — MuJoCo đo: còn {max(dist, 0) * 1000:4.1f} mm" if dist < 0.012 else \
                    f"{VI_F[f]} khép dần — còn > 12 mm (ngoài tầm đo)"
                frames.append(shot(R, pos, u, dots, head, txt))
            c = planned[f]
            m, d, I = pose(ev, R, pos, u)
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "h_" + c["link"])
            dots += [(xo + Ro @ np.asarray(c["p_obj"]), CYAN),
                     (d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(c["p_link"]), YELLOW)]
            frames += [shot(R, pos, u, dots, head, f"{VI_F[f]} CHẠM (≤ 0,5 mm) → lưu điểm chạm", (20, 120, 40))] * 5
        img = shot(R, pos, u, dots, head, f"ĐẠT: {len(order)} ngón{' + lòng bàn tay' if 'palm' in planned else ''} chạm vật;"
                   f"\nngón cái ép ngược phía các ngón kia ({p['thumb_opp_deg']:.0f}°, cần ≥ 150°)", (20, 120, 40))
        frames += [img] * 16
        keys.append(img)
    frames[0].save(os.path.join(OUT, name + ".gif"), save_all=True, append_images=frames[1:], duration=90, loop=0,
                   optimize=True)
    print("wrote", name + ".gif", len(frames), "frames")
    small = [k.resize((W // 2, H // 2)) for k in keys]
    rows = [hstack(small[i:i + 3]) for i in range(0, len(small), 3)]
    save(vstack(rows), name + "_strip.png")


def fig_sweep():
    sweep_gif("cup_small", "pinch3", [0.5], "r_sweep_pinch")
    sweep_gif("cup_small", "wrap", [0.6], "r_sweep_wrap", n_ok=2, n_bad=2)


FIGS["sweep"] = fig_sweep


# =========================================================================== 5. hand measurement
def _hand_pts(hand, u):
    F = torch.float64
    Rb, xb = hand.fk(torch.zeros(len(u), 3, dtype=F), torch.eye(3, dtype=F).expand(len(u), 3, 3),
                     torch.tensor(np.asarray(u), dtype=F))
    return (xb[:, hand.pt_body] + (Rb[:, hand.pt_body] @ hand.pt_local[None, :, :, None])[..., 0]).numpy()


def fig_measure():
    ev = ev_of("cup_small")
    hand = ev.hand
    fm = dg.finger_point_masks(hand)
    pb = mujoco.mj_name2id(hand.m, mujoco.mjtObj.mjOBJ_BODY, "hand_base_link")
    P, N = hand.body_pts[pb].numpy(), hand.body_nrm[pb].numpy()
    palm_x = P[N[:, 0] > 0.8][:, 0].max()
    R = dg.hand_frame_at(0.0, 0.0, 90.0)          # palm facing down, fingers horizontal
    pos = np.array([0.0, 0.0, 0.25])
    ims = []
    for D, cz, txt, col in ((0.030, 0.11, "Ø30 mm: ngón vòng qua tâm trụ\n→ kéo vật vào lòng bàn tay: NẮM CHẮC", (20, 120, 40)),
                            (0.060, 0.13, "Ø60 mm: ngón chỉ chạm ngang tâm\n→ còn nắm được, kém chắc hơn", (160, 110, 0)),
                            (0.090, 0.08, "Ø90 mm: ngón cái xoay vào là cắm\nvào vật → KHÔNG nắm được", (200, 30, 20))):
        r = D / 2
        cx = palm_x + r
        u = np.zeros(6)
        u[5] = 1.3
        for f, j in (("index", 0), ("middle", 1), ("ring", 2), ("pinky", 3), ("thumb", 4)):
            vals = np.linspace(0, scene.U_HI[j], 80)
            U = np.repeat(u[None], len(vals), 0)
            U[:, j] = vals
            Pp = _hand_pts(hand, U)[:, fm[f].numpy()]
            sd = np.hypot(Pp[..., 0] - cx, Pp[..., 2] - cz) - r
            hit = np.where(sd.min(1) < 0)[0]
            u[j] = vals[hit[0]] if len(hit) and hit[0] > 0 else (0.0 if len(hit) else scene.U_HI[j])
        m, d, I = pose(ev, R, pos, u, hide_obj=True)
        c_w = pos + R @ np.array([cx, 0.0, cz])
        ax_w = R[:, 1]

        def extra(scn, c_w=c_w, ax_w=ax_w, r=r):
            mat = np.column_stack([np.cross(ax_w, [0, 0, 1.0]) / np.linalg.norm(np.cross(ax_w, [0, 0, 1.0])),
                                   [0, 0, 1.0], ax_w])
            add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0.03, 0], c_w, (0.95, 0.55, 0.2, 0.6), mat)
        im = render(m, d, cam(c_w + [0, 0, 0.02], 0.34, math.degrees(math.atan2(ax_w[1], ax_w[0])) + 180 + 20, -8),
                    420, 380, groups=(0, 2), extra=extra)
        ims.append(label(im, txt, (8, 8), 15, color=col))
    save(hstack(ims), "r_measure.png")


# =========================================================================== 8. wrist pose grid
def fig_grid():
    ev = ev_of("cup_small")
    L = rdg.wrap_grid(ev.T, [0.5])
    R, t, yaw, meta = dg.sample_wrist_poses(ev.field, ev.geo, ev.xo, ev.Ro, thetas=np.arange(-180, 180, 30.0),
                                            hs=L["hs"], standoffs=(0.0,), tilts=L["tilts"], rolls=(0.0,), yaws=(1.3,),
                                            offsets=[(0.0, -0.03)], anchor="ray")
    okw = dg.wrist_ok(R)
    pc = t + np.einsum("nij,j->ni", R, dg.PALM_C)
    m, d, I = pose(ev, np.eye(3), [0.6, 0.6, 0.9], np.zeros(6))

    def extra(scn):
        for k in range(len(t)):
            col = (0.15, 0.7, 0.25, 1) if okw[k] else (0.85, 0.15, 0.1, 1)
            add_dot(scn, pc[k], col, 0.004)
            add_arrow(scn, pc[k] - R[k][:, 0] * 0.045, pc[k] - R[k][:, 0] * 0.008, col, 0.0025)
    xo = ev.xo + ev.Ro @ np.array([0, 0, ev.geo["zmin"] + 0.5 * ev.geo["H"]])
    a = render(m, d, cam(xo, 0.42, 120, -35), 620, 470, groups=(0, 2), extra=extra, obj_alpha=0.6, I=I)
    a = label(a, f"Lưới tư thế cổ tay quanh cup_small ở h = 0,5: mỗi mũi tên = lòng bàn tay\n"
                 f"hướng vào vật (nghiêng 0°/30°/60°/90°). Xanh: hợp luật tay phải ({okw.sum()}),\n"
                 f"đỏ: tay đi từ bên trái (−x) → bỏ ({(~okw).sum()})", (8, 8), 15)
    # one full hand of the grid, for scale
    k = int(np.where(okw)[0][len(np.where(okw)[0]) // 2])
    m, d, I = pose(ev, R[k], t[k], [0, 0, 0, 0, 0, 1.3])
    b = render(m, d, cam(xo, 0.42, 120, -35), 420, 470, groups=(0, 2), obj_alpha=0.6, I=I)
    b = label(b, "Một tư thế trong lưới:\ntay mở, lòng bàn tay sát vật", (8, 8), 15)
    save(hstack([a, b]), "r_grid.png")


# =========================================================================== 9. pre-screen
def fig_prescreen():
    ev = ev_of("cup_small")
    L = rdg.wrap_grid(ev.T, [0.5])
    R, t, yaw, meta = dg.sample_wrist_poses(ev.field, ev.geo, ev.xo, ev.Ro, thetas=L["thetas"], hs=L["hs"],
                                            standoffs=L["standoffs"], tilts=L["tilts"], rolls=L["rolls"],
                                            yaws=L["yaws"], offsets=L["offsets"], anchor="ray")
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, t, yaw)
    good = np.where((pre["open_clear"] > 0.002) & (pre["env_clear"] > 0.01) & pre["reach"]["thumb"] & pre["reach"]["index"])[0]
    # a hopeless pose for the picture: the same hand pushed 25 mm into the object along the palm normal
    R = np.concatenate([R, R[good[:1]]])
    t = np.concatenate([t, t[good[:1]] + R[good[0]][:, 0] * 0.025])
    badi = [len(t) - 1]
    F = torch.float64
    fig = plt.figure(figsize=(11, 4.6), dpi=100)
    for n, (k, title) in enumerate(((good[0], "ĐẠT lọc nhanh: tay mở không cắm vào vật,\nngón khép hết thì với tới vật"),
                                    (badi[0], "LOẠI ngay: tay mở đã cắm sâu vào vật\n(điểm đỏ = SDF < 0, trong vật)"))):
        Rb, xb = ev.hand.fk(torch.tensor(t[k:k + 1], dtype=F), torch.tensor(R[k:k + 1], dtype=F),
                            torch.tensor([[0, 0, 0, 0, 0, 0.0]], dtype=F))
        Pw = (xb[:, ev.hand.pt_body] + (Rb[:, ev.hand.pt_body] @ ev.hand.pt_local[None, :, :, None])[..., 0])[0]
        with torch.no_grad():
            sd, _ = ev.field.query((Pw - torch.tensor(ev.xo)) @ torch.tensor(ev.Ro))
        sd = sd.numpy() * 1000
        Pw = Pw.numpy() * 1000
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        colr = np.where(sd < 0, "#d0453a", np.where(sd < 5, "#f2a541", "#9aa3ad"))
        ax.scatter(Pw[:, 0], Pw[:, 1], Pw[:, 2], c=colr, s=4)
        th = np.linspace(0, 2 * np.pi, 40)
        for z in np.linspace(0, 100, 6):
            ax.plot(30 * np.cos(th), 30 * np.sin(th), z, color="#555555", lw=0.8)
        for a_ in np.linspace(0, 2 * np.pi, 9):
            ax.plot([30 * np.cos(a_)] * 2, [30 * np.sin(a_)] * 2, [0, 100], color="#555555", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_box_aspect((1, 1, 1))
        lim = np.r_[Pw, [[0, 0, 50]]]
        cmid = 0.5 * (lim.min(0) + lim.max(0))
        r_ = 0.5 * np.ptp(lim, axis=0).max()
        ax.set_xlim(cmid[0] - r_, cmid[0] + r_)
        ax.set_ylim(cmid[1] - r_, cmid[1] + r_)
        ax.set_zlim(cmid[2] - r_, cmid[2] + r_)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    fig.text(0.5, 0.02, "Mỗi chấm là một điểm trên khối va chạm của tay; torch tính vị trí của hàng nghìn tư thế cùng lúc "
                        "và hỏi SDF khoảng cách. Đỏ: trong vật, cam: < 5 mm, xám: xa.", ha="center", fontsize=9)
    fig.savefig(os.path.join(OUT, "r_prescreen.png"), dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote r_prescreen.png")


# =========================================================================== 11. force: friction cones
def fig_force():
    ev = ev_of("cup_small")
    p = json.load(open(os.path.join(GO, "results_cup_small", "plans.json")))[0]["plan"]
    P = np.array([c["p_obj"] for c in p["contacts_planned"]])
    _, nn = ev.field.query(torch.tensor(P))
    n_out = (nn / nn.norm(dim=-1, keepdim=True)).numpy()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), dpi=100, gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    c = np.array(ev.geo["center"]) * 1000
    th = np.linspace(0, 2 * np.pi, 200)
    ax.fill(c[0] + 30 * np.cos(th), c[1] + 30 * np.sin(th), color="#e9ecf2", ec="#777777")
    mu = scene.mu_contact("thumb_distal") * 0.7
    cols = {"thumb": "#d0453a", "index": "#3f7bd4", "middle": "#3ea65a"}
    for k, cp in enumerate(p["contacts_planned"]):
        q = P[k, :2] * 1000
        ni = -n_out[k, :2] / (np.linalg.norm(n_out[k, :2]) + 1e-9)
        a = math.atan(mu)
        for sgn in (-1, 1):
            rot = np.array([[math.cos(sgn * a), -math.sin(sgn * a)], [math.sin(sgn * a), math.cos(sgn * a)]])
            e = rot @ ni
            ax.plot([q[0] - e[0] * 22, q[0]], [q[1] - e[1] * 22, q[1]], color=cols.get(cp["finger"], "k"), lw=1, ls="--")
        ax.fill([q[0], q[0] - (np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ ni)[0] * 22,
                 q[0] - (np.array([[math.cos(-a), -math.sin(-a)], [math.sin(-a), math.cos(-a)]]) @ ni)[0] * 22],
                [q[1], q[1] - (np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ ni)[1] * 22,
                 q[1] - (np.array([[math.cos(-a), -math.sin(-a)], [math.sin(-a), math.cos(-a)]]) @ ni)[1] * 22],
                color=cols.get(cp["finger"], "k"), alpha=0.18)
        ax.annotate("", q, q - ni * 16, arrowprops=dict(arrowstyle="-|>", color=cols.get(cp["finger"], "k"), lw=2.2))
        ax.plot(*q, "o", color=cols.get(cp["finger"], "k"), ms=7)
        short_vi = {"thumb": "cái", "index": "trỏ", "middle": "giữa"}.get(cp["finger"], cp["finger"])
        ax.text(*(q - ni * 27), f"{short_vi}\n{cp['N']:.1f} N", ha="center", va="center", fontsize=9,
                color=cols.get(cp["finger"], "k"))
    ax.set_aspect("equal")
    ax.set_xlim(c[0] - 62, c[0] + 62)
    ax.set_ylim(c[1] - 66, c[1] + 70)
    ax.set_title("Nhìn từ trên xuống, cup_small, nhón 3 ngón:\nmũi tên = lực ép của ngón, nêm = nón ma sát (μ = 0,63)",
                 fontsize=10, pad=14)
    ax.axis("off")
    ax2 = axs[1]
    ax2.set_xlim(-1.6, 1.6)
    ax2.set_ylim(-1.6, 2.5)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.add_patch(plt.Circle((0, 0), 0.32, fc="#e9ecf2", ec="#777777"))
    ax2.text(0, 0, "vật", ha="center", va="center", fontsize=9)
    for k in range(8):
        a = math.radians(-90 + 45 * k)
        ax2.annotate("", (1.25 * math.cos(a), 1.25 * math.sin(a)), (0.45 * math.cos(a), 0.45 * math.sin(a)),
                     arrowprops=dict(arrowstyle="-|>", color="#d0453a" if k == 0 else "#e0901a", lw=2))
        ax2.text(1.45 * math.cos(a), 1.45 * math.sin(a), f"{45 * k}°", ha="center", va="center", fontsize=8.5)
    ax2.text(0, 2.15, "Trọng lực nhìn từ bàn tay khi xoay 360° quanh cổ tay:\nbài toán lực đòi 1 bộ lực bóp CỐ ĐỊNH giữ được\n"
                      "vật ở cả 8 hướng (+ nhấc, mang, × 1,5 an toàn)", ha="center", va="center", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "r_force.png"), dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote r_force.png")


# =========================================================================== 12. approach
def fig_approach():
    ev = ev_of("cup_small")
    p = json.load(open(os.path.join(GO, "results_cup_small", "plans.json")))[0]["plan"]
    R, P_, Ip, G = scene.plan_points(p)
    m, d, I = pose(ev, R, G, p["u_pre"])

    def extra(scn):
        for v in dg.approach_dirs():
            add_line(scn, Ip, Ip + v * scene.PRE2, (0.45, 0.45, 0.45, 0.8), 1.5)
        add_arrow(scn, P_, Ip, (0.15, 0.7, 0.25, 1), 0.004)
        add_arrow(scn, Ip, G, (0.9, 0.5, 0.05, 1), 0.004)
        add_dot(scn, P_, (0.15, 0.7, 0.25, 1), 0.006)
    c = cam(Ip + [0.0, 0.0, 0.01], 0.55, 60, -20)
    a = render(m, d, c, 760, 500, groups=(0, 2), extra=extra, obj_alpha=0.7, I=I)
    a = label(a, "Xám: các hướng xuất phát đã thử (bên phải / trước / sau / trên).\n"
                 "Xanh lá: đoạn đi tự do 10 cm.   Cam: 3 cm cuối đẩy thẳng vào chỗ cầm.\n"
                 f"Được chọn: '{p['approach']['insert_name']}', tay cách vật ≥ {p['approach']['mj_clear_obj'] * 1000:.0f} mm, "
                 f"cách bàn ≥ {min(30, p['approach']['mj_clear_env'] * 1000):.0f} mm (MuJoCo kiểm tra lại)", (8, 8), 15)
    save(a, "r_approach.png")


# =========================================================================== 13 / B. task GIFs
def task_gif(obj, k=0, name=None):
    ev = ev_of(obj)
    e = json.load(open(os.path.join(GO, f"results_{obj}", "plans.json")))[k]
    p, s_ = e["plan"], e["summary"]
    name = name or f"r_task_{obj}"
    path = os.path.join(OUT, name + ".gif")
    rdg.render_plan(ev, p, path, f"{obj} {p['grasp_type']} {s_['rate'] * 9:.0f}/9", (90, 255, 90))
    im = Image.open(path)
    keys = []
    for fr in (18, 48, 75, 105, 140, 190):
        im.seek(min(fr, im.n_frames - 1))
        keys.append(im.convert("RGB").copy().resize((280, 200)))
    save(vstack([hstack(keys[:3]), hstack(keys[3:])]), name + "_strip.png")
    os.replace(path.replace(".gif", "_contacts.png"), os.path.join(OUT, name + "_contacts.png"))
    print("wrote", name + ".gif")


def fig_tasks():
    task_gif("cup_small")
    task_gif("rubik")
    task_gif("cup_small_tall")


FIGS.update(measure=fig_measure, grid=fig_grid, prescreen=fig_prescreen, force=fig_force, approach=fig_approach,
            tasks=fig_tasks)


# =========================================================================== B2. sideways grasps
def fig_horizontal():
    ims = []
    # (a) cup_small: sideways pinch with the thumb up -> the hand goes through the table
    ev = ev_of("cup_small")
    R, t, u_open, meta = dg.sample_pinch_axis(ev.hand.m, ev.axes, 2, zfracs=(0.5,), phis=(-10.0, 0.0, 10.0))
    sel = np.where((np.abs(R[:, 2, 0]) < 0.25) & (np.abs(R[:, 2, 2]) < 0.35) & dg.wrist_ok(R) & (R[:, 2, 1] > 0.8))[0]
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R[sel], t[sel], u_open[sel, 5], u_open=u_open[sel],
                       u_closed=u_open[sel])
    k = sel[int(np.argmin(pre["env_clear"]))]
    m, d, I = pose(ev, R[k], t[k], u_open[k])
    tab = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    old = m.geom_rgba[tab].copy()
    m.geom_rgba[tab][3] = 0.35
    look = ev.xo + [0, 0, 0.04]
    im = render(m, d, cam(look, 0.42, 200, -8), 420, 400, groups=(0, 2))
    m.geom_rgba[tab] = old
    ims.append(label(im, f"cup_small, nhón ngang, ngón cái ở trên:\ntay ngập {-pre['env_clear'].min() * 1000:.0f} mm "
                         f"dưới mặt bàn → LOẠI", (8, 8), 15, color=(200, 30, 20)))
    # (b) cup_small_tall: a sideways pinch that passes every check, held only 5/9 in the 360 deg test
    hp = json.load(open(os.path.join(HERE, "data", "horiz_plans.json")))["cup_small_tall"]
    ev = ev_of("cup_small_tall")
    m, d, I = pose(ev, hp["R"], hp["pos"], hp["u_contact"])
    look = ev.xo + [0, 0, 0.07]
    im = render(m, d, cam(look, 0.45, 210, -10), 420, 400, groups=(0, 2), obj_alpha=0.75, I=I)
    ims.append(label(im, "cup_small_tall, nhón ngang ở giữa:\nqua mọi kiểm tra, nhưng xoay 360° chỉ\n"
                         "giữ 5/9 (trượt ~15 mm)", (8, 8), 15, color=(160, 110, 0)))
    # (c) what the planner chose for cup_small_tall
    p = json.load(open(os.path.join(GO, "results_cup_small_tall", "plans.json")))[0]["plan"]
    m, d, I = pose(ev, p["R"], p["pos"], p["u_contact"])
    im = render(m, d, cam(look, 0.45, 210, -10), 420, 400, groups=(0, 2), obj_alpha=0.75, I=I)
    ims.append(label(im, f"Planner chọn: nhón nghiêng {p['meta'].get('tilt', 0):.0f}° từ trên\nxuống ở h = "
                         f"{p['grasp_h']:.2f}: giữ 9/9", (8, 8), 15, color=(20, 120, 40)))
    save(hstack(ims), "r_horizontal.png")


FIGS["horizontal"] = fig_horizontal


# =========================================================================== 8 (v2). quick filter, shown in MuJoCo
def fig_prescreen2():
    ev = ev_of("cup_small")
    L = rdg.wrap_grid(ev.T, [0.5])
    R, t, yaw, meta = dg.sample_wrist_poses(ev.field, ev.geo, ev.xo, ev.Ro, thetas=L["thetas"], hs=L["hs"],
                                            standoffs=L["standoffs"], tilts=(30.0,), rolls=(0.0,), yaws=(1.3,),
                                            offsets=[(0.0, -0.03)], anchor="ray")
    pre = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, t, yaw)
    ok = np.where((pre["open_clear"] > 0.002) & (pre["env_clear"] > 0.012) & (pre["reach_depth"]["index"] < 0)
                  & (pre["reach_depth"]["thumb"] < 0) & dg.wrist_ok(R))[0]
    k = int(ok[len(ok) // 2])
    R0, t0 = R[k], t[k]
    x = R0[:, 0]
    cases = [("ĐẠT", R0, t0, "tay mở không chạm vật, cách bàn đủ xa;\nngón khép hết thì với tới vật", (20, 120, 40)),
             ("cắm vào vật", R0, t0 + x * 0.025, None, (200, 30, 20)),
             ("chạm bàn", R0, t0 - np.array([0, 0, 0.04]), None, (200, 30, 20)),
             ("không với tới", R0, t0 - x * 0.045, None, (200, 30, 20))]
    ims = []
    for name, Rk, tk, txt, col in cases:
        pr = dg.prescreen(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, Rk[None], tk[None], np.array([1.3]))
        if name == "cắm vào vật":
            txt = f"tay mở đã nằm trong vật\n{-pr['open_clear'][0] * 1000:.0f} mm (SDF âm)"
        elif name == "chạm bàn":
            txt = f"điểm thấp nhất của tay ở\n{pr['env_clear'][0] * 1000:.0f} mm so với mặt bàn (cần ≥ 6)"
        elif name == "không với tới":
            txt = f"khép hết ngón trỏ vẫn còn cách\nvật {pr['reach_depth']['index'][0] * 1000:.0f} mm"
        u = [1.47, 1.47, 1.47, 1.47, 0.6, 1.3] if name == "không với tới" else [0, 0, 0, 0, 0, 1.3]
        m, d, I = pose(ev, Rk, tk, u)
        tab = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        old = m.geom_rgba[tab].copy()
        if name == "chạm bàn":
            m.geom_rgba[tab][3] = 0.45
        look = ev.xo + [0, 0, 0.05]
        im = render(m, d, cam(look, 0.42, math.degrees(math.atan2(-x[1], -x[0])) + 70, -15), 360, 330, groups=(0, 2),
                    obj_alpha=0.55, I=I)
        m.geom_rgba[tab] = old
        im = label(im, name.upper(), (8, 8), 17, color=col)
        ims.append(label(im, txt, (8, 330 - 58), 13, color=(40, 40, 40), bold=False))
    save(hstack(ims), "r_prescreen2.png")


# =========================================================================== 11 (v2). approach: all tried paths + GIF
def fig_approach2():
    ev = ev_of("cup_small")
    p = json.load(open(os.path.join(GO, "results_cup_small", "plans.json")))[0]["plan"]
    R, P_, Ip, G = scene.plan_points(p)
    ins = np.asarray(p["insert"])
    allp = dg.plan_approach(ev.hand, ev.field, ev.xo, ev.Ro, ev.boxes, R, np.asarray(p["pos"]), np.asarray(p["u_pre"]),
                            None, more_inserts=True, obj_clear=-1.0, env_clear=-1.0)
    mine = [a for a in allp if a["insert_name"] == p["approach"]["insert_name"]]
    bad = [a for a in mine if a["clear_obj"] < 0.002 or a["clear_env"] < dg.TABLE_CLEAR]
    good = [a for a in mine if not (a["clear_obj"] < 0.002 or a["clear_env"] < dg.TABLE_CLEAR)]
    m, d, I = pose(ev, R, G, p["u_pre"])

    def extra(scn):
        for a in bad:
            add_line(scn, Ip, Ip + np.asarray(a["retreat"]) * scene.PRE2, (0.9, 0.15, 0.1, 1), 2.0)
        for a in good:
            add_line(scn, Ip, Ip + np.asarray(a["retreat"]) * scene.PRE2, (0.45, 0.45, 0.45, 1), 1.5)
        add_arrow(scn, P_, Ip, (0.15, 0.7, 0.25, 1), 0.004)
        add_arrow(scn, Ip, G, (0.9, 0.5, 0.05, 1), 0.004)
    c = cam(Ip + [0.0, 0.0, -0.01], 0.6, 60, -18)
    a = render(m, d, c, 760, 480, groups=(0, 2), extra=extra, obj_alpha=0.7, I=I)
    a = label(a, f"Hướng đẩy vào được chọn: '{p['approach']['insert_name']}'; với hướng này đã thử {len(mine)} "
                 f"hướng xuất phát.\nĐỏ: {len(bad)} đường quệt vào vật / sát bàn → bỏ.   Trắng: {len(good)} đường "
                 f"hợp lệ.\nXanh lá rồi cam: đường được chọn (thẳng nhất, khoảng hở rộng nhất)", (8, 8), 15)
    save(a, "r_approach2.png")
    # GIF: the hand travels the chosen path in its approach opening, MuJoCo clearance on the way
    fb_all = ev.Ic["hand_bodies"]
    pts = [P_ + s_ * (Ip - P_) for s_ in np.linspace(0, 1, 26)] + [Ip + s_ * (G - Ip) for s_ in np.linspace(0, 1, 12)]
    frames = []
    for k, q in enumerate(pts):
        _, dc_, Ic_ = pose(ev, R, q, p["u_pre"], model="c")
        do, de, _ = dg._dists(ev.mc, dc_, Ic_, fb_all)
        m, d, I = pose(ev, R, q, p["u_pre"])

        def ex(scn, q=q):
            add_line(scn, P_, Ip, (0.15, 0.7, 0.25, 1), 3)
            add_line(scn, Ip, G, (0.9, 0.5, 0.05, 1), 3)
        im = render(m, d, cam(0.5 * (Ip + G) + [0, 0, -0.02], 0.40, 60, -12), 600, 440, groups=(0, 2), extra=ex,
                    obj_alpha=0.7, I=I)
        stage = "đoạn tự do 10 cm" if k < 26 else "3 cm cuối: đẩy thẳng vào"
        im = label(im, f"Đi theo đường được chọn — {stage}", (8, 8), 17)
        im = label(im, f"MuJoCo đo: tay cách vật {'> 12' if do >= 0.012 else f'{do * 1000:.1f}'} mm · "
                       f"cách bàn {'> 12' if de >= 0.012 else f'{de * 1000:.1f}'} mm", (8, 440 - 32), 16)
        frames.append(im)
    frames += [frames[-1]] * 12
    frames[0].save(os.path.join(OUT, "r_approach.gif"), save_all=True, append_images=frames[1:], duration=100, loop=0,
                   optimize=True)
    print("wrote r_approach.gif")
    keys = [frames[i].resize((300, 220)) for i in (0, 13, 26, 37)]
    save(hstack(keys), "r_approach_strip.png")


FIGS.update(prescreen2=fig_prescreen2, approach2=fig_approach2)


# =========================================================================== 3. why not the OBJ itself as the collision shape
def fig_hull():
    from scipy.spatial import ConvexHull, Delaunay
    ev = ev_of("mug")
    parts = scene.object_vertices(ev.m, mujoco.MjData(ev.m), ev.I)
    V = np.vstack(parts)
    lo, hi = V.min(0) - 0.015, V.max(0) + 0.015
    yc = 0.5 * (V[:, 1].min() + V[:, 1].max())
    X, Z = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[2], hi[2], 300))
    P = np.stack([X.ravel(), np.full(X.size, yc), Z.ravel()], 1)
    occ = np.zeros(len(P), bool)
    for Pp in parts:                                   # inside one of the convex parts = what MuJoCo collides
        occ |= Delaunay(Pp).find_simplex(P) >= 0
    occ = occ.reshape(X.shape).astype(float)
    with torch.no_grad():
        sd, _ = ev.field.query(torch.tensor(P))
    S = sd.numpy().reshape(X.shape)
    h2 = ConvexHull(V[:, [0, 2]])
    hp = V[h2.vertices][:, [0, 2]] * 1000
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), dpi=100)
    titles = ("① 32 mảnh lồi (MuJoCo dùng để tính chạm):\nlòng cốc rỗng, quai có lỗ",
              "② Nếu đưa thẳng file OBJ vào MuJoCo:\nnó chỉ thấy BAO LỒI → lấp kín lòng cốc và quai",
              "③ SDF (chỉ dùng để lọc nhanh): cố ý lấp\nlòng cốc để không ngón nào lọt qua thành mỏng")
    for k, (ax, title) in enumerate(zip(axs, titles)):
        if k == 2:
            ax.contourf(X * 1000, Z * 1000, S, levels=[-1, 0], colors=["#e0901a"])
            ax.contour(X * 1000, Z * 1000, S, levels=[0], colors="k", linewidths=1.0)
        else:
            ax.contourf(X * 1000, Z * 1000, occ, levels=[0.5, 1.5], colors=["#c9563f"])
            ax.contour(X * 1000, Z * 1000, occ, levels=[0.5], colors="k", linewidths=1.0)
        if k == 1:
            ax.fill(hp[:, 0], hp[:, 1], color="#3f7bd4", alpha=0.35, ec="#1f4e8c", lw=2)
            ax.text(0.02, 0.02, "xanh: phần MuJoCo coi là đặc", transform=ax.transAxes, fontsize=9, color="#1f4e8c")
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Mặt cắt dọc của cốc mug qua quai", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "r_hull.png"), dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote r_hull.png")


FIGS["hull"] = fig_hull

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
