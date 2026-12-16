"""Add an object to the grasp bank: import its mesh, find its symmetry and the poses it can rest in
on a table, and save them as the object's POSE PRESET (poses.json), which every later step uses.

    python grasp_bank/add_object.py path/to/thing.obj --name thing [--mass 0.2] [--material wood]
                                    [--units auto|m|cm|mm] [--up z|y] [--scale 1.0] [--rgba "r g b a"]
    python grasp_bank/add_object.py grasp_opt/objects/mug --name mug --mass 0.35    # a folder: model.obj
                                                                                    # (+ model_collision_*.obj)
    python grasp_bank/add_object.py --name beer_can                                 # already added: redo the preset

What it does
  1. mesh: a .obj file (units: "auto" = millimetres if larger than 1.5, else metres; --up y turns a
     Y-up export Z-up) or a folder; the convex collision parts are kept if the folder has them,
     else made with CoACD (MuJoCo collides convex parts only).  Bottom at z = 0, centred in x / y.
  2. mass: --mass, else the one already in info.json, else volume x density (--density).
  3. symmetry (objects.detect_symmetry): rotations about the centre of mass that map the surface onto
     itself: "turns freely" (a can, a cup without handle) or k-fold (a cube: 4-fold about 3 axes).
  4. resting poses (objects.stable_poses): the object is dropped onto a table from 4000 directions
     and rolls over its convex hull until the centre of mass is above the face it rests on; faces
     related by a symmetry are ONE pose (a can: standing = either end, lying = any roll); poses that
     fall over when tipped by less than objects.MIN_TILT_DEG are dropped (unless the object can roll
     freely in them, like a lying can); at most MAX_POSES are kept, the most likely and stable first.
  5. writes objects/<name>/: model.obj, model_collision_*.obj, info.json, poses.json, poses.png.

poses.json can be edited by hand: "name" (shown everywhere), "use": false to leave a pose out of the
bank.  Pose ids stay the same.  Running this again overwrites it (keep a copy of your edits).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import objects as ob  # noqa: E402
from core import render as rd  # noqa: E402

MAX_POSES = 6


def read_obj(path):
    return ob.load_obj(path)


def write_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def decompose(V, F, max_parts):
    """Convex parts with CoACD; one convex hull if CoACD is not installed."""
    try:
        import coacd
    except ImportError:
        print("   (CoACD không có: dùng 1 bao lồi duy nhất cho va chạm)")
        h = ConvexHull(V)
        return [(V[h.vertices], None)]
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(V, F), threshold=0.05, max_convex_hull=max_parts, preprocess_mode="auto",
                            preprocess_resolution=80, decimate=True, max_ch_vertex=128)
    return [(np.asarray(v), np.asarray(f)) for v, f in parts]


def import_mesh(src, a, folder):
    """Write model.obj and the collision parts into `folder` (from a file or a folder)."""
    if os.path.isdir(src):
        V, F = read_obj(os.path.join(src, "model.obj"))
        part_files = sorted(glob.glob(os.path.join(src, "model_collision_*.obj")))
        parts = [read_obj(p) for p in part_files]
        for tex in ("texture.png", "model.mtl"):
            if os.path.exists(os.path.join(src, tex)):
                shutil.copy(os.path.join(src, tex), os.path.join(folder, tex))
    else:
        V, F = read_obj(src)
        parts = []
    if a.up == "y":
        tf = lambda X: np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1)  # noqa: E731
        V = tf(V)
        parts = [(tf(pv), pf) for pv, pf in parts]
    ext = np.ptp(V, axis=0).max()
    unit = {"m": 1.0, "cm": 0.01, "mm": 0.001}.get(a.units) or (0.001 if ext > 1.5 else 1.0)
    s = unit * a.scale
    V = V * s
    parts = [(pv * s, pf) for pv, pf in parts]
    if not parts:
        print(f"   tách khối lồi (CoACD, tối đa {a.max_parts} phần) ...")
        parts = decompose(V, F, a.max_parts)
    allp = np.vstack([pv for pv, _ in parts])
    lo, hi = allp.min(0), allp.max(0)
    shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    write_obj(os.path.join(folder, "model.obj"), V + shift, F)
    for old in glob.glob(os.path.join(folder, "model_collision_*.obj")):
        os.remove(old)
    for i, (pv, pf) in enumerate(parts):
        if pf is None:
            pf = ConvexHull(pv).simplices
        write_obj(os.path.join(folder, f"model_collision_{i}.obj"), pv + shift, pf)
    return len(parts), sum(ConvexHull(pv).volume for pv, _ in parts)


def auto_names(o, poses):
    """Generic names, relative to how the mesh file stands (its +z up, bottom on the table): "đứng"
    (as in the file), "úp ngược" (upside down), "nằm" (its z axis level), "nghiêng" (in between);
    numbered when several share a name, most likely first.  One pose made of several equivalent
    faces (a cube) is "mặt bất kỳ".  Rename them in poses.json."""
    base = []
    for p in poses:
        c = float(np.asarray(p["down"]) @ np.array([0.0, 0.0, 1.0]))
        if len(poses) == 1 and len(p["members"]) > 2 and not p["free_axes"]:
            base.append("mặt bất kỳ")
        else:
            base.append("đứng" if c < -0.9 else "úp ngược" if c > 0.9 else "nằm" if abs(c) < 0.35 else "nghiêng")
    out = []
    for k, b in enumerate(base):
        same = [i for i, x in enumerate(base) if x == b]
        out.append(b if len(same) == 1 else f"{b} {same.index(k) + 1}")
    return out


def make_preset(o, max_poses=MAX_POSES):
    """Pose preset from the analysis: the most likely x stable classes, at most max_poses."""
    def key(p):
        return p["prob"] * (1.0 if p["free_axes"] else min(1.0, p["tilt_deg"] / 30.0))
    keep = sorted(o.poses, key=key, reverse=True)[:max_poses]
    keep = sorted(keep, key=lambda p: -p["prob"])
    # of the symmetric copies of a pose (a can standing on either end) keep the one closest to the
    # file's upright as its representative: names then read "đứng" rather than "úp ngược"
    G = o.symmetry.discrete_group()
    for p in keep:
        imgs = [g @ p["down"] for g in G]
        p["down"] = min(imgs, key=lambda d: float(d[2]))
    names = auto_names(o, keep)
    poses = [dict(id=k, name=names[k], use=True, down=[round(float(x), 6) for x in p["down"]],
                  prob=round(float(p["prob"]), 4), tilt_deg=round(float(p["tilt_deg"]), 1),
                  com_height_mm=round(float(p["height"]) * 1000, 1), rolls_freely=bool(p["free_axes"]),
                  faces_merged=len(p["members"])) for k, p in enumerate(keep)]
    dropped = len(o.poses) - len(keep)
    return dict(symmetry=o.symmetry.describe(), n_found=len(o.poses), n_dropped_over_max=dropped,
                note="Sửa tay được: 'name' (tên hiển thị), 'use': false để bỏ tư thế khỏi ngân hàng. id giữ nguyên.",
                poses=poses)


def render(o, preset, path):
    sc = rd.Scene(o, with_hand=False)
    tiles = []
    for p in preset["poses"]:
        R = ob.rest_rotation(np.asarray(p["down"]))
        pw = np.array([0.0, 0.0, -(o.hull_pts @ R.T)[:, 2].min()])
        sc.set_object(R, pw)
        img = sc.render(R @ o.com + pw, dist=2.6 * o.size, az=135, el=-25)
        tiles.append(rd.caption(img, [
            (f"tư thế {p['id']}: {p['name']}" + ("" if p["use"] else "  (KHÔNG dùng)"), rd.WHITE if p["use"] else rd.GREY),
            f"xác suất {p['prob'] * 100:.1f}% · nghiêng {p['tilt_deg']:.0f}° mới đổ",
            "lăn tự do quanh trục đối xứng" if p["rolls_freely"] else f"gộp {p['faces_merged']} mặt tương đương"
            if p["faces_merged"] > 1 else "",
        ]))
    title = f"{o.name}: {len(preset['poses'])} tư thế nằm yên · đối xứng: {'; '.join(preset['symmetry'])}"
    rd.sheet(tiles, min(3, len(tiles)), title, size=20).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", help=".obj file or a folder with model.obj (omit: object already added)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--mass", type=float)
    ap.add_argument("--density", type=float, default=500.0)
    ap.add_argument("--material")
    ap.add_argument("--rgba")
    ap.add_argument("--units", choices=["auto", "m", "cm", "mm"], default="auto")
    ap.add_argument("--up", choices=["z", "y"], default="z")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-parts", type=int, default=16)
    ap.add_argument("--max-poses", type=int, default=MAX_POSES)
    a = ap.parse_args()
    folder = os.path.join(ob.OBJECTS_DIR, a.name)
    os.makedirs(folder, exist_ok=True)
    info_path = os.path.join(folder, "info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
    src_info = os.path.join(a.source, "info.json") if a.source and os.path.isdir(a.source) else None
    if src_info and os.path.exists(src_info):
        with open(src_info) as f:
            info = {**json.load(f), **info}
    print(f"== {a.name}")
    if a.source:
        n_parts, vol = import_mesh(a.source, a, folder)
        info["source"] = os.path.relpath(a.source, folder)
        print(f"   mesh: {n_parts} khối lồi va chạm, thể tích {vol * 1e6:.0f} cm³")
        if a.mass is None and "mass" not in info:
            info["mass"] = round(max(0.02, vol * a.density), 4)
            print(f"   khối lượng ước tính {info['mass']} kg (thể tích × {a.density:.0f} kg/m³; cho --mass nếu biết)")
    elif not os.path.exists(os.path.join(folder, "model.obj")):
        sys.exit(f"chưa có {folder}/model.obj: cho đường dẫn mesh / thư mục")
    if a.mass is not None:
        info["mass"] = a.mass
    if a.material:
        info["material"] = a.material
    if a.rgba:
        info["rgba"] = [float(x) for x in a.rgba.split()]
    info.setdefault("rgba", [0.8, 0.8, 0.85, 1.0])
    o = ob.load(folder, use_preset=False)
    preset = make_preset(o, a.max_poses)
    info["symmetry"] = preset["symmetry"]
    with open(info_path, "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    with open(os.path.join(folder, "poses.json"), "w") as f:
        json.dump(preset, f, indent=1, ensure_ascii=False)
    o = ob.load(folder)
    render(o, preset, os.path.join(folder, "poses.png"))
    print(f"   {o.mass:.3f} kg · đối xứng: {'; '.join(preset['symmetry'])}")
    print(f"   tư thế nằm yên: tìm thấy {preset['n_found']}"
          + (f", giữ {len(preset['poses'])} (tối đa {a.max_poses})" if preset["n_dropped_over_max"] else ""))
    for p in preset["poses"]:
        print(f"     {p['id']}: {p['name']:10s} xác suất {p['prob'] * 100:5.1f}% · nghiêng {p['tilt_deg']:4.0f}° mới đổ"
              + (" · lăn tự do" if p["rolls_freely"] else "") + (f" · gộp {p['faces_merged']} mặt" if p["faces_merged"] > 1 else ""))
    print(f"   đã lưu {folder}/poses.json (sửa tên / bỏ tư thế bằng tay được) và poses.png")


if __name__ == "__main__":
    main()
