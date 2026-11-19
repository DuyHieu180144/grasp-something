"""Write a box-shaped object (e.g. a Rubik's cube) in the same layout as the other objects:
objects/<name>/model.obj (visual) + model_collision_0.obj (one convex part) + info.json.

    python make_box.py --name rubik --size 0.057 0.057 0.057 --mass 0.09
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def box_obj(sx, sy, sz):
    """Closed box, bottom face on z = 0, centred in x / y."""
    x, y = sx / 2, sy / 2
    v = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, sz), (x, -y, sz), (x, y, sz), (-x, y, sz)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    lines = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v] + [f"f {a+1} {b+1} {c+1}" for a, b, c in f]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rubik")
    ap.add_argument("--size", type=float, nargs=3, default=(0.057, 0.057, 0.057))
    ap.add_argument("--mass", type=float, default=0.09)
    ap.add_argument("--rgba", default="0.95 0.75 0.1 1")
    a = ap.parse_args()
    d = os.path.join(HERE, "objects", a.name)
    os.makedirs(d, exist_ok=True)
    txt = box_obj(*a.size)
    for fn in ("model.obj", "model_collision_0.obj"):
        with open(os.path.join(d, fn), "w") as f:
            f.write(txt)
    with open(os.path.join(d, "info.json"), "w") as f:
        json.dump(dict(mass=a.mass, rgba=[float(x) for x in a.rgba.split()], size=list(a.size), height=a.size[2]),
                  f, indent=1)
    cache = os.path.join(d, "sdf_cache.npz")
    if os.path.exists(cache):
        os.remove(cache)
    print("wrote", d)


if __name__ == "__main__":
    main()
