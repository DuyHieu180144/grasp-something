"""Write a simple straight cylinder object (closed, no handle) in the same layout as the scanned
objects: objects/<name>/model.obj (visual) + model_collision_0.obj (one convex part) + info.json.

    python make_cylinder.py --name cup_small --diameter 0.06 --height 0.10 --mass 0.2
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def cylinder_obj(r, h, n=48):
    v, f = [], []
    for z in (0.0, h):
        for k in range(n):
            a = 2 * math.pi * k / n
            v.append((r * math.cos(a), r * math.sin(a), z))
    v += [(0.0, 0.0, 0.0), (0.0, 0.0, h)]
    cb, ct = 2 * n, 2 * n + 1
    for k in range(n):
        a, b = k, (k + 1) % n
        f += [(a, b, n + b), (a, n + b, n + a)]       # side
        f += [(cb, b, a), (ct, n + a, n + b)]         # bottom, top
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v] + [f"f {a+1} {b+1} {c+1}" for a, b, c in f]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cup_small")
    ap.add_argument("--diameter", type=float, default=0.06)
    ap.add_argument("--height", type=float, default=0.10)
    ap.add_argument("--mass", type=float, default=0.2)
    ap.add_argument("--rgba", default="0.85 0.85 0.9 1")
    a = ap.parse_args()
    d = os.path.join(HERE, "objects", a.name)
    os.makedirs(d, exist_ok=True)
    txt = cylinder_obj(a.diameter / 2, a.height)
    for fn in ("model.obj", "model_collision_0.obj"):
        with open(os.path.join(d, fn), "w") as f:
            f.write(txt)
    with open(os.path.join(d, "info.json"), "w") as f:
        json.dump(dict(mass=a.mass, rgba=[float(x) for x in a.rgba.split()], diameter=a.diameter, height=a.height), f, indent=1)
    cache = os.path.join(d, "sdf_cache.npz")
    if os.path.exists(cache):
        os.remove(cache)
    print("wrote", d)


if __name__ == "__main__":
    main()
