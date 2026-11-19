"""Add any mesh (.obj) as a graspable object, ready for run_demo_grasp.py --object <name>.

    python add_object.py path/to/thing.obj --name thing [--mass 0.15] [--units auto|m|cm|mm]
                         [--up z|y] [--scale 1.0] [--rgba "0.8 0.3 0.3 1"] [--max-parts 16]
    python run_demo_grasp.py --object thing
    python add_object.py --name thing --rotate y 90    # re-pose an existing object (also: --rotate --y --90)

What it does
  1. reads the .obj (vertices + faces; polygons are triangulated, texture / normal indices ignored)
  2. units: "auto" assumes millimetres if the object is larger than 1.5 (a 1.5 m object would not
     fit the hand anyway), else metres; --up y converts a Y-up mesh (Blender / most scanners
     export Y-up) to Z-up; --scale multiplies on top
  3. puts the object on the table: bottom at z = 0, centred in x / y
  4. collision: convex decomposition with CoACD (MuJoCo collides convex parts only; one convex hull
     would fill every handle / waist / opening).  A mesh made of several separate pieces is first
     merged into ONE solid (CoACD manifold preprocessing).  The parts are all glued to one MuJoCo
     body: physically it is one rigid object, the parts are only its collision shapes.
  5. mass: --mass, else volume (of the convex parts) x density (--density, default 500 kg/m^3)
  6. resting pose: the object is dropped on a table in MuJoCo (same contact settings as the grasp
     scene).  If it falls / rolls, it is turned to the pose where it came to rest, else onto the
     nearest hull face it can stand on; that pose is checked again and saved as the default
     (info.json "rotation").  --rotate AXIS DEG turns it from that default (repeatable) and is
     checked the same way: the saved pose always stands still, bottom on the table, not in it.
  7. writes objects/<name>/: model.obj (visual), model_collision_<i>.obj, info.json
The grasp rules come from grasp_default.json; copy it to objects/<name>/grasp.json to change them
for this object only (e.g. allowed contact heights, wrist angles).
"""
import argparse
import json
import math
import os

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))


def read_obj(path):
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(V) + i)
                for k in range(1, len(idx) - 1):          # fan triangulation
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, dtype=np.float64), np.array(F, dtype=np.int64)


def write_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def count_shells(V, F, tol=1e-6):
    """Number of separate connected pieces of a triangle mesh (vertices closer than tol welded)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_inverse=True)
    Fw = inv.ravel()[F]
    n = int(Fw.max()) + 1
    rows = np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]]
    cols = np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]]
    nc, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return int(len(np.unique(lab[Fw[:, 0]])))


def hull_volume(V):
    from scipy.spatial import ConvexHull
    try:
        return ConvexHull(V).volume
    except Exception:
        return 0.0


# ----------------------------------------------------------------------------- resting pose
# Same contact settings as scene.build(): the drop test must agree with the grasp simulation.
DT = 0.002
SETTLE_T = 2.0         # s of simulated drop
STABLE_DEG = 3.0       # the object may turn at most this much while settling
STABLE_MM = 5.0        # ... and slide / roll at most this far
MAX_PEN_MM = 1.0       # deepest allowed penetration into the table at rest


def rot_axis(axis, deg):
    """Rotation matrix about the world axis 'x' / 'y' / 'z' (right hand rule, degrees)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def rot_between(a, b):
    """Smallest rotation turning unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        p = p - (p @ a) * a
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)               # 180 deg about p
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def angle_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def placement_shift(parts):
    """Translation putting the collision parts on the table: bottom at z = 0, xy box centred."""
    P = np.vstack(parts)
    lo, hi = P.min(0), P.max(0)
    return -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


def drop_test(parts, mass):
    """Put the convex parts (already in their table pose, bottom at z = 0) 1 mm above a table and
    let them settle SETTLE_T s.  Returns dict(R = final body rotation, turn_deg, move_mm,
    pen_mm = deepest table penetration at the end, stable)."""
    import mujoco
    spec = mujoco.MjSpec()
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    t = spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 0.02], pos=[0, 0, -0.02])
    t.friction = [0.5, 0.01, 0.001]
    b = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.001])
    b.add_freejoint()
    for i, pv in enumerate(parts):
        hull = ConvexHull(pv)
        me = spec.add_mesh(name=f"c{i}")
        me.uservert = np.asarray(pv, dtype=np.float64).ravel().tolist()
        me.userface = hull.simplices.ravel().tolist()
        g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"c{i}")
        g.condim = 4
        g.friction = [0.7, 0.02, 0.001]
        g.solref = [0.004, 1.0]
        g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    m = spec.compile()
    s = mass / m.body_mass[1]
    m.body_mass[1] *= s
    m.body_inertia[1] *= s
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    d.qpos[:7] = [0, 0, 0.001, 1, 0, 0, 0]
    for _ in range(int(SETTLE_T / DT)):
        mujoco.mj_step(m, d)
    R = d.xmat[1].reshape(3, 3).copy()
    pen = max([0.0] + [-d.contact[k].dist for k in range(d.ncon)])
    res = dict(R=R, turn_deg=angle_deg(R), move_mm=float(np.linalg.norm(d.qpos[:2]) * 1000), pen_mm=pen * 1000,
               speed=float(np.linalg.norm(d.qvel[:6])), com=m.body_ipos[1].copy())
    res["stable"] = (res["turn_deg"] < STABLE_DEG and res["move_mm"] < STABLE_MM and res["pen_mm"] < MAX_PEN_MM
                     and res["speed"] < 0.05)
    return res


def posed(parts0, R):
    """Parts of the base mesh turned by R and put on the table; returns (parts, shift)."""
    parts = [np.asarray(pv) @ R.T for pv in parts0]
    sh = placement_shift(parts)
    return [pv + sh for pv in parts], sh


def face_poses(parts0, com0, R_ref):
    """Statically stable resting faces of the convex hull of the base parts (the centre of mass
    projects inside the face), as rotations, the ones closest to R_ref first."""
    P = np.vstack(parts0)
    hull = ConvexHull(P)
    seen, out = [], []
    down_ref = R_ref.T @ np.array([0, 0, -1.0])         # base-frame direction R_ref puts downwards
    for eq in hull.equations:
        n, off = eq[:3], eq[3]
        if any(np.dot(n, s_) > 0.999 for s_ in seen):
            continue
        seen.append(n)
        on = P[np.abs(P @ n + off) < 1e-4]               # vertices on this face plane
        if len(on) < 3:
            continue
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        q2 = np.c_[on @ e1, on @ e2]
        c2 = np.array([com0 @ e1, com0 @ e2])
        try:
            fh = ConvexHull(q2)
        except Exception:
            continue
        margin = -np.max(fh.equations[:, :2] @ c2 + fh.equations[:, 2])   # > 0: CoM inside
        if margin < 0.002:                                   # needs 2 mm of support around the CoM
            continue
        R = rot_between(R_ref @ n, np.array([0, 0, -1.0])) @ R_ref
        out.append((math.degrees(math.acos(np.clip(n @ down_ref, -1, 1))), margin, R))
    return [(a_, m_, R) for a_, m_, R in sorted(out, key=lambda x: x[0])]


def make_stable(parts0, mass, R_req):
    """Rotation of the base mesh that rests stably on the table, as close as possible to R_req.
    1. drop it as requested; 2. if it fell: take the pose where it came to rest and test that;
    3. else try the hull faces it can stand on, closest first.  Returns (R, how, test)."""
    parts, _ = posed(parts0, R_req)
    r = drop_test(parts, mass)
    print(f"   drop test as placed: turned {r['turn_deg']:.1f} deg, moved {r['move_mm']:.1f} mm, "
          f"in table {r['pen_mm']:.2f} mm -> {'STABLE' if r['stable'] else 'NOT STABLE (falls / rolls)'}")
    if r["stable"]:
        return R_req, "as placed", r
    R1 = r["R"] @ R_req
    r1 = drop_test(posed(parts0, R1)[0], mass)
    print(f"   pose where it came to rest ({angle_deg(R1 @ R_req.T):.0f} deg from the request): turned "
          f"{r1['turn_deg']:.1f} deg, moved {r1['move_mm']:.1f} mm -> {'STABLE' if r1['stable'] else 'not stable'}")
    if r1["stable"]:
        return R1, "settled where it fell", r1
    com0 = R_req.T @ (r["com"] - posed(parts0, R_req)[1])     # CoM in the base frame
    for k, (ang, margin, Rc) in enumerate(face_poses(parts0, com0, R_req)[:12]):
        rc = drop_test(posed(parts0, Rc)[0], mass)
        print(f"   resting face #{k}: {ang:.0f} deg from the request, CoM {margin * 1000:.0f} mm inside -> "
              f"turned {rc['turn_deg']:.1f} deg, moved {rc['move_mm']:.1f} mm -> {'STABLE' if rc['stable'] else 'not stable'}")
        if rc["stable"]:
            return Rc, f"turned onto a stable face ({ang:.0f} deg from the request)", rc
    print("   WARNING: no stable resting pose found; keeping the pose where it came to rest")
    return R1, "UNSTABLE (best effort)", r1


def _fix_argv(argv):
    """Accept '--rotate --y --90' as well as '--rotate y 90'."""
    out, k = [], 0
    while k < len(argv):
        out.append(argv[k])
        if argv[k] == "--rotate" and k + 2 < len(argv):
            out += [argv[k + 1].lstrip("-"), argv[k + 2].replace("--", "", 1) if argv[k + 2].startswith("--") else argv[k + 2]]
            k += 3
            continue
        k += 1
    return out


def main():
    import sys
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", nargs="?", help="omit to re-pose an object already in objects/<name>/ (with --rotate)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--mass", type=float, default=None, help="kg (default: volume x density)")
    ap.add_argument("--density", type=float, default=None, help="kg/m^3, only used without --mass (default 500)")
    ap.add_argument("--units", choices=["auto", "m", "cm", "mm"], default=None)
    ap.add_argument("--up", choices=["z", "y"], default=None)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--rgba", default=None)
    ap.add_argument("--max-parts", type=int, default=None, help="max convex parts (CoACD, default 16)")
    ap.add_argument("--threshold", type=float, default=None, help="CoACD concavity threshold (smaller = finer, default 0.05)")
    ap.add_argument("--rotate", nargs=2, action="append", metavar=("AXIS", "DEG"), default=[],
                    help="turn the object about the world axis x / y / z by DEG degrees, starting from its current "
                         "default pose; repeatable, applied in order.  The result is drop-tested and moved to the "
                         "nearest stable pose if it would fall")
    ap.add_argument("--reset-pose", action="store_true", help="start from the mesh as exported, not the saved pose")
    a = ap.parse_args(_fix_argv(sys.argv[1:]))

    d = os.path.join(HERE, "objects", a.name)
    old = {}
    if os.path.exists(os.path.join(d, "info.json")):
        with open(os.path.join(d, "info.json")) as f:
            old = json.load(f)
    if a.mesh is None:
        if not old.get("source"):
            raise SystemExit(f"objects/{a.name} not found (or has no source mesh): give the .obj path")
        # stored relative to this folder (portable repo); old files may hold an absolute path
        a.mesh = os.path.normpath(os.path.join(HERE, old["source"]))
    same_source = (old.get("source") is not None
                   and os.path.normpath(os.path.join(HERE, old["source"])) == os.path.abspath(a.mesh))
    prev = old.get("params", {}) if same_source else {}
    # parameters not given now: the ones used last time for this object, else the defaults
    defaults = dict(units="auto", up="z", scale=1.0, rgba="0.75 0.75 0.8 1", max_parts=16, threshold=0.05,
                    density=500.0, mass=None)
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, prev.get(k, v) if k != "mass" else (old.get("mass") if same_source and old.get("mass_given", True) else None))
    R0 = np.eye(3) if (a.reset_pose or not same_source) else np.array(old.get("rotation", np.eye(3).tolist()))
    R_req = R0
    for ax_, deg in a.rotate:
        if ax_ not in ("x", "y", "z"):
            raise SystemExit(f"--rotate: axis must be x, y or z (got {ax_})")
        R_req = rot_axis(ax_, float(deg)) @ R_req

    V, F = read_obj(a.mesh)
    if len(V) == 0 or len(F) == 0:
        raise SystemExit("no vertices / faces found in " + a.mesh)
    if a.up == "y":
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    ext = V.max(0) - V.min(0)
    unit = {"m": 1.0, "cm": 0.01, "mm": 0.001}.get(a.units)
    if unit is None:
        unit = 0.001 if ext.max() > 1.5 else 1.0
    V = V * unit * a.scale
    lo, hi = V.min(0), V.max(0)
    V = V - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])     # base frame (as exported)

    import coacd
    coacd.set_log_level("error")
    # one object = one solid: a mesh made of several separate shells (e.g. a body and a cap
    # exported as different pieces) is remeshed into ONE closed surface before the convex
    # decomposition (CoACD's manifold preprocessing: voxelise the union, extract its surface)
    n_shells = count_shells(V, F)
    if n_shells > 1:
        print(f"mesh has {n_shells} separate pieces -> merged into one solid before the convex decomposition")
    parts0 = [np.asarray(pv) for pv, _ in coacd.run_coacd(coacd.Mesh(V, F), threshold=a.threshold,
                                                          max_convex_hull=a.max_parts,
                                                          preprocess_mode="on" if n_shells > 1 else "auto",
                                                          preprocess_resolution=80,
                                                          # at most 128 vertices per convex part (else the
                                                          # remeshed parts carry ~10k faces each)
                                                          decimate=True, max_ch_vertex=128)]
    vol = sum(hull_volume(pv) for pv in parts0)
    mass = a.mass if a.mass is not None else max(0.02, vol * a.density)

    print(f"resting pose ({len(parts0)} convex parts, {mass:.3f} kg"
          + (f", requested turn {', '.join(f'{x} {g}' for x, g in a.rotate)}" if a.rotate else "") + "):")
    R, how, test = make_stable(parts0, mass, R_req)
    parts, sh = posed(parts0, R)
    V = V @ R.T + sh
    ext = V.max(0) - V.min(0)
    print(f"   -> default pose: {how}")
    print(f"size {ext[0] * 1000:.0f} x {ext[1] * 1000:.0f} x {ext[2] * 1000:.0f} mm "
          f"(units {'mm' if unit == 0.001 else 'cm' if unit == 0.01 else 'm'}, up {a.up}, scale {a.scale})")
    if ext.max() > 0.25 or ext.min() < 0.01:
        print("WARNING: unusual size for the Inspire hand (about 10 cm per finger) - check --units / --scale")
    if ext[2] < 0.05 or max(ext[0], ext[1]) < 0.04:
        print(f"WARNING: the object is only {ext[2] * 1000:.0f} mm tall / {max(ext[0], ext[1]) * 1000:.0f} mm wide. "
              "The Inspire hand is about 8 cm wide with ~10 cm fingers: objects lower than ~5-6 cm on the table "
              "usually cannot be grasped without the fingers hitting the table (try --scale, or a bigger object)")

    os.makedirs(d, exist_ok=True)
    for fn in os.listdir(d):                                  # old parts / cache of a previous version
        if fn.startswith("model_collision_") or fn == "sdf_cache.npz":
            os.remove(os.path.join(d, fn))
    write_obj(os.path.join(d, "model.obj"), V, F)
    for i, pv in enumerate(parts):
        write_obj(os.path.join(d, f"model_collision_{i}.obj"), pv, ConvexHull(pv).simplices)
    with open(os.path.join(d, "info.json"), "w") as f:
        json.dump(dict(mass=mass, mass_given=a.mass is not None, rgba=[float(x) for x in a.rgba.split()],
                       size=ext.tolist(), height=float(ext[2]), source=os.path.relpath(os.path.abspath(a.mesh), HERE),
                       rotation=R.tolist(), pose=how,
                       drop_test=dict(turn_deg=test["turn_deg"], move_mm=test["move_mm"], pen_mm=test["pen_mm"],
                                      stable=bool(test["stable"])),
                       params=dict(units=a.units, up=a.up, scale=a.scale, rgba=a.rgba, max_parts=a.max_parts,
                                   threshold=a.threshold, density=a.density)), f, indent=1)
    print(f"{len(parts)} convex parts, mass {mass:.3f} kg" + ("" if a.mass is not None else
                                                             f" (estimated: {vol * 1e6:.0f} cm^3 x {a.density:.0f} kg/m^3)"))
    print(f"wrote {d}")
    print(f"run:  python run_demo_grasp.py --object {a.name}")


if __name__ == "__main__":
    main()
