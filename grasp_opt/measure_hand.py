"""Measure the Inspire hand to set the wrap / pinch size thresholds (demo_grasp.WRAP_D_MIN,
WRAP_D_MAX, WRAP_L_MIN).

    python measure_hand.py

Wrap test: a cylinder (axis along the hand y axis = the row of fingers) pressed against the palm
plate, for several diameters D and positions along the fingers.  Each of index, middle and the
opposed thumb (yaw 1.3, closing by pitch) is closed alone until it touches (torch FK of the same
MuJoCo hand + the analytic cylinder).  Printed per D: the closing angle at contact and how far
past the cylinder centre the contact lies (+ = the finger reaches round the far side and pulls
the object into the palm; "inside" = the opposed thumb is already inside the cylinder: too big).
Finger widths / spacing give the length an object needs for index + middle side by side.
Pinch: the widest thumb-index tip gap with the pads still facing each other (-> PINCH_D_MAX) and
the squeeze force at the motor limit (-> PINCH_FORCE_MAX, the heaviest object a pinch may take).
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

import demo_grasp as dg
import scene

F64 = torch.float64


def main():
    hm = scene.hand_only_model()
    hand = dg.HullHand(hm, [dg.LINK[n] for n in dg.NAMES], pts_per_body=120)
    fm = dg.finger_point_masks(hand)
    pb = mujoco.mj_name2id(hm, mujoco.mjtObj.mjOBJ_BODY, "hand_base_link")
    P, N = hand.body_pts[pb].numpy(), hand.body_nrm[pb].numpy()
    palm_x = P[N[:, 0] > 0.8][:, 0].max()

    def pts(U):
        t = torch.zeros(len(U), 3, dtype=F64)
        R = torch.eye(3, dtype=F64).expand(len(U), 3, 3)
        Rb, xb = hand.fk(t, R, torch.tensor(U, dtype=F64))
        return (xb[:, hand.pt_body] + (Rb[:, hand.pt_body] @ hand.pt_local[None, :, :, None])[..., 0]).numpy()

    def sweep(f, j, base, D, cz):
        r = D / 2
        cx = palm_x + r
        vals = np.linspace(0, scene.U_HI[j], 150)
        U = np.repeat(base[None], len(vals), 0)
        U[:, j] = vals
        Pp = pts(U)[:, fm[f].numpy()]
        sd = np.hypot(Pp[..., 0] - cx, Pp[..., 2] - cz) - r
        for k in range(len(vals)):
            if sd[k].min() < 0:
                if k == 0:
                    return "inside", None
                return float(vals[k]), float(Pp[k][sd[k].argmin()][0] - cx)
        return None, None

    tests = (("index", 0, np.zeros(6)), ("middle", 1, np.zeros(6)), ("thumb", 4, np.array([0, 0, 0, 0, 0, 1.3])))
    print("WRAP: cylinder against the palm (axis = row of fingers), best position along the fingers")
    print("  D[mm]  index (angle, past centre)   middle                      thumb (opposed, pitch)")
    for D in (10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90):
        best = None
        for cz in np.arange(0.08, 0.15, 0.005):
            row = [sweep(f, j, b, D / 1000, cz) for f, j, b in tests]
            score = (sum(isinstance(u, float) for u, _ in row), sum((x or -1) > 0 for _, x in row))
            if best is None or score > best[0]:
                best = (score, row)

        def fmt(r):
            if r[0] is None:
                return "never touches"
            if r[0] == "inside":
                return "INSIDE when open"
            return f"u={r[0]:.2f}/{scene.U_HI[0]:.2f} {r[1] * 1000:+4.0f} mm"
        print(f"  {D:4d}   " + "   ".join(f"{fmt(r):26s}" for r in best[1]))

    t = torch.zeros(1, 3, dtype=F64)
    Rb, xb = hand.fk(t, torch.eye(3, dtype=F64)[None], torch.zeros(1, 6, dtype=F64))
    Pw = (xb[:, hand.pt_body] + (Rb[:, hand.pt_body] @ hand.pt_local[None, :, :, None])[..., 0])[0].numpy()
    print("\nFINGERS (open hand, hand frame y = across the row of fingers)")
    ys = {}
    for f in ("index", "middle", "ring", "pinky"):
        b = mujoco.mj_name2id(hm, mujoco.mjtObj.mjOBJ_BODY, f + "_proximal")
        a0, a1 = hand.body_slice[b]
        ys[f] = (Pw[a0:a1, 1].min(), Pw[a0:a1, 1].max())
        print(f"  {f:6s} y {ys[f][0] * 1000:6.1f} .. {ys[f][1] * 1000:6.1f} mm  (width {np.ptp(Pw[a0:a1, 1]) * 1000:4.1f} mm)")
    print(f"  index + middle side by side: {(ys['index'][1] - ys['middle'][0]) * 1000:.0f} mm   "
          f"all four: {(ys['index'][1] - ys['pinky'][0]) * 1000:.0f} mm")
    # PINCH: thumb tip vs index tip.  Opposed shape = the two pads face each other (pad normals
    # >= 150 deg apart, each facing the other tip within 45 deg).  Squeeze force at the 0.8 N m
    # limit = torque / lever, lever = tip motion along the squeeze line per rad of the motor.
    names = [dg.LINK[n] for n in dg.NAMES]

    def pad_n(link):
        b, _, Nn = hand.pads[names.index(link)]
        n = Nn.numpy().mean(0)
        return b, n / np.linalg.norm(n)
    bt, nt_l = pad_n("thumb_distal")
    bi, ni_l = pad_n("index_intermediate")
    d = mujoco.MjData(hm)

    def tips(u):
        for nme, v in scene.mimic_full(u).items():
            d.qpos[hm.jnt_qposadr[hm.joint(nme).id]] = v
        mujoco.mj_forward(hm, d)
        g = lambda b: d.xpos[mujoco.mj_name2id(hm, mujoco.mjtObj.mjOBJ_BODY, b)].copy()  # noqa: E731
        return g("thumb_tip"), g("index_tip"), d.xmat[bt].reshape(3, 3) @ nt_l, d.xmat[bi].reshape(3, 3) @ ni_l
    rows = []
    for yv in (0.9, 1.1, 1.3):
        for pp in (0.0, 0.15, 0.3, 0.45):
            for ii in np.linspace(0, 1.3, 27):
                u = np.array([ii, 0, 0, 0, pp, yv])
                tt, ti, nt, ni = tips(u)
                gap = np.linalg.norm(ti - tt)
                sq = (ti - tt) / gap
                if np.degrees(np.arccos(np.clip(nt @ ni, -1, 1))) < 150 or min(sq @ nt, -(sq @ ni)) < 0.7:
                    continue
                e = 1e-4
                ui, ut = u.copy(), u.copy()
                ui[0] += e
                ut[4] += e
                li = abs((tips(ui)[1] - ti) @ sq) / e
                lt = abs((tips(ut)[0] - tt) @ sq) / e
                rows.append((gap, min(0.8 / li, 0.8 / lt)))
    Rw = np.array(rows)
    print(f"\nPINCH (thumb tip vs index tip, pads facing each other): {len(Rw)} shapes, tips {Rw[:, 0].min() * 1000:.0f}"
          f"..{Rw[:, 0].max() * 1000:.0f} mm apart -> objects up to ~{(Rw[:, 0].max() - 0.006) * 1000:.0f} mm wide")
    print(f"  squeeze at 0.8 N m: median {np.median(Rw[:, 1]):.1f} N (limited by the thumb)  ->  force estimate of the heaviest pinch "
          f"2 x mu {scene.MU_FINGER * 0.7:.2f} x F / (g x {dg.SQUEEZE_SAFETY:.0f}) = "
          f"{2 * scene.MU_FINGER * 0.7 * np.median(Rw[:, 1]) / (9.81 * dg.SQUEEZE_SAFETY):.3f} kg")
    print(f"\ncurrent thresholds (demo_grasp): wrap {dg.WRAP_D_MIN * 1000:.0f}-{dg.WRAP_D_MAX * 1000:.0f} mm across, "
          f">= {dg.WRAP_L_MIN * 1000:.0f} mm along the fingers' row; pinch <= {dg.PINCH_D_MAX * 1000:.0f} mm wide, "
          f"squeeze {dg.PINCH_FORCE_MAX:.1f} N -> <= {dg.pinch_mass_max():.3f} kg")


if __name__ == "__main__":
    main()
