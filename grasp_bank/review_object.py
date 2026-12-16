"""Analyse one object and draw review sheets (no grasp search yet).

    python grasp_bank/review_object.py beer_can
    python grasp_bank/review_object.py grasp_opt/objects/mug        # any folder with model.obj

Prints the mass properties, the symmetry found and the resting pose classes.  Saves to
bank/<name>/review/:
    poses.png        every resting pose class on the table
    wrist_rule.png   the natural-wrist rule (core/hand.py) on hand poses around the object, for the
                     most likely resting poses: palm facing the object from the side, turned about the
                     palm normal in 45 deg steps, plus a pinch from above with the thumb bent under
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import hand as H  # noqa: E402
from core import objects as ob  # noqa: E402
from core import render as rd  # noqa: E402

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank")


def pose_label(o, k):
    p = o.poses[k]
    lines = [f"tư thế {k}: xác suất {p['prob'] * 100:.1f}%",
             f"nghiêng {p['tilt_deg']:.0f}° mới đổ · trọng tâm cao {p['height'] * 1000:.0f} mm"]
    if p["free_axes"]:
        lines.append("lăn tự do quanh trục đối xứng")
    return lines


def verdict(c):
    if not bool(c["ok"]):
        why = []
        if c["bad_roll"]:
            why.append(f"lật ngược (roll {float(c['roll']):.0f}°)")
        if c["bad_palm"]:
            why.append("ngửa lòng bàn tay")
        if c["bad_forearm"]:
            why.append("khuỷu tay thấp hơn bàn tay")
        return ("LOẠI: " + ", ".join(why), rd.RED)
    if np.isnan(c["roll"]):
        return ("ngón chĩa thẳng đứng: để IK cánh tay quyết", rd.GREY)
    return (f"tự nhiên (roll {float(c['roll']):.0f}°)", rd.GREEN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--wrist-poses", type=int, default=2, help="resting poses shown in wrist_rule.png")
    a = ap.parse_args()
    o = ob.load(a.object)
    out = os.path.join(BANK, o.name, "review")
    os.makedirs(out, exist_ok=True)

    print(f"vật {o.name}: {o.mass:.3f} kg, trọng tâm {np.round(o.com * 1000, 1)} mm "
          f"(tính từ {'mesh kín' if o.mass_from == 'mesh' else 'bao lồi (mesh hở)'}), cỡ {o.size * 1000:.0f} mm")
    print("đối xứng:", "; ".join(o.symmetry.describe()))
    for k in range(len(o.poses)):
        print("  " + " · ".join(pose_label(o, k)) + f"  (hướng xuống bàn, hệ vật: {np.round(o.poses[k]['down'], 3)})")

    # resting poses
    sc = rd.Scene(o, with_hand=False)
    tiles = []
    for k in range(len(o.poses)):
        R, p = o.rest_pose(k)
        sc.set_object(R, p)
        img = sc.render(R @ o.com + p, dist=2.6 * o.size, az=135, el=-25)
        tiles.append(rd.caption(img, pose_label(o, k)))
    rd.sheet(tiles, min(4, len(tiles)), f"{o.name}: các tư thế nằm yên trên bàn (tự tìm)").save(os.path.join(out, "poses.png"))

    # wrist rule: hand from the robot side (world -x), palm towards the object
    sc = rd.Scene(o, with_hand=True)
    tiles = []
    u_side = np.array([0.15, 0.15, 0.15, 0.15, 0.1, 1.1])
    u_pinch = np.array([0.3, 0.3, 0.3, 0.3, 0.5, 1.2])
    for k in range(min(a.wrist_poses, len(o.poses))):
        R, p = o.rest_pose(k)
        up = R.T @ np.array([0.0, 0.0, 1.0])
        xo = R.T @ np.array([1.0, 0.0, 0.0])
        base = H.frame_from(xo, up)
        com_w = R @ o.com + p
        rel = o.hull_pts - o.com
        for ang in (0, 45, 90, 135, 180, -135, -90, -45):
            Rh = ob.rot(xo, math.radians(ang)) @ base
            c = o.com - xo * ((rel @ -xo).max() + 0.012)
            t = c - Rh @ H.PALM_C
            sc.set_object(R, p)
            sc.set_hand(R @ Rh, R @ t + p, u_side)
            img = sc.render(com_w, dist=0.5, az=250, el=-25)
            v = verdict(H.wrist_check(Rh, up))
            tiles.append(rd.caption(img, [f"tư thế {k} · cạnh, xoay {ang:+d}° quanh pháp tuyến lòng bàn tay", v]))
        # pinch from above, thumb bent down under the palm
        Rh = H.frame_from(-up, R.T @ np.array([0.0, 1.0, 0.0]))
        c = o.com + up * ((rel @ up).max() + 0.03)
        t = c - Rh @ H.PALM_C
        sc.set_object(R, p)
        sc.set_hand(R @ Rh, R @ t + p, u_pinch)
        img = sc.render(com_w + [0, 0, 0.05], dist=0.5, az=250, el=-25)
        v = verdict(H.wrist_check(Rh, up))
        tiles.append(rd.caption(img, [f"tư thế {k} · nhón từ trên, ngón cái co xuống dưới", v]))
    rd.sheet(tiles, 3, f"{o.name}: luật cổ tay (chỉ xét khung lòng bàn tay, không xét ngón cái)").save(
        os.path.join(out, "wrist_rule.png"))
    print("đã lưu", out)


if __name__ == "__main__":
    main()
