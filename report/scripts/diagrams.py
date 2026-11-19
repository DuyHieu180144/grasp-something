"""Block diagrams of the report (matplotlib, same look as the dex-retargeting report).

    python report/scripts/diagrams.py        # writes report/media/d_*.png
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media")
plt.rcParams["font.family"] = "DejaVu Sans"

GRAY, BLUE, ORANGE, GREEN, PURPLE, RED = "#8e8e8e", "#3f7bd4", "#e0901a", "#3ea65a", "#8a5cc2", "#d0453a"
INK = "#333333"


CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭"


def box(ax, x, y, w, h, text, color, fs=10.5, tc="white", bold=True, alpha=1.0):
    num = None
    if text and text[0] in CIRCLED:                 # section number -> badge on the box corner
        num, text = CIRCLED.index(text[0]) + 1, text[1:].strip()
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.12", fc=color, ec="none",
                                alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)
    if num is not None:
        ax.add_patch(plt.Circle((x + 0.05, y + h - 0.02), 0.2, fc="white", ec=color, lw=2, zorder=5))
        ax.text(x + 0.05, y + h - 0.02, str(num), ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=color, zorder=6)


def arrow(ax, p, q, color=INK, lw=2.0, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=15, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def path_arrow(ax, pts, color=INK, lw=2.0, ls="-"):
    """Polyline with an arrow head on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round")
    ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def note(ax, x, y, text, fs=9.5, color="#444444", ha="center", style="normal"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, linespacing=1.25, style=style)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------- 1. overall flowchart
def flowchart():
    fig, ax = plt.subplots(figsize=(15.2, 9.9))
    ax.set_xlim(-0.05, 15.1)
    ax.set_ylim(0, 9.9)
    ax.axis("off")
    W, H = 2.75, 1.0
    note(ax, 0.2, 9.5, "ĐẦU VÀO", fs=12, color=GRAY, ha="left")
    ins = [(0.2, "② Mô hình tay\nInspire (URDF)", "lớp hiển thị (visual)\nlớp va chạm (collision)"),
           (3.25, "③ Mô hình vật\n(file OBJ)", "mảnh lồi, khối lượng, tư thế đứng,\nSDF (bảng khoảng cách tới bề mặt)"),
           (6.3, "④ Cảnh + luật", "ma sát chung cho mọi vật: 0,7\n(đầu ngón cao su 0,9);\nbàn tay luôn cách mặt bàn ≥ 6 mm")]
    for x, t, o in ins:
        box(ax, x, 8.2, W, H, t, GRAY)
        note(ax, x + W / 2, 7.65, o, fs=8.8)
    note(ax, 9.75, 9.5, "QUYẾT ĐỊNH TRƯỚC KHI TÌM", fs=12, color=PURPLE, ha="left")
    box(ax, 9.75, 8.2, 3.2, H, "⑤ Chọn kiểu cầm:\nnắm hay nhón", PURPLE)
    note(ax, 11.35, 7.6, "vật rộng 20–75 mm: nắm được\nrộng ≤ 100 mm: nhón được\nvừa cả hai: ≤ 0,4 kg nhón, nặng hơn nắm",
         fs=8.8)
    arrow(ax, (9.05, 8.7), (9.75, 8.7))
    # search loop
    ax.add_patch(FancyBboxPatch((0.05, 2.95), 14.6, 3.85, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc="#fff6e8", ec=ORANGE, lw=2, ls="--"))
    note(ax, 1.65, 6.55, "VÒNG TÌM — mỗi lượt thử 3 tư thế tay", fs=12, color=ORANGE, ha="left")
    loop = [(0.3, "⑥ Chọn độ cao cầm", "giữa vật trước,\nhỏng thì nới lên / xuống"),
            (2.7, "⑦ Sinh tư thế tay", "vài nghìn tư thế quanh vật;\nbỏ tư thế tay phải\nkhông làm được"),
            (5.1, "⑧ Loại nhanh\n(torch + SDF)", "bỏ tư thế cắm vào vật,\nchạm bàn, ngón không với tới"),
            (7.5, "⑨ Kiểm tra trong\nMuJoCo (hình học)", "khép từng ngón → ĐIỂM CHẠM;\nngón cái có ép ngược\nphía các ngón kia không"),
            (9.9, "⑩ Tính lực bóp\n(tối ưu tuyến tính)", "lực bóp mỗi ngón để vật\nkhông trượt ở mọi hướng\nkhi xoay"),
            (12.3, "⑪ Tìm đường\ntiếp cận", "đường đưa tay vào không\nquệt vật, cách bàn ≥ 6 mm")]
    for x, t, o in loop:
        box(ax, x, 4.95, 2.15, 1.05, t, ORANGE, fs=10)
        note(ax, x + 1.07, 4.35, o, fs=8.6)
    for a_, b_ in ((2.45, 2.7), (4.85, 5.1), (7.25, 7.5), (9.65, 9.9), (12.05, 12.3)):
        arrow(ax, (a_, 5.47), (b_, 5.47))
    path_arrow(ax, [(12.95, 8.7), (13.5, 8.7), (13.5, 7.1), (1.4, 7.1), (1.4, 6.02)])
    for x, _, _ in ins:
        arrow(ax, (x + W / 2, 7.15), (x + W / 2, 6.85), color=GRAY, lw=1.4)
    # verification and result
    note(ax, 0.2, 2.35, "KIỂM CHỨNG VÀ KẾT QUẢ", fs=12, color=GREEN, ha="left")
    box(ax, 9.3, 0.8, 2.9, 1.15, "⑫ Mô phỏng vật lý\n9 lần mỗi tư thế", GREEN)
    note(ax, 10.75, 0.3, "1 lần chuẩn + 8 lần có nhiễu (vật lệch vị trí,\nlệch góc, trơn hơn, nặng hơn)", fs=8.6)
    box(ax, 5.75, 0.8, 2.75, 1.15, "⑬ Chấm điểm:\nthành công\n≥ 8/9 lần?", GREEN, fs=10)
    box(ax, 0.3, 0.8, 4.9, 1.15, "KẾT QUẢ: 3 tư thế tay tốt nhất\nplans.json · GIF\nxem lại trong MuJoCo viewer",
        "#2b7a43", fs=10)
    path_arrow(ax, [(14.45, 5.47), (14.8, 5.47), (14.8, 1.37), (12.22, 1.37)])
    arrow(ax, (9.3, 1.37), (8.5, 1.37))
    arrow(ax, (5.75, 1.37), (5.2, 1.37))
    note(ax, 5.47, 1.65, "đạt", fs=9.5, color=GREEN)
    path_arrow(ax, [(7.1, 1.95), (7.1, 3.25), (0.17, 3.25), (0.17, 5.3), (0.3, 5.3)], color=RED, ls="--")
    note(ax, 3.7, 3.55, "chưa đạt: thử lượt sau; hỏng 2 lượt liền → nới độ cao; hết độ cao → đổi kiểu cầm",
         fs=9.5, color=RED)
    note(ax, 7.5, 9.85, "Số trong vòng tròn = số mục ở Phần A", fs=9.5, color="#666666", style="italic")
    save(fig, "d_flowchart.png")


# --------------------------------------------------------------------------- 5. grasp kind decision
def decision():
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    box(ax, 0.2, 2.0, 2.3, 1.0, "So bề rộng vật\nvới tay", GRAY)
    box(ax, 3.2, 3.4, 2.6, 0.95, "rộng > 100 mm:\nkhông kiểu nào vừa", PURPLE, fs=9.5)
    box(ax, 3.2, 2.0, 2.6, 0.95, "rộng 20–75 mm:\ncả hai đều vừa", PURPLE, fs=9.5)
    box(ax, 3.2, 0.6, 2.6, 0.95, "rộng < 20 mm hoặc\n75–100 mm: chỉ nhón vừa", PURPLE, fs=9.5)
    for y in (3.87, 2.47, 1.07):
        arrow(ax, (2.5, 2.5), (3.2, y))
    box(ax, 6.5, 2.0, 2.0, 0.95, "nặng\n≤ 0,4 kg ?", PURPLE, fs=10)
    arrow(ax, (5.8, 2.47), (6.5, 2.47))
    box(ax, 9.3, 3.25, 2.5, 1.25, "NẮM\nlòng bàn tay +\ncái + trỏ + giữa", GREEN, fs=9.5)
    box(ax, 9.3, 0.6, 2.5, 0.95, "NHÓN 3 NGÓN\ncái ↔ trỏ + giữa", BLUE, fs=9.5)
    arrow(ax, (5.8, 3.87), (9.3, 3.87))
    arrow(ax, (5.8, 1.07), (9.3, 1.07))
    arrow(ax, (8.5, 2.6), (9.3, 3.55))
    arrow(ax, (8.5, 2.35), (9.3, 1.3))
    note(ax, 8.9, 3.25, "không", fs=9)
    note(ax, 8.9, 1.75, "có", fs=9)
    note(ax, 6.0, 4.75, "Ép bằng tay:  --hold → NẮM     --pinch → NHÓN", fs=10.5, color=RED)
    note(ax, 10.55, 0.2, "nhón 2 ngón: chỉ khi vật quá nhỏ cho 3 ngón,\nhoặc mọi cách 3 ngón đều hỏng", fs=9,
         color="#555555")
    note(ax, 7.5, 4.1, "vẫn thử nắm", fs=9, color="#555555")
    save(fig, "d_decision.png")


# --------------------------------------------------------------------------- 7. height bands
def bands():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.3, 4.4)
    ax.axis("off")
    # cup side view
    x0, w, H = 0.9, 1.6, 3.6
    ax.add_patch(plt.Rectangle((x0, 0.2), w, H, fc="#e9ecf2", ec="#888888", lw=1.5))
    ax.plot([0.3, 3.1], [0.2, 0.2], color="#9b6b43", lw=4)
    cols = ["#3ea65a", "#9ccc65", "#ffca28", "#ff9800", "#e64a19"]
    for k in range(5):
        for s in ((-1, 1) if k else (1,)):
            hc = 0.5 + s * 0.1 * k
            ax.add_patch(plt.Rectangle((x0, 0.2 + (hc - 0.05) * H), w, 0.1 * H, fc=cols[k], ec="white", alpha=0.85))
        ax.text(x0 + w + 0.12, 0.2 + (0.5 + 0.1 * k) * H, f"mức {k}", va="center", fontsize=9, color="#444444")
    ax.text(x0 + w / 2, 0.2 + 0.5 * H, "giữa\nh = 0,5", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
    ax.text(x0 + w / 2, -0.12, "vật (nhìn ngang)", ha="center", fontsize=9, color="#555555")
    # schedule
    steps = [("mức 0: giữa vật", "lượt 1: 3 tư thế", "lượt 2: 3 tư thế"), ("mức 1: h 0,4 / 0,6", "lượt 1", "lượt 2"),
             ("mức 2: h 0,3 / 0,7", "…", "…")]
    y = 3.6
    for k, (b, r1, r2) in enumerate(steps):
        box(ax, 4.0, y - 0.35, 2.1, 0.7, b, cols[k] if k < 2 else "#ffb300", fs=9.5)
        box(ax, 6.5, y - 0.35, 1.7, 0.7, r1, ORANGE, fs=9.5)
        box(ax, 8.5, y - 0.35, 1.7, 0.7, r2, ORANGE, fs=9.5)
        arrow(ax, (6.1, y), (6.5, y))
        arrow(ax, (8.2, y), (8.5, y), color=RED)
        if k < 2:
            arrow(ax, (9.35, y - 0.35), (5.05, y - 0.85), color=RED, rad=-0.1, ls="--")
        y -= 1.2
    note(ax, 8.2, 4.25, "đạt → dừng, thêm 2 tư thế tay cùng chỗ", fs=9.5, color=GREEN)
    note(ax, 7.4, 0.15, "hỏng 2 lượt liền → nới thêm một mức (lên và xuống);  hết mức → đổi kiểu cầm", fs=9.5,
         color=RED)
    save(fig, "d_bands.png")


# --------------------------------------------------------------------------- 10. MuJoCo as a geometry calculator
def two_uses():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.2), 5.7, 4.2, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#fff6e8",
                                ec=ORANGE, lw=2))
    ax.add_patch(FancyBboxPatch((6.2, 0.2), 5.7, 4.2, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#eef8f0",
                                ec=GREEN, lw=2))
    note(ax, 2.95, 4.05, "MỤC 9: MuJoCo làm MÁY TÍNH HÌNH HỌC", fs=11.5, color=ORANGE)
    note(ax, 9.05, 4.05, "MỤC 12: MuJoCo làm MÁY MÔ PHỎNG VẬT LÝ", fs=11.5, color=GREEN)
    left = ["tự đặt góc từng khớp + tư thế cổ tay", "mj_forward: chỉ tính vị trí + dò va chạm",
            "KHÔNG có lực, trọng lực, thời gian", "khối tay báo khoảng cách tới vật ≤ 12 mm",
            "→ đọc lại: khoảng cách, điểm gần nhất"]
    right = ["đặt mục tiêu cho motor + cổ tay", "mj_step: 2 ms / bước, ~4 500 bước",
             "có lực, ma sát, trọng lực, quán tính", "vật trượt / rơi / bị đẩy thật",
             "→ đọc lại: thành công?, trượt, điểm chạm thật"]
    for k, (a, b) in enumerate(zip(left, right)):
        note(ax, 0.45, 3.35 - 0.62 * k, "• " + a, fs=10.5, ha="left", color=INK)
        note(ax, 6.55, 3.35 - 0.62 * k, "• " + b, fs=10.5, ha="left", color=INK)
    save(fig, "d_two_uses.png")


# --------------------------------------------------------------------------- 13. task timeline
def timeline():
    import numpy as np
    phases = [("settle", 0.1, "chuẩn bị"), ("approach", 0.5, "tiếp cận"), ("insert", 0.3, "đưa vào"),
              ("thumb", 0.3, "ngón cái"), ("close", 0.5, "khép"), ("squeeze", 0.3, "bóp"), ("lift", 1.0, "nhấc 20 cm"),
              ("rotate", 2.5, "xoay 360°"), ("carry", 0.8, "mang sang B"), ("lower", 1.0, "hạ xuống"),
              ("open", 0.4, "mở tay"), ("retreat", 0.6, "rút tay"), ("final", 0.6, "kiểm tra")]
    cols = [GRAY, BLUE, BLUE, ORANGE, ORANGE, ORANGE, GREEN, RED, GREEN, GREEN, BLUE, BLUE, GRAY]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    t = 0.0
    for (n, d, vi), c in zip(phases, cols):
        ax.barh(0, d, left=t, color=c, edgecolor="white", height=0.6)
        ax.text(t + d / 2, 0, vi, ha="center", va="center", color="white", fontsize=8.5 if d > 0.35 else 7,
                fontweight="bold", rotation=0 if d > 0.35 else 90)
        t += d
    for x, lab, y in ((2.0, "đo: đẩy vật khi khép,\nđiểm chạm thật", 0.85), (4.2, "đo: trượt khi xoay", 0.85),
                      (6.3, "đo: trượt sau khi mang", 1.1), (8.85, "đo: vị trí,\nđộ nghiêng ở B", 0.85)):
        ax.annotate(lab, (x, 0.3), (x, y), ha="center", fontsize=8.5, color="#444444",
                    arrowprops=dict(arrowstyle="-", color="#999999"))
    ax.set_xlim(0, t)
    ax.set_ylim(-0.5, 1.45)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, t + 0.01, 1.0))
    ax.set_xlabel("thời gian mô phỏng [s]")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    save(fig, "d_timeline.png")



# --------------------------------------------------------------------------- 1. funnel (cup_small run)
def funnel():
    stages = [("tư thế cổ tay\ntrong lưới", 2412, "1,8 s", GRAY), ("qua lọc nhanh\n(torch + SDF)", 240, "", ORANGE),
              ("kế hoạch hợp lệ\n(MuJoCo kiểm tra 240)", 120, "21,6 s", ORANGE),
              ("đem mô phỏng\n(× 9 lần = 36 lần)", 4, "1,9 s", GREEN), ("kết quả:\ntư thế tay", 3, "", "#2b7a43")]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    import math as _m
    for k, (name, n, t, c) in enumerate(stages):
        h = 0.5 + 1.9 * _m.log10(n + 1) / _m.log10(2413)
        x = 0.2 + k * 2.4
        ax.add_patch(FancyBboxPatch((x, 1.8 - h / 2), 1.9, h, boxstyle="round,pad=0.01,rounding_size=0.1", fc=c, ec="none"))
        ax.text(x + 0.95, 1.8, f"{n:,}".replace(",", " "), ha="center", va="center", color="white", fontsize=15,
                fontweight="bold")
        ax.text(x + 0.95, 0.2, name, ha="center", va="center", fontsize=9.5, color=INK)
        if t:
            ax.text(x + 2.15, 2.95, t, ha="center", fontsize=9, color="#666666", style="italic")
        if k < len(stages) - 1:
            arrow(ax, (x + 1.92, 1.8), (x + 2.38, 1.8))
    ax.text(6.0, 3.45, "cup_small, một lần chạy thật: tổng 25 s (kiểm tra chính xác chiếm phần lớn)", ha="center",
            fontsize=10, color="#444444")
    save(fig, "d_funnel.png")


# --------------------------------------------------------------------------- B. thumb opposition
def opposition():
    import numpy as np
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, title, angs, col, verdict in (
            (axs[0], "Ngón cái lệch ~110° so với các ngón kia", (200, 70, 10), RED,
             "Lực bóp không đối nhau qua tâm\n→ ma sát phải gánh phần lệch\n→ ma sát chạm giới hạn: vật trượt ra (0/9)"),
            (axs[1], "Ngón cái đối diện ~180° (như tay LEGO)", (270, 80, 100), GREEN,
             "Lực bóp triệt tiêu theo pháp tuyến\n→ ma sát chỉ còn phải giữ trọng lượng\n→ giữ được cả khi xoay 360° (9/9)")):
        ax.set_xlim(-1.9, 1.9)
        ax.set_ylim(-2.45, 1.85)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(plt.Circle((0, 0), 0.8, fc="#e9ecf2", ec="#777777", lw=1.5))
        F = np.zeros(2)
        for k, a in enumerate(angs):
            r = np.radians(a)
            p = 0.8 * np.array([np.cos(r), np.sin(r)])
            f = -p / 0.8 * (1.6 if k == 0 else 0.8)
            F += f
            ax.annotate("", p, p - f * 0.55, arrowprops=dict(arrowstyle="-|>", lw=2.5, color=RED if k == 0 else BLUE))
            ax.text(*(p * (2.35 if k == 0 else 1.75) + ([0.28, 0] if k == 0 else [0, 0])), "cái" if k == 0 else ("trỏ" if k == 1 else "giữa"), ha="center", va="center",
                    fontsize=10, color=RED if k == 0 else BLUE)
        if np.linalg.norm(F) > 0.05:
            ax.annotate("", F * 0.9, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#555555", ls="--"))
            ax.text(*(F * 0.9 + [0.15, -0.15]), "phần lệch", fontsize=9, color="#555555")
        ax.set_title(title, fontsize=11, color=col, fontweight="bold")
        ax.text(0, -2.05, verdict, ha="center", va="center", fontsize=9.5, color=INK)
    save(fig, "d_opposition.png")


# --------------------------------------------------------------------------- 14. one real run, round by round
def runlog():
    import numpy as np
    rounds = [("mức 0 · lượt 1", [5, 1, 0]), ("mức 0 · lượt 2", [1, 0, 0]), ("mức 1 · lượt 1", [4, 1, 1]),
              ("mức 1 · lượt 2", [3, 3, 0]), ("mức 2 · lượt 1", [2, 0, 0]), ("mức 2 · lượt 2", [9, 8, 0]),
              ("thêm 2 tư thế\ncùng chỗ cầm", [4, 0])]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = 0
    ticks = []
    for k, (name, v) in enumerate(rounds):
        for j, r in enumerate(v):
            c = GREEN if r >= 8 else (ORANGE if r >= 4 else RED)
            ax.bar(x + j * 0.27, r, width=0.25, color=c)
            ax.text(x + j * 0.27, r + 0.15, f"{r}/9", ha="center", fontsize=8)
        ticks.append(x + 0.27)
        x += 1.25
    ax.axhline(8, color=GREEN, ls="--", lw=1)
    ax.text(x - 0.9, 8.15, "ngưỡng đạt 8/9", color=GREEN, fontsize=9)
    for xx in (1.25 * 2 - 0.35, 1.25 * 4 - 0.35, 1.25 * 6 - 0.35):
        ax.axvline(xx, color="#999999", lw=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([r[0] for r in rounds], fontsize=9)
    ax.set_ylabel("số lần thành công / 9")
    ax.set_ylim(0, 10.3)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for xx, t in ((1.25 * 1 + 0.3, "→ nới ra mức 1"), (1.25 * 3 + 0.3, "→ nới ra mức 2"),
                  (1.25 * 5 + 0.3, "ĐẠT → dừng tìm")):
        ax.text(xx, 9.7, t, ha="center", fontsize=9, color=RED if "nới" in t else GREEN, fontweight="bold")
    ax.set_title("cup_small_tall, nhón 3 ngón: mỗi cột là một tư thế tay (9 lần mô phỏng)", fontsize=10.5)
    save(fig, "d_runlog.png")

if __name__ == "__main__":
    flowchart()
    decision()
    bands()
    two_uses()
    timeline()
    funnel()
    opposition()
    runlog()
