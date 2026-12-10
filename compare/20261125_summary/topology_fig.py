"""Jetson 7 台の構成図 (格子・タイトルなし)。
topology_links:  リンク名 + 1ラウンドに運ぶモデル数 (多段HFL / 通常FL)
topology_hfl:    多段HFL の役割。線の太さ = モデル数
topology_normal: 通常FL の役割。線の太さ = モデル数
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(sys.argv[1])
FLAT_LABEL = sys.argv[2] if len(sys.argv) > 2 else "通常FL"
INK, INK2, LINE = "#0b0b0b", "#52514e", "#8a8984"
BOX_FILL, BOX_EDGE = "#f4f3ef", "#52514e"
HFL_C, FLAT_C = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"], "font.size": 11})

# id: (x, y, Jetson)
NODES = {
    "global": (5.0, 4.0, ".201"),
    "edge_01": (2.9, 2.75, ".202"),
    "edge_02": (7.1, 2.75, ".203"),
    "leaf_01": (1.6, 1.5, ".204"),
    "leaf_02": (4.2, 1.5, ".205"),
    "leaf_03": (1.6, 0.25, ".206"),
    "leaf_04": (1.6, -1.0, ".207"),
}
# 子 -> 親, 1ラウンドに片方向で運ぶモデル数 (HFL, 通常FL)
LINKS = [
    ("edge_01", "global", 1, 5),
    ("edge_02", "global", 1, 1),
    ("leaf_01", "edge_01", 1, 3),
    ("leaf_02", "edge_01", 1, 1),
    ("leaf_03", "leaf_01", 1, 2),
    ("leaf_04", "leaf_03", 1, 1),
]
ROLES = {
    "hfl": {
        "global": "集約", "edge_01": "集約 + 学習", "edge_02": "集約 + 学習", "leaf_01": "集約 + 学習",
        "leaf_02": "学習", "leaf_03": "集約 + 学習", "leaf_04": "学習",
    },
    "normal": {
        "global": "集約（全6台分）", "edge_01": "中継 + 学習", "edge_02": "中継 + 学習",
        "leaf_01": "中継 + 学習", "leaf_02": "学習", "leaf_03": "中継 + 学習", "leaf_04": "学習",
    },
}
BW, BH = 2.05, 0.62
HFL_LABEL = "多段の連合学習"
# 図に出すノード名: サーバ = 1 段目、クライアント<段>-<その段の何個目>
NAMES = {
    "global": "サーバ",
    "edge_01": "クライアント2-1",
    "edge_02": "クライアント2-2",
    "leaf_01": "クライアント3-1",
    "leaf_02": "クライアント3-2",
    "leaf_03": "クライアント4-1",
    "leaf_04": "クライアント5-1",
}


def draw_box(ax, nid: str, sub: str | None) -> None:
    x, y, ip = NODES[nid]
    h = BH if sub else BH * 0.8
    ax.add_patch(FancyBboxPatch((x - BW / 2, y - h / 2), BW, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=BOX_FILL, ec=BOX_EDGE, lw=1.2, zorder=3))
    if sub:
        ax.text(x, y + 0.11, f"{NAMES[nid]}（{ip}）", ha="center", va="center", fontsize=11, color=INK, zorder=4)
        ax.text(x, y - 0.15, sub, ha="center", va="center", fontsize=9.5, color=INK2, zorder=4)
    else:
        ax.text(x, y, f"{NAMES[nid]}（{ip}）", ha="center", va="center", fontsize=11, color=INK, zorder=4)


def endpoints(child: str, parent: str) -> tuple[tuple[float, float], tuple[float, float]]:
    cx, cy, _ = NODES[child]
    px, py, _ = NODES[parent]
    return (cx, cy), (px, py)


def label_pos(child: str, parent: str) -> tuple[float, float, str]:
    (cx, cy), (px, py) = endpoints(child, parent)
    mx, my = (cx + px) / 2, (cy + py) / 2
    if abs(cx - px) < 1e-6:  # 縦の線: 右に置く
        return mx + 0.15, my, "left"
    # 斜めの線: 線に垂直な外向き (左の線なら左上、右の線なら右上) にずらす
    dx, dy = px - cx, py - cy
    norm = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / norm, dx / norm
    if (nx > 0) != (cx > px):
        nx, ny = -nx, -ny
    off = 0.22
    return mx + nx * off, my + ny * off, ("right" if cx < px else "left")


def new_ax(xlim: tuple[float, float] = (0.2, 8.6)):
    w = (xlim[1] - xlim[0]) / 8.4 * 8.5
    fig, ax = plt.subplots(figsize=(w, 6.2))
    ax.set_xlim(*xlim)
    ax.set_ylim(-1.5, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---- 図1: リンク名 + モデル数 (両方式)
fig, ax = new_ax((-1.6, 9.8))
for child, parent, nh, nf in LINKS:
    (cx, cy), (px, py) = endpoints(child, parent)
    ax.plot([cx, px], [cy, py], color=LINE, lw=1.6, zorder=1)
    lx, ly, ha = label_pos(child, parent)
    ax.text(lx, ly + 0.11, f"{NAMES[child]}→{NAMES[parent]}", ha=ha, va="center", fontsize=9.5, color=INK, zorder=5)
    ax.text(lx, ly - 0.13, f"{HFL_LABEL} {nh}個 / {FLAT_LABEL} {nf}個", ha=ha, va="center", fontsize=9, color=INK2,
            zorder=5)
for nid in NODES:
    draw_box(ax, nid, None)
save(fig, "topology_links")

# ---- 図2/3: 方式ごとの役割 + 線の太さ = モデル数
for key, label, idx, color in (("hfl", HFL_LABEL, 0, HFL_C), ("normal", FLAT_LABEL, 1, FLAT_C)):
    fig, ax = new_ax()
    for link in LINKS:
        child, parent = link[0], link[1]
        n = link[2 + idx]
        (cx, cy), (px, py) = endpoints(child, parent)
        ax.plot([cx, px], [cy, py], color=color, lw=1.5 + 2.2 * (n - 1) + 0.5, solid_capstyle="butt", zorder=1)
        lx, ly, ha = label_pos(child, parent)
        ax.text(lx, ly, f"{n}個", ha=ha, va="center", fontsize=10, color=INK, zorder=5)
    for nid in NODES:
        draw_box(ax, nid, ROLES[key][nid])
    save(fig, f"topology_{key}")
print("wrote", OUT)
