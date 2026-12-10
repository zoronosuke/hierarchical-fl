"""r300 の通信量の図 (格子・タイトルなし)。
図1/2: 横軸リンク(子ノード)、縦軸 1ラウンドあたりの上り/下り通信量。
図3: 横軸 方式、縦軸 20ラウンドの総トラヒック量 (上り+下りの積み上げ)。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1])
FLAT_LABEL = sys.argv[2] if len(sys.argv) > 2 else "flat FL"
SUFFIX = sys.argv[3] if len(sys.argv) > 3 else ""
ARROW = SUFFIX == ""  # 別版 (接尾辞あり) では矢印と削減率を描かない
N_ROUNDS = 20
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
HFL_C, FLAT_C = "#2a78d6", "#eb6834"
UP_C, DOWN_C = "#1baf7a", "#6250d6"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "font.size": 11,
})

links = []
with open(OUT / "link_mb_per_round.csv", encoding="utf-8-sig") as fp:
    for row in csv.DictReader(fp):
        if row["実験"] == "r300" and row["リンク(子->親)"] != "TOTAL":
            child, parent = row["リンク(子->親)"].split(" -> ")
            links.append({
                "label": f"{NAMES[child]}\n→{NAMES[parent]}",
                "up": (float(row["HFL上りMB"]), float(row["flat上りMB"])),
                "down": (float(row["HFL下りMB"]), float(row["flat下りMB"])),
            })


def per_link(kind: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    w = 0.38
    xs = range(len(links))
    for x, ln in zip(xs, links):
        h, f = ln[kind]
        ax.bar(x - w / 2 - 0.01, h, width=w, color=HFL_C, label=HFL_LABEL if x == 0 else None)
        ax.bar(x + w / 2 + 0.01, f, width=w, color=FLAT_C, label=FLAT_LABEL if x == 0 else None)
        ax.text(x - w / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.text(x + w / 2, f + 0.05, f"{f:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(list(xs), [ln["label"] for ln in links], fontsize=9)
    ax.set_xlabel("リンク（子ノード→親ノード）")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 4.3)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


per_link("up", "1ラウンドあたりの上り通信量 [MB]", f"r300_link_up{SUFFIX}")
per_link("down", "1ラウンドあたりの下り通信量 [MB]", f"r300_link_down{SUFFIX}")

# ---- 図3: 20 ラウンドの総通信量
tot = {
    FLAT_LABEL: (sum(ln["up"][1] for ln in links) * N_ROUNDS, sum(ln["down"][1] for ln in links) * N_ROUNDS),
    HFL_LABEL: (sum(ln["up"][0] for ln in links) * N_ROUNDS, sum(ln["down"][0] for ln in links) * N_ROUNDS),
}
fig, ax = plt.subplots(figsize=(4.8, 4.4))
w = 0.5
for x, (method, (up, down)) in enumerate(tot.items()):
    ax.bar(x, up, width=w, color=UP_C, label="上り" if x == 0 else None)
    ax.bar(x, down, width=w, bottom=up + 2, color=DOWN_C, label="下り" if x == 0 else None)
    ax.text(x, up / 2, f"{up:.0f}", ha="center", va="center", fontsize=9, color="white")
    ax.text(x, up + 2 + down / 2, f"{down:.0f}", ha="center", va="center", fontsize=9, color="white")
    ax.text(x, up + down + 8, f"計 {up + down:.0f} MB", ha="center", va="bottom", fontsize=10, color=INK)
flat_total, hfl_total = sum(tot[FLAT_LABEL]), sum(tot[HFL_LABEL])
if ARROW:
    ax.annotate(f"−{(1 - hfl_total / flat_total) * 100:.1f}%", xy=(1, hfl_total + 40), xytext=(0.5, flat_total * 0.75),
                ha="center", fontsize=11, color=INK,
                arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1})
ax.set_xticks([0, 1], list(tot))
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0, flat_total * 1.12)
ax.set_xlabel("方式")
ax.set_ylabel(f"{N_ROUNDS}ラウンドの総トラヒック量（全リンク） [MB]")
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / f"r300_total_20rounds{SUFFIX}.png", dpi=200)
fig.savefig(OUT / f"r300_total_20rounds{SUFFIX}.pdf")
plt.close(fig)
for m, (u, d) in tot.items():
    print(f"{m}: up {u:.1f} down {d:.1f} total {u + d:.1f} MB / {N_ROUNDS} rounds")
print(f"削減率 {(1 - hfl_total / flat_total) * 100:.1f}%  (flat/HFL = {flat_total / hfl_total:.2f})")
