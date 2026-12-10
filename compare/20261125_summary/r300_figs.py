"""r300 だけで論文用の図を作る (格子・タイトルなし)。入力は analyze_20261125.py の CSV。"""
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
HFL_C, FLAT_C = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"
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
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "font.size": 11,
})

# ---- 図1: リンクごとの通信量 (上り+下り, MB/ラウンド)
links = []
with open(OUT / "link_mb_per_round.csv", encoding="utf-8-sig") as fp:
    for row in csv.DictReader(fp):
        if row["実験"] == "r300" and row["リンク(子->親)"] != "TOTAL":
            h = float(row["HFL上りMB"]) + float(row["HFL下りMB"])
            f = float(row["flat上りMB"]) + float(row["flat下りMB"])
            child, parent = row["リンク(子->親)"].split(" -> ")
            links.append((f"{NAMES[child]}→{NAMES[parent]}", h, f))

fig, ax = plt.subplots(figsize=(7.5, 4.2))
bh = 0.38
for y, (name, h, f) in enumerate(links):
    ax.barh(y - bh / 2 - 0.01, h, height=bh, color=HFL_C, label=HFL_LABEL if y == 0 else None)
    ax.barh(y + bh / 2 + 0.01, f, height=bh, color=FLAT_C, label=FLAT_LABEL if y == 0 else None)
    ax.text(h + 0.08, y - bh / 2, f"{h:.2f}", va="center", fontsize=9, color=INK2)
    ax.text(f + 0.08, y + bh / 2, f"{f:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(links)), [n for n, _, _ in links])
ax.invert_yaxis()
ax.set_xlim(0, max(f for _, _, f in links) * 1.15)
ax.set_xlabel("1ラウンドあたりの通信量（上り＋下り）[MB]")
ax.set_ylabel("リンク（子→親）", labelpad=10)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "r300_link_traffic.png", dpi=200)
fig.savefig(OUT / "r300_link_traffic.pdf")
plt.close(fig)

# ---- 図2: 精度 vs ラウンド (0-20)
R = 20
acc: dict[str, dict[int, float]] = {"多段HFL": {}, "flat FL": {}}
with open(OUT / "accuracy.csv", encoding="utf-8-sig") as fp:
    for row in csv.DictReader(fp):
        if row["実験"] == "r300" and int(row["global_round"]) <= R:
            acc[row["方式"]][int(row["global_round"])] = float(row["accuracy"])

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for method, c in (("多段HFL", HFL_C), ("flat FL", FLAT_C)):
    xs = sorted(acc[method])
    ax.plot(xs, [acc[method][r] for r in xs], color=c, lw=2, marker="o", ms=4,
            label=FLAT_LABEL if method == "flat FL" else HFL_LABEL)
ax.set_xlim(0, R)
ax.set_xticks(range(0, R + 1, 5))
ax.set_ylim(0, 0.8)
ax.set_xlabel("ラウンド")
ax.set_ylabel("精度")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(OUT / f"r300_accuracy{SUFFIX}.png", dpi=200)
fig.savefig(OUT / f"r300_accuracy{SUFFIX}.pdf")
plt.close(fig)
print("wrote", OUT)
