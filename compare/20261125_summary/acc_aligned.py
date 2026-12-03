"""精度をラウンドでそろえて比較する (accuracy.csv を入力)。"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1])
HFL_C, FLAT_C = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
})

# (実験, 方式, 起動) -> {round: acc}
series: dict[tuple[str, str, int], dict[int, float]] = defaultdict(dict)
with open(OUT / "accuracy.csv", encoding="utf-8-sig") as fp:
    for row in csv.DictReader(fp):
        series[(row["実験"], row["方式"], int(row["起動"]))][int(row["global_round"])] = float(row["accuracy"])

HFL, FLAT = "多段HFL", "flat FL"


def at(exp: str, method: str, rnd: int) -> list[float]:
    return [s[rnd] for (e, m, _), s in series.items() if e == exp and m == method and rnd in s]


def tail_mean(exp: str, method: str, lo: int, hi: int) -> list[float]:
    out = []
    for (e, m, _), s in series.items():
        if e == exp and m == method and all(r in s for r in range(lo, hi + 1)):
            out.append(sum(s[r] for r in range(lo, hi + 1)) / (hi - lo + 1))
    return out


print("== そろえたラウンドでの精度")
for exp, rounds in (("r15", (10, 15)), ("r300", (10, 15, 20))):
    for rnd in rounds:
        h, f = at(exp, HFL, rnd), at(exp, FLAT, rnd)
        fmt = lambda v: f"{sum(v) / len(v):.4f} (n={len(v)}, {min(v):.4f}-{max(v):.4f})" if v else "-"
        print(f"{exp} round {rnd:3d}: HFL {fmt(h)}   flat {fmt(f)}")
for exp, lo, hi in (("r15", 11, 15), ("r300", 16, 20)):
    h, f = tail_mean(exp, HFL, lo, hi), tail_mean(exp, FLAT, lo, hi)
    print(f"{exp} rounds {lo}-{hi} 平均: HFL {sum(h) / len(h):.4f} (n={len(h)})  flat {sum(f) / len(f):.4f} (n={len(f)})")

# 図: 0-20 ラウンドにそろえる。左 r300 (各1回)、右 r15 (起動ごとの平均と範囲)
R = 20
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
ax = axes[0]
for method, c in ((HFL, HFL_C), (FLAT, FLAT_C)):
    s = series[("r300", method, 1)]
    xs = [r for r in range(R + 1) if r in s]
    ax.plot(xs, [s[r] for r in xs], color=c, lw=2, marker="o", ms=4, label=method)
    other = series[("r300", FLAT if method == HFL else HFL, 1)][R]
    ax.annotate(f"{'HFL' if method == HFL else 'flat'} {s[R]:.3f}", (R, s[R]),
                xytext=(6, 5 if s[R] >= other else -12), textcoords="offset points", fontsize=9, color=INK)
ax.set_title("r300（各1回）: 0〜20ラウンド", loc="left", color=INK)

ax = axes[1]
R15 = 15
for method, c in ((HFL, HFL_C), (FLAT, FLAT_C)):
    xs, mean, lo, hi = [], [], [], []
    for r in range(R15 + 1):
        v = at("r15", method, r)
        if v:
            xs.append(r)
            mean.append(sum(v) / len(v))
            lo.append(min(v))
            hi.append(max(v))
    n = len([k for k in series if k[0] == "r15" and k[1] == method])
    ax.fill_between(xs, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(xs, mean, color=c, lw=2, marker="o", ms=4, label=f"{method}（{n}回の平均、帯は最小〜最大）")
    ax.annotate(f"{'HFL' if method == HFL else 'flat'} {mean[-1]:.3f}", (xs[-1], mean[-1]),
                xytext=(6, 5 if method == FLAT else -12),
                textcoords="offset points", fontsize=9, color=INK)
ax.set_title("r15（起動ごと）: 0〜15ラウンド", loc="left", color=INK)
for ax, xmax in ((axes[0], R), (axes[1], R15)):
    ax.set_xlabel("global round")
    ax.set_xlim(0, xmax + 3)
    ax.set_xticks(range(0, xmax + 1, 5 if xmax == 20 else 3))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
axes[0].set_ylabel("Global test accuracy")
axes[0].set_ylim(0, 0.8)
fig.suptitle("精度の推移（ラウンドをそろえて比較）", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "accuracy_aligned.png", dpi=160)
print("wrote", OUT / "accuracy_aligned.png")
