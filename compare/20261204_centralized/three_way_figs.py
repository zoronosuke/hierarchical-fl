"""中央学習・通常FL・多段HFL の 3 方式比較 (通信量の計算 + 図)。

中央学習: 各クライアントの学習データ (FL と同じ分割) を毎ラウンド、同じトポロジーで
global へ送る (中継ノードは転送だけ、下りは 0)。1 枚 = 生の画素 uint8 32x32x3 + ラベル 1 B。
FL 2 方式の値は compare/20261125_summary (r300) の CSV を読む。

    python compare/20261204_centralized/three_way_figs.py   (リポジトリのルートで実行)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FL_DIR = ROOT / "compare" / "20261125_summary"
sys.path.insert(0, str(ROOT / "scripts"))
import yaml  # noqa: E402
from hfl_nodes import load_inventory  # noqa: E402

PROFILE = "config/jetson-flat"
BYTES_PER_EXAMPLE = 32 * 32 * 3 + 1  # uint8 画素 + ラベル 1 B
N_ROUNDS = 20
MB = 1_000_000
ML, FLAT, HFL = "機械学習（データ集約）", "通常の連合学習", "多段の連合学習"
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
COLORS = {HFL: "#2a78d6", FLAT: "#eb6834", ML: "#6250d6"}
UP_C, DOWN_C = "#1baf7a", "#eda100"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update(
    {
        "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "font.size": 11,
    }
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


# ---- 中央学習の通信量: リンクごとに配下クライアントの枚数を合計
examples = {
    int(r["partition_id"]): int(r["num_examples"]) for r in read_csv(OUT / "partitions.csv")
}
inv = load_inventory(str(ROOT / PROFILE))
by_num = {n.num: n for n in inv.nodes}


assignments = yaml.safe_load(open(ROOT / PROFILE / "topology.yaml", encoding="utf-8"))[
    "data_partition"
]["assignments"]


def own_examples(node) -> int:
    """ノード自身のクライアント (中継は <id>_internal、葉は <id>) の枚数。global は 0。"""
    pid = assignments.get(f"{node.id}_internal", assignments.get(node.id))
    return examples[int(pid)] if pid is not None else 0


def subtree_examples(num: int) -> int:
    total = own_examples(by_num[num])
    return total + sum(subtree_examples(c.num) for c in inv.nodes if c.parent_num == num)


ml_links = {}
for n in inv.nodes:
    if n.parent_num is not None:
        cnt = subtree_examples(n.num)
        ml_links[f"{n.id} -> {by_num[n.parent_num].id}"] = (cnt, cnt * BYTES_PER_EXAMPLE / MB)

# ---- FL 2 方式 (r300) の通信量
links = []
for r in read_csv(FL_DIR / "link_mb_per_round.csv"):
    if r["実験"] != "r300" or r["リンク(子->親)"] == "TOTAL":
        continue
    name = r["リンク(子->親)"]
    cnt, ml_up = ml_links[name]
    links.append(
        {
            "link": name,
            "ml_examples": cnt,
            "up": {HFL: float(r["HFL上りMB"]), FLAT: float(r["flat上りMB"]), ML: ml_up},
            "down": {HFL: float(r["HFL下りMB"]), FLAT: float(r["flat下りMB"]), ML: 0.0},
        }
    )
assert len(links) == len(ml_links), "FL と中央学習のリンクが一致しない"

# ---- 精度
acc = {HFL: {}, FLAT: {}, ML: {}}
for r in read_csv(FL_DIR / "accuracy.csv"):
    if r["実験"] == "r300" and int(r["global_round"]) <= N_ROUNDS:
        acc[HFL if r["方式"] == "多段HFL" else FLAT][int(r["global_round"])] = float(r["accuracy"])
for r in read_csv(OUT / "accuracy.csv"):
    if int(r["round"]) <= N_ROUNDS:
        acc[ML][int(r["round"])] = float(r["accuracy"])

# ---- 表 (CSV + summary)
methods = [ML, FLAT, HFL]
with open(OUT / "link_mb_per_round_3way.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.writer(fp)
    w.writerow(
        ["リンク(子->親)", f"{ML}の枚数"]
        + [f"{m}上りMB" for m in methods]
        + [f"{m}下りMB" for m in methods]
    )
    for ln in links:
        w.writerow(
            [ln["link"], ln["ml_examples"]]
            + [round(ln["up"][m], 3) for m in methods]
            + [round(ln["down"][m], 3) for m in methods]
        )
totals = {
    m: (sum(ln["up"][m] for ln in links), sum(ln["down"][m] for ln in links)) for m in methods
}
lines = [
    f"1 枚 = {BYTES_PER_EXAMPLE} B (uint8 32x32x3 + ラベル)、"
    f"学習データ {sum(examples.values())} 枚",
    "",
]
for m in methods:
    u, d = totals[m]
    lines.append(
        f"{m}: 1ラウンド 上り {u:.2f} + 下り {d:.2f} = {u + d:.2f} MB / "
        f"{N_ROUNDS}ラウンド {(u + d) * N_ROUNDS:.1f} MB"
    )
ml_t, fl_t, hfl_t = (sum(totals[m]) for m in methods)
lines += [
    "",
    f"{ML} / {FLAT} = {ml_t / fl_t:.1f} 倍、{ML} / {HFL} = {ml_t / hfl_t:.1f} 倍",
    f"{HFL} は {ML} より {(1 - hfl_t / ml_t) * 100:.1f}% 少ない、"
    f"{FLAT} は {(1 - fl_t / ml_t) * 100:.1f}% 少ない、"
    f"{HFL} は {FLAT} より {(1 - hfl_t / fl_t) * 100:.1f}% 少ない",
    "",
]
for rnd in (10, 20):
    lines.append(
        f"精度 ラウンド {rnd}: "
        + "  ".join(f"{m} {acc[m][rnd]:.4f}" for m in methods if rnd in acc[m])
    )
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---- 図1/2: リンクごとの上り / 下り
def link_label(link: str) -> str:
    child, parent = link.split(" -> ")
    return f"{NAMES[child]}\n→{NAMES[parent]}"


def per_link(kind: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.27
    order = [HFL, FLAT, ML]
    top = max(ln[kind][m] for ln in links for m in order) or 1.0
    for x, ln in enumerate(links):
        for i, m in enumerate(order):
            v = ln[kind][m]
            xi = x + (i - 1) * (w + 0.01)
            ax.bar(xi, v, width=w, color=COLORS[m], label=m if x == 0 else None)
            ax.text(
                xi,
                v + top * 0.012,
                f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK if m == ML else INK2,
            )
    ax.set_xticks(
        range(len(links)), [link_label(ln["link"]) for ln in links], fontsize=9.5
    )
    ax.set_xlabel("リンク（子ノード→親ノード）")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top * 1.12 if kind == "up" else 4.3)
    ax.legend(loc="upper right", frameon=False)
    save(fig, name)


per_link("up", "1ラウンドあたりの上り通信量 [MB]", "link_up_3way")
per_link("down", "1ラウンドあたりの下り通信量 [MB]", "link_down_3way")

# ---- 図3: 20 ラウンドの総通信量
fig, ax = plt.subplots(figsize=(5.6, 4.6))
grand = max(sum(t) for t in totals.values()) * N_ROUNDS
for x, m in enumerate(methods):
    up, down = (v * N_ROUNDS for v in totals[m])
    ax.bar(x, up, width=0.55, color=UP_C, label="上り" if x == 0 else None)
    if down > 0:
        ax.bar(
            x,
            down,
            width=0.55,
            bottom=up + grand * 0.004,
            color=DOWN_C,
            label="下り" if x == 1 else None,
        )
    ax.text(
        x,
        up + down + grand * 0.015,
        f"計 {up + down:,.0f} MB",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK,
    )
ax.set_xticks(range(len(methods)), [m.replace("（", "\n（") for m in methods])
ax.set_xlim(-0.6, len(methods) - 0.4)
ax.set_ylim(0, grand * 1.1)
ax.set_xlabel("方式")
ax.set_ylabel(f"{N_ROUNDS}ラウンドの総トラヒック量（全リンク） [MB]")
ax.legend(loc="upper right", frameon=False)
save(fig, "total_20rounds_3way")

# ---- 図4: 精度
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m in (ML, FLAT, HFL):
    xs = sorted(acc[m])
    ax.plot(xs, [acc[m][r] for r in xs], color=COLORS[m], lw=2, marker="o", ms=4, label=m)
ax.set_xlim(0, N_ROUNDS)
ax.set_xticks(range(0, N_ROUNDS + 1, 5))
ax.set_ylim(0, 0.8 if max(acc[ML].values()) <= 0.8 else 1.0)
ax.set_xlabel("ラウンド")
ax.set_ylabel("精度")
ax.legend(loc="lower right", frameon=False)
save(fig, "accuracy_3way")
print("wrote", OUT)
