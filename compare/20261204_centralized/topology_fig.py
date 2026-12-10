"""シンプルな構成図 (ノード名と線だけ、格子・タイトル・線の横の文字なし)。

    python compare/20261204_centralized/topology_fig.py   (リポジトリのルートで実行)

出力: topology.png / topology.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
INK, LINE = "#0b0b0b", "#8a8984"
BOX_FILL, BOX_EDGE = "#f4f3ef", "#52514e"
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]})

# 図に出すノード名: サーバ = 1 段目、クライアント<段>-<その段の何個目>
# 名前: (x, y)。配置は compare/20261125_summary/topology_fig.py と同じ
NODES = {
    "サーバ": (5.0, 4.0),
    "クライアント2-1": (2.9, 2.75),
    "クライアント2-2": (7.1, 2.75),
    "クライアント3-1": (1.6, 1.5),
    "クライアント3-2": (4.2, 1.5),
    "クライアント4-1": (1.6, 0.25),
    "クライアント5-1": (1.6, -1.0),
}
LINKS = [  # 子 -> 親
    ("クライアント2-1", "サーバ"),
    ("クライアント2-2", "サーバ"),
    ("クライアント3-1", "クライアント2-1"),
    ("クライアント3-2", "クライアント2-1"),
    ("クライアント4-1", "クライアント3-1"),
    ("クライアント5-1", "クライアント4-1"),
]
BW, BH = 1.7, 0.5

fig, ax = plt.subplots(figsize=(7.4, 5.6))
for child, parent in LINKS:
    (cx, cy), (px, py) = NODES[child], NODES[parent]
    ax.plot([cx, px], [cy, py], color=LINE, lw=1.6, zorder=1)
for name, (x, y) in NODES.items():
    ax.add_patch(
        FancyBboxPatch(
            (x - BW / 2, y - BH / 2),
            BW,
            BH,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=BOX_FILL,
            ec=BOX_EDGE,
            lw=1.2,
            zorder=3,
        )
    )
    ax.text(x, y, name, ha="center", va="center", fontsize=11, color=INK, zorder=4)
ax.set_xlim(0.6, 8.1)
ax.set_ylim(-1.4, 4.4)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "topology.png", dpi=200)
fig.savefig(OUT / "topology.pdf")
print("wrote", OUT / "topology.png")
