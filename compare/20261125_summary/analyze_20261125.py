"""2026-11-25 実験 (HFL vs flat FL) の集計。

compare_runs.py はリンク累計バイトを「最後の起動のラウンド数」で割るが、同じ run-id で
複数回起動した r15 では累計が全起動分なので、全起動の round_start 数で割り直す。
flat-r300 は round 21 の途中で停止したので round_start(21) で割る (転送は 21 ラウンド分発生)。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts"))
import compare_runs as cr  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MB = 1_000_000
HFL_C, FLAT_C = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
})

RUNS = {
    "r15": ("hfl-20261125-r15", "flat-20261125-r15"),
    "r300": ("hfl-20261125-r300", "flat-20261125-r300"),
}


def segments(root: Path) -> list[dict]:
    segs: list[dict] = []
    cur = None
    for line in open(root / "201" / "events-201.jsonl", encoding="utf-8"):
        e = json.loads(line)
        ev = e.get("event")
        if ev == "start":
            cur = {"t0": e["t"], "round_starts": 0, "aggregates": 0, "evals": [], "stop": None}
            segs.append(cur)
        elif cur is None:
            continue
        elif ev == "round_start":
            cur["round_starts"] += 1
        elif ev == "aggregate":
            cur["aggregates"] += 1
        elif ev == "eval" and e.get("accuracy") is not None:
            cur["evals"].append((int(e["global_round"]), float(e["accuracy"]), e["t"] - cur["t0"]))
        elif ev == "stop":
            cur["stop"] = e.get("reason")
    return segs


def analyze(run_id: str, label: str) -> dict:
    root = REPO / "collected" / run_id
    run = cr.load_run(label, root, None)
    segs = segments(root)
    rounds_started = sum(s["round_starts"] for s in segs)
    links = []
    for r in cr.link_rows(run):
        links.append({
            "link": r["link"], "expected": r["expected_models_per_round"],
            "up_mb": r["up_bytes"] / MB / rounds_started,
            "down_mb": r["down_bytes"] / MB / rounds_started,
        })
    return {"run_id": run_id, "label": label, "segments": segs,
            "rounds_started": rounds_started, "links": links}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: (analyze(h, "多段HFL"), analyze(f, "flat FL")) for k, (h, f) in RUNS.items()}

    # ---- 表 (CSV + 標準出力)
    rows = []
    for key, (h, f) in data.items():
        print(f"\n=== {key}: {h['run_id']} (起動{len(h['segments'])}回, {h['rounds_started']}ラウンド)"
              f" vs {f['run_id']} (起動{len(f['segments'])}回, {f['rounds_started']}ラウンド)")
        print(f"{'link':22s} {'HFL up':>8s} {'HFL dn':>8s} {'flat up':>8s} {'flat dn':>8s} {'比(up+dn)':>9s} 期待")
        th = tf = 0.0
        for lh, lf in zip(h["links"], f["links"]):
            assert lh["link"] == lf["link"]
            sh, sf = lh["up_mb"] + lh["down_mb"], lf["up_mb"] + lf["down_mb"]
            th, tf = th + sh, tf + sf
            print(f"{lh['link']:22s} {lh['up_mb']:8.3f} {lh['down_mb']:8.3f} {lf['up_mb']:8.3f} "
                  f"{lf['down_mb']:8.3f} {sf / sh:9.2f} x{lh['expected']}->x{lf['expected']}")
            rows.append([key, lh["link"], lh["expected"], lf["expected"],
                         round(lh["up_mb"], 3), round(lh["down_mb"], 3),
                         round(lf["up_mb"], 3), round(lf["down_mb"], 3), round(sf / sh, 3)])
        exp_h = sum(x["expected"] for x in h["links"])
        exp_f = sum(x["expected"] for x in f["links"])
        print(f"{'合計':22s} HFL={th:.2f} MB/round  flat={tf:.2f} MB/round  比={tf / th:.2f}"
              f" (期待 {exp_f}/{exp_h}={exp_f / exp_h:.2f})")
        rows.append([key, "TOTAL", exp_h, exp_f, "", "", "", "", round(tf / th, 3)])
        rows[-1][4:8] = [round(th, 3), "", round(tf, 3), ""]
        for d in (h, f):
            for i, s in enumerate(d["segments"], 1):
                ev = s["evals"]
                print(f"  {d['label']} 起動{i}: {s['aggregates']}ラウンド完了, 最終acc={ev[-1][1]:.4f}, "
                      f"最高={max(a for _, a, _ in ev):.4f}, 経過={ev[-1][2] / 60:.1f}分, 停止={s['stop']}")
    with open(OUT / "link_mb_per_round.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["実験", "リンク(子->親)", "HFL期待モデル数", "flat期待モデル数",
                    "HFL上りMB", "HFL下りMB", "flat上りMB", "flat下りMB", "比 flat/HFL (上り+下り)"])
        w.writerows(rows)
    with open(OUT / "accuracy.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["実験", "方式", "run_id", "起動", "global_round", "accuracy", "経過秒"])
        for key, pair in data.items():
            for d in pair:
                for i, s in enumerate(d["segments"], 1):
                    for rnd, acc, el in s["evals"]:
                        w.writerow([key, d["label"], d["run_id"], i, rnd, acc, round(el, 1)])

    # ---- 図1: リンクごとの通信量 (r300 = 1回起動のきれいなデータ)
    h, f = data["r300"]
    names = [x["link"].replace(" -> ", "→") for x in h["links"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, kind, title in ((axes[0], "up_mb", "上り（子→親）"), (axes[1], "down_mb", "下り（親→子）")):
        ys = range(len(names))
        bh = 0.38
        hv = [x[kind] for x in h["links"]]
        fv = [x[kind] for x in f["links"]]
        ax.barh([y - bh / 2 - 0.01 for y in ys], hv, height=bh, color=HFL_C, label="多段HFL")
        ax.barh([y + bh / 2 + 0.01 for y in ys], fv, height=bh, color=FLAT_C, label="flat FL")
        for y, a, b, lf in zip(ys, hv, fv, f["links"]):
            ax.text(b + 0.05, y + bh / 2, f"{b:.2f}（×{b / a:.1f}）", va="center", fontsize=8.5, color=INK)
            ax.text(a + 0.05, y - bh / 2, f"{a:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(list(ys), names)
        ax.invert_yaxis()
        ax.set_xlabel("MB / ラウンド")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlim(0, max(fv) * 1.35)
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2, frameon=False)
    th =sum(x["up_mb"] + x["down_mb"] for x in h["links"])
    tf = sum(x["up_mb"] + x["down_mb"] for x in f["links"])
    fig.suptitle(f"リンクごとの通信量（1ラウンドあたり）  合計: 多段HFL {th:.1f} MB → flat FL {tf:.1f} MB"
                 f"（×{tf / th:.2f}）", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "link_mb_per_round.png", dpi=160)
    plt.close(fig)

    # ---- 図2: 精度の推移 (ラウンド軸 / 時間軸)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for d, c in ((data["r300"][0], HFL_C), (data["r300"][1], FLAT_C)):
        ev = d["segments"][0]["evals"]
        nr = len(ev) - 1
        axes[0].plot([r for r, _, _ in ev], [a for _, a, _ in ev], color=c, lw=2,
                     label=f"{d['label']}（r300, {nr}ラウンド）")
        axes[1].plot([t / 60 for _, _, t in ev], [a for _, a, _ in ev], color=c, lw=2,
                     label=f"{d['label']}（r300）")
    for d, c in ((data["r15"][0], HFL_C), (data["r15"][1], FLAT_C)):
        for i, s in enumerate(d["segments"]):
            ev = s["evals"]
            kw = {"label": f"{d['label']}（r15, {len(d['segments'])}回分）"} if i == 0 else {}
            axes[0].plot([r for r, _, _ in ev], [a for _, a, _ in ev], color=c, lw=1, alpha=0.35,
                         ls="--", **kw)
            axes[1].plot([t / 60 for _, _, t in ev], [a for _, a, _ in ev], color=c, lw=1,
                         alpha=0.35, ls="--", **kw)
    axes[0].set_xlabel("global round")
    axes[0].set_xlim(0, 60)
    axes[0].set_title("ラウンド数に対する精度（0〜60ラウンド）", loc="left", color=INK)
    axes[1].set_xlabel("開始からの経過時間（分）")
    axes[1].set_xlim(0, 15)
    axes[1].set_title("経過時間に対する精度（0〜15分）", loc="left", color=INK)
    axes[0].set_ylabel("Global test accuracy")
    axes[0].set_ylim(0, 0.8)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=160)
    plt.close(fig)

    # ---- 図3: HFL r300 の全 121 ラウンド
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for d, c in ((data["r300"][0], HFL_C), (data["r300"][1], FLAT_C)):
        ev = d["segments"][0]["evals"]
        ax.plot([r for r, _, _ in ev], [a for _, a, _ in ev], color=c, lw=2, label=d["label"])
    ax.set_xlabel("global round")
    ax.set_ylabel("Global test accuracy")
    ax.set_ylim(0.5, 0.8)
    ax.set_title("r300: 多段HFL 121ラウンド / flat FL 20ラウンド（ラウンド21で停止）", loc="left",
                 color=INK)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_r300_full.png", dpi=160)
    plt.close(fig)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
