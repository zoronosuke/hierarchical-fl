"""実験結果と目標の表を PowerPoint (1 スライド) で作る。

数値は CSV から計算する (20 ラウンド時点、FL は r300)。
- 学習精度の比 = 多段の連合学習 / 機械学習（データ集約） (ラウンド 20)
- トラヒック削減量 = 1 − 多段の連合学習 / 比較対象 (20 ラウンドの総通信量、全リンク上り+下り)

    PYTHONPATH=<python-pptx の場所> python compare/20261204_centralized/make_table_pptx.py
"""

from __future__ import annotations

import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent
FL_DIR = OUT.parent / "20261125_summary"
ML, FLAT, HFL = "機械学習（データ集約）", "通常の連合学習", "多段の連合学習"
ROUND = 20
FONT = "Yu Gothic"
HEAD_FILL, HEAD_TEXT = RGBColor(0x1E, 0x27, 0x61), RGBColor(0xFF, 0xFF, 0xFF)
LABEL_FILL, BODY_FILL = RGBColor(0xE8, 0xEC, 0xF6), RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1A, 0x1A, 0x1A)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


# ---- 数値
acc_hfl = next(
    float(r["accuracy"])
    for r in read_csv(FL_DIR / "accuracy.csv")
    if r["実験"] == "r300" and r["方式"] == "多段HFL" and int(r["global_round"]) == ROUND
)
acc_ml = next(
    float(r["accuracy"]) for r in read_csv(OUT / "accuracy.csv") if int(r["round"]) == ROUND
)
links = read_csv(OUT / "link_mb_per_round_3way.csv")
total = {
    m: sum(float(r[f"{m}上りMB"]) + float(r[f"{m}下りMB"]) for r in links) for m in (ML, FLAT, HFL)
}
red_flat = (1 - total[HFL] / total[FLAT]) * 100
red_ml = (1 - total[HFL] / total[ML]) * 100

rows = [
    ("段数", "5段", "5段"),
    ("クライアント数", "6台", "5～10台"),
    (
        f"学習精度\n{HFL}／{ML}",
        f"{acc_hfl:.3f}／{acc_ml:.3f} = {acc_hfl / acc_ml * 100:.1f}%",
        "80%以上",
    ),
    ("学習精度", f"{acc_hfl * 100:.1f}%", "70%以上"),
    ("トラヒック削減量", f"{red_flat:.1f}%（{FLAT}比）\n{red_ml:.1f}%（{ML}比）", "50%以上"),
    ("連続駆動", "26時間以上", "24時間以上"),
]

# ---- スライド
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # 白紙
col_w = [Inches(4.6), Inches(4.6), Inches(2.9)]
row_h = [Inches(0.75)] + [Inches(0.85)] * len(rows)
left = (prs.slide_width - sum(col_w)) // 2
top = (prs.slide_height - sum(row_h)) // 2
shape = slide.shapes.add_table(len(rows) + 1, 3, left, top, sum(col_w), sum(row_h))
shape.name = "結果と目標"
table = shape.table
table.first_row = True
table.horz_banding = False
for i, w in enumerate(col_w):
    table.columns[i].width = w
for i, h in enumerate(row_h):
    table.rows[i].height = h


def fill(cell, text: str, *, bg: RGBColor, color: RGBColor, bold: bool, size: int, align) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = cell.margin_right = Inches(0.15)
    tf = cell.text_frame
    tf.word_wrap = True
    for j, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        f = run.font
        f.name, f.size, f.bold, f.color.rgb = FONT, Pt(size if j == 0 else size - 2), bold, color


for c, text in enumerate(("", "実験", "目標")):
    fill(
        table.cell(0, c),
        text,
        bg=HEAD_FILL,
        color=HEAD_TEXT,
        bold=True,
        size=20,
        align=PP_ALIGN.CENTER,
    )
for r, (label, result, goal) in enumerate(rows, start=1):
    fill(table.cell(r, 0), label, bg=LABEL_FILL, color=INK, bold=True, size=18, align=PP_ALIGN.LEFT)
    fill(
        table.cell(r, 1),
        result,
        bg=BODY_FILL,
        color=INK,
        bold=False,
        size=18,
        align=PP_ALIGN.CENTER,
    )
    fill(
        table.cell(r, 2), goal, bg=BODY_FILL, color=INK, bold=False, size=18, align=PP_ALIGN.CENTER
    )

slide.notes_slide.notes_text_frame.text = (
    f"数値はすべて {ROUND} ラウンド時点（連合学習は 2026-11-25 の r300、"
    "機械学習（データ集約）は同じ 6 分割のデータを PC で学習）。\n"
    f"学習精度: {HFL} {acc_hfl:.4f}、{ML} {acc_ml:.4f}、{FLAT} の参考値 0.7417。\n"
    f"{ROUND} ラウンドの総通信量（全リンク、上り+下り）: {HFL} {total[HFL] * ROUND:.0f} MB、"
    f"{FLAT} {total[FLAT] * ROUND:.0f} MB、{ML} {total[ML] * ROUND:,.0f} MB。\n"
    f"{ML} は生の画素 uint8（1 枚 3,073 B）を毎ラウンド送るとして計算（下り 0）。\n"
    "連続駆動 26 時間以上は別の長時間実験の値。"
)
prs.save(OUT / "results_table.pptx")
print(f"accuracy ratio {acc_hfl / acc_ml * 100:.1f}%  reduction {red_flat:.1f}% / {red_ml:.1f}%")
print("wrote", OUT / "results_table.pptx")
