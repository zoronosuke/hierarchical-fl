# 2026-11-25 実験: 多段 HFL vs 通常 FL (flat FL) の通信量・精度

Jetson 7 台・同じリンク・同じ Flower gRPC で、集約の置き場所だけを変えて比較した (コード `b412af0`)。
生データは `collected/<run-id>/` (git 管理外)。比較は **r300 の 2 run** で行う。

| run-id | 方式 | 起動 | ラウンド | 終了 |
|---|---|---|---|---|
| `hfl-20261125-r300` | 多段 HFL (`config/jetson-5tier-longrun`) | 1 回 | 121 | 手動 stop (約 40 分) |
| `flat-20261125-r300` | 通常 FL (`config/jetson-flat`) | 1 回 | 20 | ラウンド 21 で異常終了 (下記) |

## 結果 (r300、20 ラウンドで比較)

- 精度 (20 ラウンド目): 多段 HFL 0.739、通常 FL 0.742 → ほぼ同じ
- 通信量 (全リンク・上り+下り): 1 ラウンド 多段 HFL 9.08 MB / 通常 FL 19.50 MB、20 ラウンド 182 MB / 390 MB → **53.5% 削減** (通常 FL は 2.15 倍、理論値 13/6 = 2.17)
- モデル 1 個 = 0.757 MB。各リンクの量は「1 ラウンドに運ぶモデル数 × 0.757 MB」に一致

| リンク (子→親) | モデル数/ラウンド 多段 HFL → 通常 FL | 削減 |
|---|---|---|
| edge_01→global | 1 → 5 | −80% |
| leaf_01→edge_01 | 1 → 3 | −66% |
| leaf_03→leaf_01 | 1 → 2 | −50% |
| edge_02→global, leaf_02→edge_01, leaf_04→leaf_03 | 1 → 1 | 0% |

## 図のノード名

図では Jetson のノード ID の代わりに、サーバ = 1 段目として「クライアント<段>-<その段の何個目>」と書く。

| ノード ID | 図の名前 | Jetson |
|---|---|---|
| global | サーバ | .201 |
| edge_01 / edge_02 | クライアント2-1 / 2-2 | .202 / .203 |
| leaf_01 / leaf_02 | クライアント3-1 / 3-2 | .204 / .205 |
| leaf_03 | クライアント4-1 | .206 |
| leaf_04 | クライアント5-1 | .207 |

## 図 (格子・タイトルなし、PNG + PDF)

| ファイル | 内容 |
|---|---|
| `r300_link_up(_normal)` / `r300_link_down(_normal)` | リンクごとの 1 ラウンドあたり上り / 下り通信量 |
| `r300_total_20rounds(_normal)` | 20 ラウンドの総トラヒック量 (上り・下りの積み上げ)。`_normal` は矢印なし |
| `r300_accuracy(_normal)` | テスト精度 vs ラウンド (0〜20) |
| `topology_links` / `topology_hfl` / `topology_normal` | 構成図 (リンク名と運ぶモデル数 / 各方式の役割) |

凡例は「多段の連合学習」と、`_normal` 付きは「通常の連合学習」、無印は「flat FL」。`link_mb_per_round.png`、`accuracy*.png`、`r300_link_traffic.*` は途中の版。

## 作り方

```bash
source ~/Documents/Dev/hfl_env.sh
O="$(pwd -W)/compare/20261125_summary"
"$HFL_PYTHON" compare/20261125_summary/analyze_20261125.py "$(pwd -W)" "$O"   # CSV と summary.txt の元
"$HFL_PYTHON" compare/20261125_summary/r300_traffic_figs.py "$O" 通常の連合学習 _normal
"$HFL_PYTHON" compare/20261125_summary/r300_figs.py "$O" 通常の連合学習 _normal
"$HFL_PYTHON" compare/20261125_summary/topology_fig.py "$O" 通常の連合学習
```

## 注意 (データの扱い)

- **通信量は学習の通信だけ。** サンプラーは親の Flower アドレス:ポートへの TCP 接続だけを数える (SSH・監視ページ・同じ Jetson 内は除外)。
- **r15 は同じ run-id で複数回起動されている** (HFL 5 回、flat 2 回)。リンク累計は起動をまたいで足されるのに、`scripts/compare_runs.py` は最後の起動のラウンド数で割るため、そのままの出力 (`compare/hfl-20261125-r15_vs_flat-20261125-r15/`) は誤り。`analyze_20261125.py` は全起動の round_start 数で割り直している (補正後は r300 と一致: 2.17 倍)。
- **flat-r300 はラウンド 21 で停止。** edge_01・leaf_01・leaf_03 の結果が届かず Global が `expected at least 6 results, got 3` で exit=1。原因は未調査。累計にはラウンド 21 の途中分が入るので、round_start 数 (21) で割っている (edge_01・leaf_01 の上りは理論値より 2〜3% 小さい)。
- **当日はノードの時計が最大約 48 分ずれていた** (回収時の `clock_offsets.json` は回収日の値)。そのため「ラウンド N 時点の累計」を時刻から読むことはできず、20 ラウンドの総量は 1 ラウンドあたり × 20 で出している (起動時の余分な通信は無いことを r15/r300 の一致で確認)。
