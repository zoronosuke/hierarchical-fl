# 中央学習 (ML) vs 通常 FL vs 多段 HFL (20 ラウンド)

2026-11-25 の FL 実験 (`compare/20261125_summary/`、r300) に、通常の機械学習 (中央学習) を加えた 3 方式比較。

## 中央学習の設定

- 各クライアントが FL で使った学習データ (同じ 6 分割: CIFAR-10、dirichlet α=0.5、seed 42) を、**毎ラウンド**同じトポロジーで global へ送る。中継ノードは転送するだけ。サーバからは何も返さない (下り 0)
- 送るデータは生の画素 uint8: 1 枚 3,072 B (32×32×3) + ラベル 1 B = **3,073 B**。TCP などのヘッダは含めない
- サーバだけが全 50,000 枚で学習。1 ラウンド = 全データ 2 エポック (FL の各クライアントと同じ batch 32・SGD lr 0.01・momentum 0.9・weight_decay 1e-4、モデル SimpleCNN)
- 評価は Global と同じテストセット 10,000 枚
- **通信量は計算** (各リンクを通る枚数 × 3,073 B)、**精度はこの PC (CPU) で実際に学習**して測定 (`train.log`、約 35 秒/ラウンド)

## 結果

| | 中央学習 | 通常FL | 多段HFL |
|---|---|---|---|
| 1 ラウンドの通信量 (全リンク、上り+下り) | 313.7 MB | 19.5 MB | 9.1 MB |
| 20 ラウンドの総通信量 | 6,275 MB | 390 MB | 182 MB |
| 中央学習に対する削減 | – | −93.8% | −97.1% |
| テスト精度 ラウンド 10 | 0.741 | 0.717 | 0.718 |
| テスト精度 ラウンド 20 | 0.726 | 0.742 | 0.739 |
| 最高精度 (0〜20) | 0.758 (ラウンド 4) | 0.742 | 0.745 |

- 中央学習の通信量は FL の 16 倍 (通常FL) / 35 倍 (多段HFL)。データ 1 クライアント分 (5,000〜10,000 枚 × 3 KB ≈ 16〜33 MB) がモデル 1 個 (0.757 MB) よりずっと大きいため
- 中央学習は 4 ラウンドで最高 0.758 に届くが、その後は過学習でテスト損失が上がり、0.73〜0.75 で上下する。20 ラウンド時点では 3 方式とも 0.73〜0.74 でほぼ同じ

| リンク (子→親) | 中央学習の枚数 | 中央学習 上り MB/ラウンド |
|---|---|---|
| edge_01→global | 40,796 | 125.4 |
| edge_02→global | 9,204 | 28.3 |
| leaf_01→edge_01 | 24,800 | 76.2 |
| leaf_02→edge_01 | 5,305 | 16.3 |
| leaf_03→leaf_01 | 15,922 | 48.9 |
| leaf_04→leaf_03 | 6,065 | 18.6 |

## ファイル

| ファイル | 内容 |
|---|---|
| `link_up_3way` / `link_down_3way` | リンクごとの 1 ラウンドあたり上り / 下り通信量 (PNG + PDF) |
| `total_20rounds_3way` | 20 ラウンドの総通信量 (上り・下りの積み上げ) |
| `accuracy_3way` | テスト精度 vs ラウンド (0〜20) |
| `accuracy.csv`, `partitions.csv`, `run.json`, `train.log` | 中央学習の記録 (枚数は FL のイベント記録と一致) |
| `link_mb_per_round_3way.csv`, `summary.txt` | 3 方式の通信量の表 |

## 作り方 (リポジトリのルート、Git Bash)

```bash
source ~/Documents/Dev/hfl_env.sh
export PYTHONPATH="$(cygpath -w "$LOCALAPPDATA/hfl-test-deps");$PYTHONPATH"   # flwr-datasets と torch
"$HFL_PYTHON" scripts/centralized_baseline.py --rounds 20 --out compare/20261204_centralized
"$HFL_PYTHON" compare/20261204_centralized/three_way_figs.py
```
