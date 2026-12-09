"""中央学習 (通常の ML) のベースライン: FL と同じ 6 分割の学習データをサーバに集めて学習する。

FL (多段 HFL / 通常 FL) との比較用。各クライアントの学習データ (FL と同じ partition) を
1 つに結合し、サーバ 1 台だけで学習する。1 ラウンド = 全データを training.epochs 回
(FL の各クライアントと同じエポック数・batch・optimizer)。各ラウンド後に Global と同じ
テストセットで評価する。通信量はここでは測らない (compare/ 側でデータ枚数から計算する)。

    python scripts/centralized_baseline.py --rounds 20 --out compare/20261204_centralized

出力: accuracy.csv (round, accuracy, loss, train_loss, elapsed_s)、partitions.csv
(client_id, partition_id, num_examples)、run.json (設定と環境)。
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

from src.core.training import evaluate_model, train_one_epoch  # noqa: E402
from src.data.loader import load_partition, load_test_data  # noqa: E402
from src.models.nets import create_model  # noqa: E402
from src.utils.config import load_yaml, resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--profile",
        default="config/jetson-flat",
        help="data_partition (topology.yaml) と model/dataset (global.yaml) を読む profile",
    )
    p.add_argument("--defaults", default="config/defaults.yaml", help="training 設定")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="結果を書くディレクトリ")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    profile = ROOT / args.profile
    topology = load_yaml(profile / "topology.yaml")
    global_cfg = load_yaml(profile / "global.yaml")
    defaults = load_yaml(ROOT / args.defaults)
    part = topology["data_partition"]
    train_cfg = defaults["training"]
    dataset = global_cfg["dataset"]["name"]
    device = resolve_device(defaults.get("device", "auto"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # FL と同じ分割をクライアントごとに読み、枚数を記録してから結合する
    partitions = []
    datasets = []
    for client_id, pid in sorted(part["assignments"].items(), key=lambda kv: kv[1]):
        loader = load_partition(
            dataset,
            pid,
            part["total_partitions"],
            part["method"],
            part.get("params"),
            batch_size=train_cfg["batch_size"],
        )
        datasets.append(loader.dataset)
        partitions.append(
            {"client_id": client_id, "partition_id": pid, "num_examples": len(loader.dataset)}
        )
        print(f"[data] {client_id} (partition {pid}): {len(loader.dataset)} examples", flush=True)
    with open(out / "partitions.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["client_id", "partition_id", "num_examples"])
        w.writeheader()
        w.writerows(partitions)
    trainloader = DataLoader(
        ConcatDataset(datasets), batch_size=train_cfg["batch_size"], shuffle=True
    )
    testloader = load_test_data(dataset, global_cfg["dataset"].get("test_batch_size", 128))
    print(
        f"[data] train {len(trainloader.dataset)} / test {len(testloader.dataset)} examples",
        flush=True,
    )

    model = create_model(global_cfg["model"]["name"], global_cfg["model"].get("num_classes", 10))
    num_params = sum(p.numel() for p in model.parameters())
    run_info = {
        "profile": args.profile,
        "dataset": dataset,
        "model": global_cfg["model"]["name"],
        "num_params": num_params,
        "training": train_cfg,
        "rounds": args.rounds,
        "seed": args.seed,
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "host": platform.node(),
        "partitions": partitions,
    }
    (out / "run.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    t0 = time.time()
    loss, acc, _ = evaluate_model(model, testloader, device)
    rows.append({"round": 0, "accuracy": acc, "loss": loss, "train_loss": "", "elapsed_s": 0.0})
    print(f"[round 0] accuracy={acc:.4f} loss={loss:.4f}", flush=True)
    for rnd in range(1, args.rounds + 1):
        train_loss = 0.0
        for _ in range(train_cfg["epochs"]):
            train_loss, _ = train_one_epoch(
                model,
                trainloader,
                device,
                lr=train_cfg["learning_rate"],
                optimizer_name=train_cfg.get("optimizer", "sgd"),
                momentum=train_cfg.get("momentum", 0.9),
                weight_decay=train_cfg.get("weight_decay", 0.0001),
            )
        loss, acc, _ = evaluate_model(model, testloader, device)
        elapsed = time.time() - t0
        rows.append(
            {
                "round": rnd,
                "accuracy": acc,
                "loss": loss,
                "train_loss": train_loss,
                "elapsed_s": round(elapsed, 1),
            }
        )
        print(
            f"[round {rnd}] accuracy={acc:.4f} loss={loss:.4f} train_loss={train_loss:.4f} "
            f"elapsed={elapsed:.0f}s",
            flush=True,
        )
        with open(out / "accuracy.csv", "w", newline="", encoding="utf-8") as fp:  # 途中でも残す
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
