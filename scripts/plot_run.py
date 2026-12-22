"""Plot training loss, validation loss, learning rate, and throughput from metrics.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MyGPT training curves.")
    parser.add_argument("--metrics", type=Path, required=True, help="Path to metrics.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (defaults next to metrics.jsonl)")
    args = parser.parse_args()

    records = []
    with open(args.metrics, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"No records found in {args.metrics}")

    steps = [r["step"] for r in records]
    train_step_loss = [r["train_step_loss"] for r in records]
    eval_points = [(r["step"], r["val_loss"], r.get("train_loss")) for r in records if "val_loss" in r]
    lrs = [r["lr"] for r in records]
    tps = [r["tok_per_sec"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. Loss curves
    axes[0].plot(steps, train_step_loss, alpha=0.45, label="train (step)")
    if eval_points:
        es, ev, et = zip(*eval_points)
        if all(x is not None for x in et):
            axes[0].plot(es, et, marker="o", markersize=3, label="train (eval)")
        axes[0].plot(es, ev, marker="o", markersize=3, label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. Learning rate
    axes[1].plot(steps, lrs, color="tab:orange")
    axes[1].set_title("Learning Rate Schedule")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("LR")
    axes[1].grid(alpha=0.3)

    # 3. Throughput
    axes[2].plot(steps, tps, color="tab:green")
    axes[2].set_title("Throughput")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Tokens / sec")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_path = args.out or args.metrics.with_name("training_curves.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
