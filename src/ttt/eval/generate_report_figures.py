"""Phase 3 (Week 5): Generate report figures in docs/report/ from results.csv and metrics.jsonl."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_val_curve(jsonl_path: Path) -> tuple[list[int], list[float]]:
    steps, losses = [], []
    if not jsonl_path.exists():
        return steps, losses
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "val":
            steps.append(int(row["step"]))
            losses.append(float(row["loss"]))
    return steps, losses


def main() -> None:
    out_dir = Path("docs/report")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validation loss curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    curves = [
        ("Attention Baseline (30M)", Path("prototype/checkpoints/baseline-30m/metrics.jsonl")),
        ("Vanilla TTT-Linear (30M)", Path("checkpoints/ttt_linear_30m/metrics.jsonl")),
    ]
    for label, path in curves:
        steps, losses = load_val_curve(path)
        if steps:
            ax.plot(steps, losses, label=label, linewidth=2)
    ax.set_title("Validation Loss Across Training (TinyStories-v2, ~31M Params)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Validation Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "val_loss_curves.png", dpi=150)
    plt.close(fig)

    # 2. Final model comparison bar chart (PPL) from experiments/results.csv
    results_path = Path("experiments/results.csv")
    if results_path.exists():
        names, ppls = [], []
        with results_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                names.append(row["config"].replace("configs/", "").replace(".yaml", ""))
                ppls.append(float(row["val_ppl"]))
        if names:
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(names, ppls, color=["#4c72b0", "#55a868", "#c44e52"][: len(names)])
            ax.bar_label(bars, fmt="%.2f", padding=3)
            ax.set_title("Best Validation Perplexity by Architecture (Lower is Better)")
            ax.set_ylabel("Validation Perplexity (PPL)")
            ax.set_ylim(0, max(ppls) * 1.2)
            ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / "model_comparison_ppl.png", dpi=150)
            plt.close(fig)

    print("Saved figures to", out_dir)


if __name__ == "__main__":
    main()
