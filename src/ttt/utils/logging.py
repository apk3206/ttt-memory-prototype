"""JSONL metric logging and experiments/results.csv tracking."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


RESULTS_HEADER = ["config", "seed", "params", "val_loss", "val_ppl", "gpu_hours", "run_name", "notes"]


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def append_results_csv(
    csv_path: str | Path,
    *,
    config: str,
    seed: int,
    params: int,
    val_loss: float,
    val_ppl: float,
    gpu_hours: float,
    run_name: str,
    notes: str = "",
) -> None:
    """Append one completed run row to experiments/results.csv."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists() or p.stat().st_size == 0
    with p.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(RESULTS_HEADER)
        writer.writerow([config, seed, params, f"{val_loss:.4f}", f"{val_ppl:.2f}", f"{gpu_hours:.2f}", run_name, notes])
