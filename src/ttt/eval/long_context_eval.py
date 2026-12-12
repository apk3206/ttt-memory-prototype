"""Scientifically valid long-context evaluation: stateless vs. stateful sequential windows,
document-boundary resets, token-weighted NLL/PPL, ablations, and synthetic associative recall.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..data.dataset import EpochChunks
from ..models.attention_baseline import build_model
from ..training.checkpointing import load_ckpt
from ..utils.config import load_config


@torch.no_grad()
def loss_by_position(model, loader: DataLoader, device: torch.device, batches: int = 32) -> torch.Tensor:
    """Stateless per-position loss across independent windows (kept for backward compatibility)."""
    was_training = model.training
    model.eval()
    total_loss = None
    count = 0
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        batch = batch.to(device)
        logits = model(batch)[:, :-1]
        targets = batch[:, 1:]
        per_tok = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).view(targets.shape)
        mean_pos = per_tok.mean(dim=0)
        total_loss = mean_pos if total_loss is None else (total_loss + mean_pos)
        count += 1
    if was_training:
        model.train()
    if count == 0 or total_loss is None:
        raise RuntimeError("loss_by_position() received no batches")
    return total_loss / count


@torch.no_grad()
def evaluate_long_sequence(
    model,
    tokens: torch.Tensor,
    *,
    chunk_len: int = 256,
    stateful: bool = True,
    update_memory: bool = True,
    eos_id: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a (batch, total_len) stream in chunks with token-weighted NLL and optional state."""
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tokens = tokens.to(device)
    batch_size, total_len = tokens.shape
    if total_len < 2:
        raise ValueError("tokens must have length >= 2")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    state = model.init_state(batch_size, device=device) if stateful else None
    total_nll = 0.0
    total_tokens = 0
    chunk_reports = []
    pos_offset = 0
    prev_last_logit = None

    for start in range(0, total_len, chunk_len):
        end = min(start + chunk_len, total_len)
        window = tokens[:, start:end]

        max_pos = getattr(model.cfg, "max_seq_len", total_len)
        eff_offset = pos_offset if (stateful and pos_offset + window.shape[1] <= max_pos) else 0

        if stateful:
            logits, state = model(
                window,
                state=state,
                return_state=True,
                pos_offset=eff_offset,
                update_memory=update_memory,
            )
            state = model.detach_state(state)
            if eos_id is not None and state is not None:
                hit_eos = (window == eos_id).any(dim=1)
                if hit_eos.any():
                    state = model.reset_state(state, reset_mask=hit_eos)
        else:
            logits = model(
                window,
                state=None,
                return_state=False,
                pos_offset=0,
                update_memory=update_memory,
            )

        if prev_last_logit is not None:
            shift_logits = torch.cat([prev_last_logit, logits[:, :-1]], dim=1).float()
            shift_targets = window
        else:
            shift_logits = logits[:, :-1].float()
            shift_targets = window[:, 1:]

        prev_last_logit = logits[:, -1:] if stateful else None
        if eos_id is not None and (window == eos_id).any():
            prev_last_logit = None

        if shift_targets.numel() > 0:
            nll_sum = float(
                F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_targets.reshape(-1),
                    reduction="sum",
                ).item()
            )
            n_tok = int(shift_targets.numel())
            total_nll += nll_sum
            total_tokens += n_tok
            chunk_loss = nll_sum / max(n_tok, 1)
            chunk_reports.append({
                "start": start,
                "end": end,
                "tokens": n_tok,
                "loss": chunk_loss,
                "ppl": math.exp(min(chunk_loss, 20.0)),
            })
        pos_offset += window.shape[1]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    agg_loss = total_nll / max(total_tokens, 1)

    if was_training:
        model.train()

    return {
        "stateful": stateful,
        "update_memory": update_memory,
        "total_tokens": total_tokens,
        "chunk_len": chunk_len,
        "val_loss": agg_loss,
        "val_ppl": math.exp(min(agg_loss, 20.0)),
        "latency_ms": elapsed * 1000.0,
        "tokens_per_s": total_tokens / elapsed,
        "peak_gb": peak_gb,
        "chunks": chunk_reports,
    }


@torch.no_grad()
def associative_recall_eval(
    model,
    *,
    vocab_size: int,
    distractor_len: int = 256,
    chunk_len: int = 64,
    trials: int = 8,
    stateful: bool = True,
    update_memory: bool = True,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Synthetic needle-in-a-haystack / key-value associative recall across distractors."""
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Reserve token IDs: [4..vocab-1] for fillers, keys, values
    key_tok = 2
    val_tok = 3
    correct_prob_sum = 0.0
    top1_hits = 0

    for _ in range(trials):
        filler = torch.randint(4, vocab_size, (1, distractor_len), generator=gen)
        # Prompt: [key, val, ...filler..., key] -> expect val
        seq = torch.cat([torch.tensor([[key_tok, val_tok]]), filler, torch.tensor([[key_tok]])], dim=1).to(device)
        state = model.init_state(1, device=device) if stateful else None
        last_logits = None
        pos = 0
        for start in range(0, seq.shape[1], chunk_len):
            chunk = seq[:, start : start + chunk_len]
            eff_pos = pos if (stateful and pos + chunk.shape[1] <= model.cfg.max_seq_len) else 0
            if stateful:
                logits, state = model(chunk, state=state, return_state=True, pos_offset=eff_pos, update_memory=update_memory)
                state = model.detach_state(state)
            else:
                logits = model(chunk, state=None, return_state=False, pos_offset=0, update_memory=update_memory)
            last_logits = logits
            pos += chunk.shape[1]

        probs = F.softmax(last_logits[0, -1].float(), dim=-1)
        correct_prob_sum += float(probs[val_tok].item())
        if int(probs.argmax().item()) == val_tok:
            top1_hits += 1

    if was_training:
        model.train()
    return {
        "distractor_len": float(distractor_len),
        "stateful": float(stateful),
        "update_memory": float(update_memory),
        "mean_target_prob": correct_prob_sum / max(trials, 1),
        "top1_accuracy": top1_hits / max(trials, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--context-lens", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.model.max_seq_len = max(cfg.model.max_seq_len, max(args.context_lens) + 16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model).to(device)
    if args.ckpt is not None:
        model.load_state_dict(load_ckpt(args.ckpt, map_location=device)["model"], strict=False)

    val_arr = np.load(cfg.data.val_path, mmap_mode="r")
    results: list[dict[str, Any]] = []
    for ctx_len in args.context_lens:
        if len(val_arr) < ctx_len + 1:
            continue
        stream = torch.from_numpy(np.asarray(val_arr[: ctx_len + 1], dtype=np.int64)).unsqueeze(0)
        for label, stateful, upd in [
            ("stateful", True, True),
            ("stateless", False, True),
            ("no_ttt_update", True, False),
        ]:
            rep = evaluate_long_sequence(
                model,
                stream,
                chunk_len=args.chunk_len,
                stateful=stateful,
                update_memory=upd,
                device=device,
            )
            rep["mode"] = label
            rep["context_len"] = ctx_len
            results.append({k: v for k, v in rep.items() if k != "chunks"})
            print(
                f"ctx={ctx_len:5d} mode={label:14s} loss={rep['val_loss']:.4f} "
                f"ppl={rep['val_ppl']:.2f} tok/s={rep['tokens_per_s']:.1f} peak_gb={rep['peak_gb']:.3f}"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
