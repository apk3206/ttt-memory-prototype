"""Matched single-device TTT/attention pilot. Run from the bundle root."""
import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.ttt.models.attention_baseline import build_model
from src.ttt.training.checkpointing import capture_rng_state, restore_rng_state
from src.ttt.training.optim import build_optimizer
from src.ttt.training.train import cosine_lr
from src.ttt.utils.config import load_config
from src.ttt.utils.seed import set_seed


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_atomic(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def windows(tokens, ids, length, device):
    starts = np.asarray(ids, dtype=np.int64) * length
    arr = np.stack([np.asarray(tokens[s:s + length + 1], dtype=np.int64) for s in starts])
    return torch.from_numpy(arr).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["attn", "ttt"], required=True)
    p.add_argument("--override", default="configs/pilot_single_gpu.yaml")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-windows", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compile-mode", choices=['none', 'default', 'reduce-overhead'], default='none')
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.eval_windows) < 1:
        p.error("steps, eval-every and eval-windows must be positive")
    cfg = load_config("configs/baseline_attn.yaml" if args.model == "attn" else
                      "configs/ttt_linear.yaml", args.override)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    set_seed(args.seed)
    length, batch, accum = cfg.train.seq_len, cfg.train.batch_size, cfg.train.grad_accum
    train = np.load(cfg.data.train_path, mmap_mode="r")
    val = np.load(cfg.data.val_path, mmap_mode="r")
    ntrain, nval = (len(train) - 1) // length, (len(val) - 1) // length
    if min(ntrain, nval) < 1:
        raise ValueError("Data too short for sequence length")
    val_ids = np.random.default_rng(12345).choice(nval, min(nval, args.eval_windows), replace=False)
    spec = {"model": asdict(cfg.model), "train": asdict(cfg.train), "seed": args.seed,
            "steps": args.steps, "eval_every": args.eval_every, "eval_windows": args.eval_windows,
            "train_sha256": file_hash(cfg.data.train_path), "val_sha256": file_hash(cfg.data.val_path),
            "tokenizer_sha256": file_hash(cfg.data.tokenizer_path)}
    # Normalize tuples for comparison after serialization.
    spec = json.loads(json.dumps(spec))
    if args.compile_mode != 'none':
        spec['compile_mode'] = args.compile_mode
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "last.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError("Run exists. Choose a new --out or explicitly use --resume.")
    model = build_model(cfg.model).to(device)
    optimizer = build_optimizer(model, name=cfg.train.optimizer, lr=cfg.train.lr,
                                weight_decay=cfg.train.weight_decay, betas=cfg.train.betas)
    use_amp = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    start, best = 0, float("inf")
    if args.resume:
        blob = torch.load(latest, map_location="cpu", weights_only=False)
        if blob["spec"] != spec:
            raise ValueError("Resume configuration or data changed")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        scaler.load_state_dict(blob["scaler"])
        start, best = blob["step"], blob["best_val_loss"]
        restore_rng_state(blob["rng"])
    (args.out / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    forward_model = model if args.compile_mode == 'none' else torch.compile(model, mode=args.compile_mode)
    def save(step, path):
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "best_val_loss": best,
                     "rng": capture_rng_state(), "spec": spec}, path)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total, count = 0.0, 0
        for j in range(0, len(val_ids), batch):
            x = windows(val, val_ids[j:j + batch], length, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = forward_model(x[:, :-1])
            total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                     x[:, 1:].reshape(-1), reduction="sum").item()
            count += x[:, 1:].numel()
        model.train()
        return total / count

    # Identical deterministic window order for both architectures, including on resume.
    perm_epoch, perm = -1, None
    model.train()
    t0 = time.perf_counter()
    for step in range(start, args.steps):
        optimizer.zero_grad(set_to_none=True)
        lr = cosine_lr(step, args.steps, max(1, int(args.steps * cfg.train.warmup_ratio)),
                       cfg.train.lr, cfg.train.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = 0.0
        for micro in range(accum):
            ids = []
            for k in range(batch):
                absolute = (step * accum + micro) * batch + k
                epoch, index = divmod(absolute, ntrain)
                if epoch != perm_epoch:
                    perm = np.random.default_rng(args.seed + epoch).permutation(ntrain)
                    perm_epoch = epoch
                ids.append(perm[index])
            x = windows(train, ids, length, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = forward_model(x[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       x[:, 1:].reshape(-1))
            loss_sum += loss.detach().item() / accum
            scaler.scale(loss / accum).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < old_scale
        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            val_loss = evaluate()
            row = {"step": done, "tokens_seen": done * batch * accum * length,
                   "train_loss_last_step": loss_sum, "val_loss": val_loss,
                   "val_ppl": math.exp(min(val_loss, 20)), "lr": lr,
                   "last_step_skipped": skipped, "elapsed_seconds": time.perf_counter() - t0,
                   "params": sum(p.numel() for p in model.parameters())}
            if not math.isfinite(val_loss):
                raise RuntimeError("Non-finite validation loss")
            if val_loss < best:
                best = val_loss
                save(done, args.out / "best.pt")
            save(done, latest)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
