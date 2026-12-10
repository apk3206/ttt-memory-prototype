"""Unified config-driven training entry point for Attention baseline and Vanilla TTT-Linear."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from ..data.dataset import EpochChunks
from ..eval.eval_loss import evaluate
from ..models.attention_baseline import build_model
from ..utils.config import load_config
from ..utils.logging import append_jsonl, append_results_csv
from ..utils.seed import set_seed
from .checkpointing import find_run_ckpt, load_ckpt, save_ckpt
from .optim import build_optimizer


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def pick_amp(device: torch.device, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if device.type != "cuda":
        return "off"
    major, _ = torch.cuda.get_device_capability(device)
    return "bf16" if major >= 8 else "fp16"


def cosine_lr(step: int, total: int, warmup: int, peak: float, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * min_ratio + 0.5 * peak * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", type=Path, default=None, help="Optional hardware config (e.g. configs/kaggle_2xT4.yaml)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-csv", type=Path, default=Path("experiments/results.csv"))
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap for smoke/debug runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.override)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.train.grad_accum = args.grad_accum
    out_dir = args.out or Path(cfg.out_dir)

    set_seed(cfg.train.seed)
    device = pick_device(args.device)
    amp = pick_amp(device, cfg.train.amp)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp, torch.float32)

    cfg.model.max_seq_len = max(cfg.model.max_seq_len, cfg.train.seq_len)
    model = build_model(cfg.model).to(device)
    optimizer = build_optimizer(
        model,
        name=cfg.train.optimizer,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=cfg.train.betas,
    )
    scaler = GradScaler("cuda", enabled=amp == "fp16")

    train_set = EpochChunks(cfg.data.train_path, cfg.train.seq_len)
    val_loader = None
    if Path(cfg.data.val_path).exists():
        val_set = EpochChunks(cfg.data.val_path, cfg.train.seq_len)
        val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, shuffle=False, drop_last=True)

    steps_per_epoch = max(len(train_set) // cfg.train.batch_size, 1)
    opt_steps_per_epoch = max(steps_per_epoch // cfg.train.grad_accum, 1)
    total_opt_steps = opt_steps_per_epoch * cfg.train.epochs
    warmup = max(int(total_opt_steps * cfg.train.warmup_ratio), 50)

    start_step = 0
    start_epoch = 0
    resume_path = args.resume or find_run_ckpt(out_dir)
    if resume_path and Path(resume_path).exists():
        blob = load_ckpt(resume_path, map_location=device)
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        start_step = int(blob["step"]) + 1
        start_epoch = int(blob.get("epoch", 0))
        print(f"Resumed {resume_path} at step={start_step} epoch={start_epoch}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    print(
        f"params={model.param_count():,} mixer={cfg.model.mixer} pos={cfg.model.pos_encoding} "
        f"device={device} amp={amp} epochs={cfg.train.epochs} out={out_dir}",
        flush=True,
    )

    t0 = time.time()
    global_step = start_step
    last_val: dict[str, float] | None = None
    model.train()

    for epoch in range(start_epoch, cfg.train.epochs):
        loader = DataLoader(
            train_set,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.train.num_workers,
        )
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for batch in loader:
            batch = batch.to(device)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp != "off"):
                loss = model.loss(batch) / cfg.train.grad_accum
            if amp == "fp16":
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum += 1
            if accum < cfg.train.grad_accum:
                continue

            lr = cosine_lr(global_step, total_opt_steps, warmup, cfg.train.lr, cfg.train.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if amp == "fp16":
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            if amp == "fp16":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0

            if global_step % 100 == 0:
                append_jsonl(log_path, {"epoch": epoch, "step": global_step, "split": "train", "loss": float(loss.item() * cfg.train.grad_accum), "lr": lr})
            if global_step % 500 == 0 and val_loader is not None:
                last_val = evaluate(model, val_loader, device, cfg.train.eval_batches)
                append_jsonl(log_path, {"epoch": epoch, "step": global_step, "split": "val", **last_val})
                print(f"eval step={global_step:06d} val_loss={last_val['loss']:.4f} val_ppl={last_val['ppl']:.2f}", flush=True)
            if global_step > 0 and global_step % 1000 == 0:
                save_ckpt(out_dir / "last.pt", model, optimizer, global_step, epoch)

            global_step += 1
            if args.max_steps is not None and global_step >= args.max_steps:
                break

        save_ckpt(out_dir / "last.pt", model, optimizer, global_step, epoch + 1)
        if args.max_steps is not None and global_step >= args.max_steps:
            break

    if val_loader is not None:
        last_val = evaluate(model, val_loader, device, cfg.train.eval_batches)
        append_jsonl(log_path, {"epoch": cfg.train.epochs, "step": global_step, "split": "val", **last_val})
        if args.log_csv:
            gpu_hours = (time.time() - t0) / 3600.0
            run_name = args.run_name or f"{cfg.model.mixer}_{model.param_count() // 1_000_000}M_seed{cfg.train.seed}"
            append_results_csv(
                args.log_csv,
                config=str(args.config),
                seed=cfg.train.seed,
                params=model.param_count(),
                val_loss=last_val["loss"],
                val_ppl=last_val["ppl"],
                gpu_hours=gpu_hours,
                run_name=run_name,
            )


if __name__ == "__main__":
    main()
