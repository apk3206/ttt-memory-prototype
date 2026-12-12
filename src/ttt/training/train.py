"""Unified config-driven training entry point with exact deterministic checkpoint resume."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from ..data.dataset import EpochChunks
from ..eval.eval_loss import evaluate
from ..models.attention_baseline import build_model
from ..utils.config import ExperimentConfig, load_config
from ..utils.logging import append_jsonl, append_results_csv
from ..utils.seed import set_seed
from .checkpointing import find_run_ckpt, load_ckpt, restore_rng_state, save_ckpt
from .optim import build_optimizer


def pick_device(name: str = "auto", local_rank: int = 0) -> torch.device:
    if name == "auto":
        return torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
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


def _build_epoch_perm(dataset_len: int, seed: int, epoch: int) -> list[int]:
    gen = torch.Generator(device="cpu").manual_seed(seed + epoch * 10007)
    return torch.randperm(dataset_len, generator=gen).tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-csv", type=Path, default=Path("experiments/results.csv"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    return parser.parse_args()


def run_training(
    cfg: ExperimentConfig,
    *,
    out_dir: Path,
    resume: Path | None = None,
    device_name: str = "auto",
    run_name: str | None = None,
    log_csv: Path | None = Path("experiments/results.csv"),
    max_steps: int | None = None,
    ckpt_every: int = 1000,
    record_trace: bool = False,
) -> dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    is_main = local_rank == 0

    set_seed(cfg.train.seed + local_rank)
    device = pick_device(device_name, local_rank)
    amp = pick_amp(device, cfg.train.amp)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp, torch.float32)

    cfg.model.max_seq_len = max(cfg.model.max_seq_len, cfg.train.seq_len)
    raw_model = build_model(cfg.model).to(device)
    model = DDP(raw_model, device_ids=[local_rank]) if (is_ddp and device.type == "cuda") else raw_model
    optimizer = build_optimizer(
        raw_model,
        name=cfg.train.optimizer,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=cfg.train.betas,
    )
    scaler = GradScaler("cuda", enabled=amp == "fp16")

    train_set = EpochChunks(cfg.data.train_path, cfg.train.seq_len)
    val_loader = None
    if is_main and cfg.data.val_path and Path(cfg.data.val_path).exists():
        val_set = EpochChunks(cfg.data.val_path, cfg.train.seq_len)
        val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, shuffle=False, drop_last=True)

    steps_per_epoch = max(len(train_set) // (cfg.train.batch_size * world_size), 1)
    opt_steps_per_epoch = max(steps_per_epoch // cfg.train.grad_accum, 1)
    total_opt_steps = opt_steps_per_epoch * cfg.train.epochs
    warmup = max(int(total_opt_steps * cfg.train.warmup_ratio), 50)

    start_step = 0
    start_epoch = 0
    resume_batch_idx = 0
    resume_perm: list[int] | None = None

    resume_path = resume or find_run_ckpt(out_dir)
    if resume_path and Path(resume_path).exists():
        blob = load_ckpt(resume_path, map_location=device)
        if blob.get("world_size", 1) != world_size:
            raise RuntimeError(
                f"Exact resume requires matching world_size ({blob.get('world_size')} != {world_size})."
            )
        if blob.get("batch_size") is not None and blob["batch_size"] != cfg.train.batch_size:
            raise RuntimeError(
                f"Exact resume requires matching batch_size ({blob['batch_size']} != {cfg.train.batch_size})."
            )
        raw_model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        if blob.get("scaler") is not None:
            scaler.load_state_dict(blob["scaler"])
        start_step = int(blob["step"])
        start_epoch = int(blob.get("epoch", 0))
        resume_batch_idx = int(blob.get("batch_idx", 0))
        resume_perm = blob.get("epoch_perm")
        restore_rng_state(blob.get("rng_state"))
        if is_main:
            print(
                f"Resumed {resume_path} at step={start_step} epoch={start_epoch} batch_idx={resume_batch_idx}",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    t0 = time.time()
    global_step = start_step
    last_val: dict[str, float] | None = None
    trace: dict[str, Any] = {"sample_ids": [], "losses": [], "lrs": []}
    model.train()
    pin = device.type == "cuda"

    for epoch in range(start_epoch, cfg.train.epochs):
        epoch_perm = (
            resume_perm
            if (epoch == start_epoch and resume_perm is not None)
            else _build_epoch_perm(len(train_set), cfg.train.seed, epoch)
        )
        # Rank-sharded deterministic slice of epoch_perm
        rank_perm = epoch_perm[local_rank::world_size]
        start_batch = resume_batch_idx if epoch == start_epoch else 0
        start_sample = start_batch * cfg.train.batch_size
        remaining_indices = rank_perm[start_sample:]

        subset = Subset(train_set, remaining_indices)
        dl_gen = torch.Generator(device="cpu").manual_seed(cfg.train.seed + epoch + local_rank)
        loader = DataLoader(
            subset,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=cfg.train.num_workers,
            pin_memory=pin,
            persistent_workers=(cfg.train.num_workers > 0),
            generator=dl_gen,
        )

        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for local_b_idx, batch in enumerate(loader):
            batch_idx = start_batch + local_b_idx
            if record_trace:
                s0 = start_sample + local_b_idx * cfg.train.batch_size
                trace["sample_ids"].extend(rank_perm[s0 : s0 + cfg.train.batch_size])

            batch = batch.to(device, non_blocking=pin)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=amp != "off"):
                logits = model(batch)
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.size(-1)),
                    batch[:, 1:].reshape(-1),
                ) / cfg.train.grad_accum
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
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.train.grad_clip)
            if amp == "fp16":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum = 0

            step_loss = float(loss.item() * cfg.train.grad_accum)
            if record_trace:
                trace["losses"].append(step_loss)
                trace["lrs"].append(lr)

            global_step += 1
            next_batch_idx = batch_idx + 1

            if is_main:
                if global_step % 100 == 0:
                    append_jsonl(log_path, {"epoch": epoch, "step": global_step, "split": "train", "loss": step_loss, "lr": lr})
                if global_step % 500 == 0 and val_loader is not None:
                    last_val = evaluate(raw_model, val_loader, device, cfg.train.eval_batches)
                    append_jsonl(log_path, {"epoch": epoch, "step": global_step, "split": "val", **last_val})
                if ckpt_every > 0 and global_step % ckpt_every == 0:
                    save_ckpt(
                        out_dir / "last.pt",
                        raw_model,
                        optimizer,
                        global_step,
                        epoch,
                        scaler=scaler,
                        batch_idx=next_batch_idx,
                        epoch_perm=epoch_perm,
                        world_size=world_size,
                        batch_size=cfg.train.batch_size,
                        grad_accum=cfg.train.grad_accum,
                    )

            if max_steps is not None and global_step >= max_steps:
                break

        if max_steps is not None and global_step >= max_steps:
            break

        if is_main:
            save_ckpt(
                out_dir / "last.pt",
                raw_model,
                optimizer,
                global_step,
                epoch + 1,
                scaler=scaler,
                batch_idx=0,
                epoch_perm=None,
                world_size=world_size,
                batch_size=cfg.train.batch_size,
                grad_accum=cfg.train.grad_accum,
            )

    if is_main and val_loader is not None:
        last_val = evaluate(raw_model, val_loader, device, cfg.train.eval_batches)
        append_jsonl(log_path, {"epoch": cfg.train.epochs, "step": global_step, "split": "val", **last_val})
        if log_csv is not None:
            gpu_hours = ((time.time() - t0) / 3600.0) * world_size
            r_name = run_name or f"{cfg.model.mixer}_{raw_model.param_count() // 1_000_000}M_seed{cfg.train.seed}"
            append_results_csv(
                log_csv,
                config="runtime",
                seed=cfg.train.seed,
                params=raw_model.param_count(),
                val_loss=last_val["loss"],
                val_ppl=last_val["ppl"],
                gpu_hours=gpu_hours,
                run_name=r_name,
            )

    return {
        "model": raw_model,
        "optimizer": optimizer,
        "global_step": global_step,
        "last_val": last_val,
        "trace": trace,
    }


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
    run_training(
        cfg,
        out_dir=out_dir,
        resume=args.resume,
        device_name=args.device,
        run_name=args.run_name,
        log_csv=args.log_csv,
        max_steps=args.max_steps,
        ckpt_every=args.ckpt_every,
    )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
