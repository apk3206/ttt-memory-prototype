"""Measure CUDA training steps without validation or checkpoint I/O."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.ttt.models.attention_baseline import build_model
from src.ttt.training.optim import build_optimizer
from src.ttt.utils.config import load_config
from src.ttt.utils.seed import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['attn', 'ttt'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--compile-mode', choices=['none', 'default', 'reduce-overhead'], default='none')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for GPU profiling')
    if args.iterations < 2 or args.warmup < 1:
        p.error('Use at least two iterations and one warmup')
    if args.batch < 1 or args.accumulation < 1 or args.batch * args.accumulation != 16:
        p.error('Batch times accumulation must equal 16')
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    cfg = load_config('configs/baseline_attn.yaml' if args.model == 'attn' else 'configs/ttt_linear.yaml',
                      'configs/pilot_single_gpu.yaml')
    model = build_model(cfg.model).cuda().train()
    cfg.train.batch_size, cfg.train.grad_accum = args.batch, args.accumulation
    forward_model = model if args.compile_mode == 'none' else torch.compile(model, mode=args.compile_mode)
    opt = build_optimizer(model, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, betas=cfg.train.betas)
    scaler = torch.amp.GradScaler('cuda')
    data = np.load(cfg.data.train_path, mmap_mode='r')
    length = cfg.train.seq_len
    # Same 16 sequences in the same order for every microbatch configuration.
    x = torch.tensor(np.stack([np.array(data[i*length:i*length+length+1], dtype=np.int64)
                              for i in range(16)]), device='cuda')
    skipped_steps = []

    def step(detail=False):
        times = {}
        def phase(name, fn):
            if detail:
                torch.cuda.synchronize()
                start = time.perf_counter()
            with torch.profiler.record_function(name):
                value = fn()
            if detail:
                torch.cuda.synchronize()
                times[name] = times.get(name, 0) + time.perf_counter() - start
            return value
        opt.zero_grad(set_to_none=True)
        for micro in range(cfg.train.grad_accum):
            batch = x[micro*args.batch:(micro+1)*args.batch]
            def forward():
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = forward_model(batch[:, :-1])
                    return F.cross_entropy(logits.float().reshape(-1, cfg.model.vocab_size),
                                           batch[:, 1:].reshape(-1)) / cfg.train.grad_accum
            loss = phase('forward_and_loss', forward)
            phase('backward', lambda: scaler.scale(loss).backward())
        def update():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped_steps.append(scaler.get_scale() < old_scale)
        phase('optimizer', update)
        return times

    torch.cuda.synchronize()
    warmup_start = time.perf_counter()
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_start
    skipped_steps.clear()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    measured_skips = sum(skipped_steps)
    phases = [step(detail=True) for _ in range(3)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True, profile_memory=True) as prof:
        step()
        step()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(args.out / 'trace.json'))
    (args.out / 'operators.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=40))
    median = float(np.median(durations))
    result = dict(model=args.model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        compile_mode=args.compile_mode, warmup_including_compile_seconds=warmup_seconds,
        measured_skipped_optimizer_steps=measured_skips,
        cuda=torch.version.cuda, python=platform.python_version(), precision='fp16 autocast with GradScaler',
        batch=cfg.train.batch_size, accumulation=cfg.train.grad_accum, length=cfg.train.seq_len,
        median_step_seconds=median, step_seconds=durations,
        tokens_per_second=cfg.train.batch_size * cfg.train.grad_accum * cfg.train.seq_len / median,
        peak_allocated_bytes=peak,
        phase_seconds={k:float(np.median([r[k] for r in phases])) for k in phases[0]},
        note='Fresh random model, repeated real-data batch resident on GPU. Phase measurements synchronize separately. Excludes data transfer, evaluation and disk writes. Trace overhead is excluded from timings.')
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
