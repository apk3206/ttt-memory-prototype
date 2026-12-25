"""Compare microbatching and compilation with an eager batch-4 reference."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import load_config
from src.ttt.utils.seed import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['attn', 'ttt'], required=True)
    p.add_argument('--batch', type=int, choices=[4, 8, 16], required=True)
    p.add_argument('--compile-mode', choices=['none', 'default', 'reduce-overhead'], default='none')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    set_seed(42)
    cfg = load_config('configs/baseline_attn.yaml' if args.model == 'attn' else 'configs/ttt_linear.yaml',
                      'configs/pilot_single_gpu.yaml')
    base = build_model(cfg.model).to(args.device).eval()
    candidate = copy.deepcopy(base)
    data = np.load(cfg.data.train_path, mmap_mode='r')
    length = cfg.train.seq_len
    x = torch.tensor(np.stack([np.array(data[i*length:i*length+length+1], dtype=np.int64)
                              for i in range(16)]), device=args.device)
    def run(model, batch, mode):
        model.zero_grad(set_to_none=True)
        forward = model if mode == 'none' else torch.compile(model, mode=mode)
        outputs, loss_total = [], 0.0
        for start in range(0, 16, batch):
            current = x[start:start+batch]
            with torch.autocast(args.device, dtype=torch.float16, enabled=args.device == 'cuda'):
                logits = forward(current[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.model.vocab_size),
                                       current[:, 1:].reshape(-1)) * (batch / 16)
            outputs.append(logits.detach().float().cpu())
            loss.backward()
            loss_total += loss.detach().item()
        gradients = torch.cat([v.grad.detach().float().cpu().flatten() for v in model.parameters() if v.grad is not None])
        return torch.cat(outputs), loss_total, gradients
    a, la, ga = run(base, 4, 'none')
    b, lb, gb = run(candidate, args.batch, args.compile_mode)
    relative = lambda u, v: float(torch.linalg.vector_norm(u-v) / torch.linalg.vector_norm(u).clamp_min(1e-12))
    result = dict(model=args.model, batch=args.batch, compile_mode=args.compile_mode,
                  reference_loss=la, candidate_loss=lb, loss_abs_error=abs(la-lb),
                  logits_relative_l2=relative(a,b), gradients_relative_l2=relative(ga,gb),
                  note='Dropout disabled, gradients enabled, identical weights and 16 sequences. This checks numerics, not final training quality.',
                  thresholds=dict(loss_abs=0.005, logits_relative_l2=0.02, gradients_relative_l2=0.05))
    result['passed'] = bool(torch.isfinite(b).all() and torch.isfinite(gb).all()
                            and result['loss_abs_error'] <= 0.005
                            and result['logits_relative_l2'] <= 0.02
                            and result['gradients_relative_l2'] <= 0.05)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise RuntimeError('Numerical parity failed. Inspect the saved measurements before benchmarking.')


if __name__ == '__main__':
    main()
