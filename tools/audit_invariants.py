"""CPU diagnostics for causal and streaming equivalence. Run from the repository root."""
from dataclasses import replace
import json
import torch
from src.ttt.models.attention_baseline import build_model
from src.ttt.utils.config import ModelConfig


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    cfg = ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_layers=2, num_heads=4, max_seq_len=128, dropout=0.0,
                      mixer="ttt_linear", ttt_mini_batch=8)
    tokens = torch.randint(0, 64, (2, 32))
    results = {}
    for selective in (False, True):
        torch.manual_seed(42)
        model = build_model(replace(cfg, ttt_selective=selective)).eval()
        changed = tokens.clone()
        changed[:, 5:8] = (changed[:, 5:8] + 17) % 64
        full = model(tokens)
        future = model(changed)
        _, state = model(tokens[:, :13], return_state=True)
        tail, _ = model(tokens[:, 13:], state=state, return_state=True, pos_offset=13)
        _, aligned = model(tokens[:, :16], return_state=True)
        tail_aligned, _ = model(tokens[:, 16:], state=aligned, return_state=True, pos_offset=16)
        results[str(selective)] = {
            "future_change_prefix_max_abs": (full[:, :5] - future[:, :5]).abs().max().item(),
            "unaligned_tail_max_abs": (full[:, 13:] - tail).abs().max().item(),
            "aligned_tail_max_abs": (full[:, 16:] - tail_aligned).abs().max().item(),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
