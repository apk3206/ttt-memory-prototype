"""CPU smoke test: one forward/backward for attn and TTT-Linear mixers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tttmem.config import ModelConfig
from tttmem.model import CausalLM


def run(mixer: str) -> None:
    cfg = ModelConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_layers=2, num_heads=4, mixer=mixer, ttt_mini_batch=8, max_seq_len=64)
    model = CausalLM(cfg)
    tokens = torch.randint(0, 128, (2, 24))
    loss = model.loss(tokens)
    loss.backward()
    print(f"{mixer}: params={model.param_count()} loss={loss.item():.4f}")


if __name__ == "__main__":
    run("attn")
    run("ttt_linear")
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_layers=1,
        num_heads=4,
        mixer="ttt_linear",
        ttt_mini_batch=8,
        max_seq_len=32,
        ttt_selective=True,
    )
    model = CausalLM(cfg)
    tokens = torch.randint(0, 128, (1, 20))
    loss = model.loss(tokens)
    loss.backward()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        scores = mixer.importance(model.embed(tokens))
        write = torch.softmax(scores.squeeze(-1), dim=-1)
    if not torch.allclose(write.sum(-1), torch.ones(1), atol=1e-4):
        raise SystemExit("selective write must sum to 1 over the sequence chunk scores")
    print(f"selective write max={write.max().item():.3f} keep={torch.sigmoid(mixer.keep_logit).mean().item():.3f}")
    full = CausalLM(ModelConfig(mixer="ttt_linear"))
    print(f"ttt_linear 30M config params={full.param_count():,}")
    if full.param_count() < 30_000_000:
        raise SystemExit("30M TTT-Linear config is under the matched-size gate")
    print("ok")
