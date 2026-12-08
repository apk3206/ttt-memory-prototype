"""Small sanity test for adapting one existing TTT memory on a text chunk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn import functional as F

from tttmem.data import EpochChunks
from tttmem.model import CausalLM


def sequence_loss(model: CausalLM, tokens: torch.Tensor, start: int) -> torch.Tensor:
    """Loss only on targets at/after start, while preserving the left context."""
    logits = model(tokens)
    pred = logits[:, start - 1 : -1].float().reshape(-1, logits.size(-1))
    target = tokens[:, start:].reshape(-1)
    return F.cross_entropy(pred, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/ttt-linear-30m/last.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/tinystories-v2/train.npy"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--query", type=int, default=128)
    parser.add_argument("--block", type=int, default=-1, help="Existing TTT block to adapt; -1 means last block.")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = blob["config"]
    if getattr(cfg, "mixer", None) != "ttt_linear":
        raise RuntimeError(f"Expected a TTT-Linear checkpoint, got mixer={getattr(cfg, 'mixer', '?')}")

    model = CausalLM(cfg).to(device)
    model.load_state_dict(blob["model"])
    model.eval()

    block = args.block if args.block >= 0 else cfg.num_layers - 1
    if not 0 <= block < cfg.num_layers:
        raise ValueError(f"block must be in [0, {cfg.num_layers - 1}]")
    chosen_names = {f"blocks.{block}.mixer.W1", f"blocks.{block}.mixer.b1"}
    chosen = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in chosen_names)
        if name in chosen_names:
            chosen.append(parameter)
    if len(chosen) != 2:
        raise RuntimeError(f"Could not find {sorted(chosen_names)} in checkpoint")

    total = args.context + args.query
    sample = next(iter(EpochChunks(args.data, total))).unsqueeze(0).to(device)
    split = args.context

    with torch.no_grad():
        before = sequence_loss(model, sample, split).item()

    optimizer = torch.optim.SGD(chosen, lr=args.lr)
    optimizer.zero_grad(set_to_none=True)
    support_loss = model.loss(sample[:, :split])
    support_loss.backward()
    optimizer.step()

    with torch.no_grad():
        after = sequence_loss(model, sample, split).item()

    print(f"device={device} block={block} adapted=W1,b1")
    print(f"support_loss={support_loss.item():.4f}")
    print(f"query_loss_before={before:.4f} ppl_before={torch.exp(torch.tensor(before)).item():.2f}")
    print(f"query_loss_after={after:.4f} ppl_after={torch.exp(torch.tensor(after)).item():.2f}")
    print(f"delta_loss={after - before:+.4f} (negative is better)")


if __name__ == "__main__":
    main()
