"""Check Stage 1 evidence without unpickling checkpoints."""
import argparse
import json
import math
from pathlib import Path
import pickletools
import zipfile


def checkpoint_fields(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        ops = list(pickletools.genops(z.read(name)))
    fields = {}
    for i, (op, arg, _) in enumerate(ops[:-1]):
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE") and arg in (
                "step", "best_val_loss", "mixer"):
            j = i + 1
            while ops[j][0].name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                j += 1
            next_op, value, _ = ops[j]
            if next_op.name in ("BININT", "BININT1", "BININT2", "LONG1",
                                 "BINFLOAT", "BINUNICODE", "SHORT_BINUNICODE"):
                fields.setdefault(arg, value)
    return fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-dir", type=Path)
    args = p.parse_args()
    root = Path("experiments/stage1")
    data = {}
    specs = {}
    for model in ("attention", "ttt"):
        folder = root / model
        specs[model] = json.loads((folder / "spec.json").read_text(encoding="utf-8-sig"))
        rows = [json.loads(s) for s in (folder / "metrics.jsonl").read_text(
            encoding="utf-8-sig").splitlines() if s.strip()]
        assert [r["step"] for r in rows] == [50, 100, 150, 200, 250]
        for r in rows:
            assert abs(math.exp(r["val_loss"]) - r["val_ppl"]) < 1e-5
        data[model] = rows
    for key in ("train", "seed", "steps", "eval_every", "eval_windows",
                "train_sha256", "val_sha256", "tokenizer_sha256"):
        assert specs["attention"][key] == specs["ttt"][key], key
    a, b = data["attention"][-1], data["ttt"][-1]
    print(json.dumps({"attention_final": a, "ttt_final": b,
                      "ttt_minus_attention_nll": b["val_loss"] - a["val_loss"],
                      "elapsed_ratio": b["elapsed_seconds"] / a["elapsed_seconds"]}, indent=2))
    if args.checkpoint_dir:
        for name in ("best.zip", "last.zip", "best (1).zip", "last (1).zip"):
            path = args.checkpoint_dir / name
            print(name, checkpoint_fields(path))


if __name__ == "__main__":
    main()
