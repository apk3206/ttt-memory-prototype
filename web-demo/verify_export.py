"""Compare exported logits to PyTorch on several short prompts."""
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.teacher_inference import load_teacher_model, load_tokenizer

torch.set_num_threads(2)
tokenizer = load_tokenizer()
for kind in ("attn", "ttt"):
    model = load_teacher_model(kind, 42, "cpu")
    session = ort.InferenceSession(str(Path(__file__).parent / "public/models" / f"{kind}.onnx"),
                                   providers=["CPUExecutionProvider"])
    for prompt in ("Once upon a time, a little girl", "The dog ran home.", "A big tree"):
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        data = np.zeros((1, 64), dtype=np.int64)
        data[0, :len(ids)] = ids
        position = np.array([len(ids)-1], dtype=np.int64)
        with torch.inference_mode():
            expected = model(torch.tensor(data))[0, len(ids)-1].numpy()
        actual = session.run(["logits"], {"input_ids": data, "position": position})[0][0]
        error = float(np.max(np.abs(expected-actual)))
        print(kind, repr(prompt), "max absolute error", error, flush=True)
        if not np.allclose(expected, actual, atol=0.003, rtol=0.003):
            raise AssertionError("Export differs from PyTorch")
