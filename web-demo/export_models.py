"""Export the verified Stage 2 checkpoints for browser inference."""
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from demo.teacher_inference import load_teacher_model


class LastLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, position):
        return self.model(input_ids).index_select(1, position).squeeze(1)


if __name__ == '__main__':
    torch.set_num_threads(2)
    assets = Path(__file__).parent / 'public' / 'models'
    assets.mkdir(parents=True, exist_ok=True)
    for kind in ('attn', 'ttt'):
        model = LastLogits(load_teacher_model(kind, 42, 'cpu')).eval()
        torch.onnx.export(model, (torch.zeros(1, 64, dtype=torch.long), torch.tensor([0])),
                          str(assets / f'{kind}.onnx'), input_names=['input_ids', 'position'],
                          output_names=['logits'], opset_version=17, dynamo=False,
                          external_data=False)
        print('Exported', kind, flush=True)
    shutil.copyfile(ROOT / 'prototype/data/tokenizer/tokenizer.json', assets / 'tokenizer.json')
