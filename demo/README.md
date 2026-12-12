# Long-Context & Memory-vs-Length Demo

Run end-to-end across all three architectures (Attention Baseline, Vanilla TTT-Linear, and n-gram + TTT Hybrid):

```bash
python demo/long_context_demo.py --seq-lens 128 256 512 1024 --batch-size 1
```

Prints parameter counts, throughput (`tok/s`), and peak GPU VRAM (`peak_gb`) across sequence lengths.
