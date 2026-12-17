# Kaggle Stage 1

1. Create a Kaggle Dataset and upload ttt_kaggle_stage1.zip. Keep the dataset private if desired.
2. Create a Kaggle Notebook. Enable GPU in Settings and add the dataset with Add Input.
3. Open kaggle_stage1.ipynb in a notebook editor or import the separately supplied notebook. Run all cells.
4. The notebook copies the bundle to /kaggle/working and trains attention then TTT on one GPU. No internet installation should be needed on a standard Kaggle GPU image with torch, numpy and PyYAML.
5. Save a notebook version with outputs. Download /kaggle/working/ttt_runs/comparison.csv, metrics.jsonl, spec.json and any checkpoints needed.

Default 250 steps per model, 1,024,000 target tokens each, seed 42. The validation set is a fixed sample of 128 windows. This is a pilot. No held-out test set is included. Increase STEPS only after measuring runtime. Use different seeds for repeats and keep the budget constant. If interrupted, restore the saved run folders to /kaggle/working/ttt_runs before rerunning. Resume requires the same configuration and data. Kaggle sessions can discard unsaved files.

The dataset contains tokenized TinyStories training and validation arrays and the tokenizer. Review the upstream dataset license before redistribution. No weights are included.
