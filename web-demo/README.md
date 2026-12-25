# TTT Memory Lab web demo

Static, browser-only inference using the Stage 2 seed 42 attention and TTT-Linear checkpoints. The bundled ONNX files use a fixed 64-token input. Prompts are processed locally. The ONNX Runtime Web JavaScript and WASM runtime load from jsDelivr, so an internet connection is required.

## Deploy on Vercel

1. Extract this folder. Create a GitHub repository or copy the folder into your existing repository.
2. In Vercel, choose **Add New → Project** and import the repository.
3. Set **Root Directory** to this folder (`web-demo` if using the research repo). Select **Other** for the framework. The included `vercel.json` sets the output directory to `public`.
4. Deploy. Open the deployment URL and generate a short story. The first request downloads roughly 62 MB of model files.

For local testing, run `python -m http.server 8000 --directory public` from this folder and open http://localhost:8000.

## Rebuild and verify

The export scripts require the research repository, its Python dependencies, PyTorch, ONNX and ONNX Runtime, and the Stage 2 archives. Set `TTT_STAGE2_CHECKPOINT_DIR` to the archive directory if needed. Run `python web-demo/export_models.py` and `python web-demo/verify_export.py` from the research repository root. The verification compares exported logits against PyTorch on short prompts.

## Limitations

The metrics summarize the matched three-seed Stage 2 validation study. The browser demo uses one seed, short context and prefix recomputation. Generation is stochastic at nonzero temperature. It cannot establish long-context performance. The demo links to GitHub Issues for voluntary feedback.

## Credits

TTT-Linear follows the design described in Sun et al., *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (2024). See the research repository's NOTICE.md and LICENSE for attribution and terms.
