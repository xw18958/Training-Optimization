# Qwen2.5-1.5B single-GPU short test: reproduction

GPU 0 of the server, PyTorch 2.11, CUDA 12.8, BF16 and the existing FlashOptim CUDA Graph patch. Inputs: the official model, config.json, tokenizer.json and Tiny Shakespeare's input.txt. Checksums of the model and text are in the [run record](../codex_results/gate_trials.json). The script verifies the model's SHA-256.

Run from `<WORK_DIR>` (this repository), with DATA pointing at the folder that holds the files above.

```bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/sota-deps/tmp/flash-replay.2oKzsD:$PWD/upstream:$PWD/sota-deps/python"
export TMPDIR="$PWD/sota-deps/tmp" TRITON_CACHE_DIR="$PWD/sota-deps/tmp/triton" XDG_CACHE_HOME="$PWD/sota-deps/tmp"
py=<VENV>/bin/python
"$py" -B extended_fusion.py > fusion_checks.json
"$py" -B short_fusion_study.py --quality-dir "$DATA" --out gate_trials.json
"$py" -B short_fusion_study.py --quality-dir "$DATA" --modes current attention_tied_gate --deterministic --rounds 1 --out gate_exact.json
"$py" -B linear_cost.py > linear_cost.json
"$py" -B report_fusion.py
```

Each configuration restores the pretrained weights on its own and takes the same 23 training batches: 3 warm-up steps, then 20 timed steps. The data are placed on the GPU in advance. Timing covers copying each batch into the graph's input buffers, forward, backward, update and synchronization. Compilation, graph capture and validation are recorded separately. Peak memory is PyTorch's peak allocation for training tensors, including warm-up and excluding validation. The two rounds run in opposite orders, and the mean of the two is reported.

- A is the previous fastest Qwen training configuration.
- B adds tiled gradient + AdamW fusion for the QKV and output projections.
- C merges the output gradient of the shared vocabulary with the input-lookup gradient. Repeated tokens are accumulated in their original order, and each vocabulary tile is updated as soon as it is done. The vocabulary is scheduled in groups of 4 row tiles with a pipeline depth of 3.
- D tunes the gradient-update kernel of the gate/up projection on its own, so adjacent columns of the same row tile are scheduled together, and the pipeline depth goes from 4 to 3.

A separate deterministic check compares the SHA-256 of all weights, the per-step training loss and the loss on eight held-out batches. linear_cost.py replays dense matrix multiplications of the same sizes with preallocated output buffers, only to locate the bottleneck.
