# Early experiments: single-GPU MegaTrain (CPU offload) validation

These are the earlier experiments with CPU offload (MegaTrain and others), before the BF16 and FP8 speed-up work.

## Same-condition short test of single-GPU speed-up methods

Whole RTX 4090, the same random initial weights and one fixed 128-token input. Each method warms up for 1 step and times 3 full AdamW updates. Learning rate `1e-5`, weight decay 0, global gradient clipping off.

| Model | Method | Time for 3 steps | Peak PyTorch allocated memory |
| --- | --- | ---: | ---: |
| Qwen2.5-1.5B | Plain PyTorch | 0.325 s | 12.42 GiB |
| Qwen2.5-1.5B | Optimizer offload only | 3.966 s | 6.66 GiB |
| Qwen2.5-1.5B | FlashOptim, INT8 optimizer states | 0.505 s | 9.81 GiB |
| Qwen2.5-1.5B | SlideFormer, FP32 master weights and optimizer states | 9.114 s | 2.18 GiB |
| Qwen3-4B | MegaTrain, fused CPU AdamW | 15.647 s | 3.17 GiB |
| Qwen3-4B | Optimizer offload only | 10.015 s | 16.58 GiB |

FlashOptim's first 4B step hit the short-test time limit, and SlideFormer's 4B run never reached timing. PyLLMQ 0.3.1 loaded CUDA 12.8. With `llmq_nvml_compat.c`, which only handles the PCIe counter state of an older driver, the first BF16 smoke update still timed out, and FP8 never reached timing. [Raw results](../codex_results/sota_training_results.json)

To reproduce, activate `<VENV>` in `<WORK_DIR>` and run the commands below. Dependencies are isolated in `sota-deps/`; SlideFormer uses the officially pinned Liger 0.6.5.

```bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:16:8
export PYTHONPATH="$PWD/upstream:$PWD/sota-deps/slide-compat:$PWD/sota-deps/python"
export PATH="$PWD/sota-deps/python/bin:$PATH" TMPDIR="$PWD/sota-deps/tmp"
export TRITON_CACHE_DIR="$TMPDIR/triton" MAX_JOBS=2
python sota_training.py --model 1.5b --methods native optimizer_offload flashoptim slideformer
python sota_training.py --model 4b --methods megatrain optimizer_offload flashoptim slideformer
```

## 4B training on the whole 4090

No software memory cap in this round. Qwen3-4B with the 4,022,468,096 parameters of its official configuration, the same random initial weights and BF16. Plain training finished its first forward and backward pass and ran out of the whole card's memory at the first AdamW update. Each RAM-offload run warms up for 1 step and then times 3 full-parameter updates.

| Method | Time for 3 steps | Mean per step |
| --- | ---: | ---: |
| Plain PyTorch | OOM at the first AdamW update | — |
| RAM offload, original CPU AdamW | 33.19 s | 11.06 s |
| RAM offload, merged CPU AdamW update | 18.89 s | 6.30 s |

Both RAM-offload runs have the same loss, and peak PyTorch allocated memory is 3.17 GiB. The run uses the existing `<VENV>`, with the other environment variables as below; run `python full_4090_training.py`. [Raw results](../codex_results/full_4090_training.json)

## Training under the same 2.5 GiB memory cap

On the same 4090, three runs with the same PyTorch memory cap, the Qwen2.5-1.5B structure, random initial weights and BF16. Plain PyTorch runs out of memory while loading the weights. Both MegaTrain runs keep the master weights and optimizer states in host RAM and compute layer by layer on the GPU.

| Method | Time for 5 training steps | Peak PyTorch reserved memory |
| --- | ---: | ---: |
| Plain PyTorch | OOM while loading weights | 2.50 GiB |
| RAM offload, original CPU AdamW | 20.07 s | 2.13 GiB |
| RAM offload, merged CPU AdamW update | 12.18 s | 2.13 GiB |

Both RAM-offload runs have the same loss. Run `python low_vram_training.py` in the environment shown below to reproduce. [Raw results](../codex_results/low_vram_training.json)

## MegaTrain speed-up short test

On the same 4090, with the full Qwen2.5-1.5B structure, the same random initial weights and BF16, each run times 5 full-parameter updates. All four runs have the same loss curve.

| Method | Time for 5 steps | Mean per step | Peak PyTorch allocated memory |
| --- | ---: | ---: | ---: |
| Original MegaTrain | 20.50 s | 4.10 s | 1.79 GiB |
| Merged CPU AdamW update | 12.16 s | 2.43 s | 1.79 GiB |
| Merged CPU AdamW update + layer weights cached on the GPU | 11.18 s | 2.24 s | 4.25 GiB |

The benchmark script's `--offload-fused-adam` enables the merged CPU update and `--offload-cache-weights` enables the GPU weight cache; both can be on at once. The cache is updated once per step and reused by forward and backward. See the [raw timings](../codex_results/offload_speedup.json).

## Pretrained Qwen2.5-1.5B

The main experiment uses the official pretrained [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) checkpoint. The PyTorch allocator cap on the 4090 is 5 GiB. The plain baseline tries to put the same FP32 model on the GPU. MegaTrain starts from the same model, runs one FP32 full-parameter AdamW update on a piece of text, and checks the gradients, the change of every parameter tensor and the fixed-batch loss after the update.

The model has 1,543,714,304 parameters. Plain PyTorch runs out of memory while loading the FP32 weights. MegaTrain finishes one update on 32 tokens in 10.49 s; all 338 parameter tensors change, and the loss on the same batch drops from 3.8082 to 1.5856. Peak PyTorch allocated memory is 3.50 GiB and peak reserved memory 4.22 GiB. With a 4 GiB cap, the embedding backward pass runs out of memory. CUDA context and driver overhead are not included. See the [Qwen results](../codex_results/qwen_step_results.json).

Run the commands below on the GPU server to reproduce. The script verifies the SHA-256 of the downloaded weights; the temporary weights live in RAM.

```bash
ssh <user>@<gpu-server>
cd <WORK_DIR>
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env1
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:16:8 PYTHONPATH="$PWD/upstream"
python qwen_step.py --smoke
python qwen_step.py
```

## Early smoke test

On GPU 0 of the server, the PyTorch CUDA allocator cap is set to 128 MiB. The two main runs use the same randomly initialized 25,964,928-parameter Llama, the same batch of synthetic tokens, FP32 and full-parameter AdamW.

| Training method | Updates completed | Peak PyTorch allocated | Peak PyTorch reserved |
| --- | ---: | ---: | ---: |
| Plain, all on GPU | 0, OOM in forward | 121.54 MiB | 126 MiB |
| MegaTrain, CPU offload | 3 | 42.19 MiB | 52 MiB |

MegaTrain's loss drops from 7.0830 to 5.5209. Two independent process runs give the same SHA-256 for the final weights. A separate 455,520-parameter model is compared against the plain implementation: the losses of all three steps match, and the largest absolute errors of the gradients and updated weights are `6.33e-8` and `2.25e-7`. See [results.json](../codex_results/results.json).

128 MiB is a software cap; CUDA context and driver overhead are not included. The experiment uses a fixed synthetic batch and checks whether training steps can finish under a memory limit.

Reproduce the early smoke test on the GPU server:

```bash
ssh <user>@<gpu-server>
cd <WORK_DIR>
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env1
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:16:8 PYTHONPATH="$PWD/upstream"
python experiment.py parity
python experiment.py native
python experiment.py offload
python experiment.py offload
```

The remote folder holds a source snapshot of the official engine and the `results/` logs. These runs used the existing Python 3.13, PyTorch 2.6.0+cu124 and Transformers 4.48.2. The upstream version is [MegaTrain 9d88c68](https://github.com/DLYuanGod/MegaTrain/tree/9d88c6898d83da6a92705ebe1a16872a4bea0d3b).
