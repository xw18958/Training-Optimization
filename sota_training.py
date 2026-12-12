"""Matched single-4090 full-parameter training pilots."""

import argparse
import ctypes
import gc
import importlib
import inspect
import json
import math
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
from infinity import CPUMasterConfig, CPUMasterModel
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config

from experiment import MIB, causal_mask


MODELS = {
    "1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323", 1_543_714_304),
    "4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", 4_022_468_096),
}
METHODS = (
    "native", "optimizer_offload", "megatrain", "flashoptim", "flashoptim_release",
    "slideformer", "llmq_bf16", "llmq_fp8",
)
LR = 1e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
SEQ_LEN = 128
WARMUP = 1
TIMED = 3
DTYPE = torch.bfloat16


class MemoryMonitor:
    class NVMLMemory(ctypes.Structure):
        _fields_ = [(field, ctypes.c_ulonglong) for field in ("total", "free", "used")]

    def __init__(self):
        self.ram_mib = 0.0
        self.vram_mib = None
        self._stop = threading.Event()
        self._nvml = None
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            handle = ctypes.c_void_p()
            device_index = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
            if nvml.nvmlInit_v2() == 0 and nvml.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(handle)) == 0:
                self._nvml, self._handle = nvml, handle
                self.vram_mib = 0.0
        except (AttributeError, OSError, ValueError):
            pass
        self._worker = threading.Thread(target=self._sample, daemon=True)
        self._worker.start()

    def _sample(self):
        import psutil

        process = psutil.Process()
        memory = self.NVMLMemory()
        while not self._stop.is_set():
            self.ram_mib = max(self.ram_mib, process.memory_info().rss / MIB)
            if self._nvml is not None and self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(memory)) == 0:
                self.vram_mib = max(self.vram_mib, memory.used / MIB)
            self._stop.wait(0.025)

    def close(self):
        self._stop.set()
        self._worker.join()
        if self._nvml is not None:
            self._nvml.nvmlShutdown()


def seed_model(model_key, smoke):
    if smoke:
        config = Qwen2Config(
            vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        )
    else:
        repo, revision, _ = MODELS[model_key]
        url = f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
        with urlopen(url, timeout=12) as response:
            raw = json.load(response)
        config = AutoConfig.for_model(raw.pop("model_type"), **raw)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
        model.to_empty(device="cpu")
        model.tie_weights()
        rotary_type = type(model.model.rotary_emb)
        model.model.rotary_emb = rotary_type(config, device=torch.device("cpu"))
    finally:
        torch.set_default_dtype(default_dtype)

    # Seed parameter values once, quickly, without a checkpoint download.
    rng = torch.Generator(device="cuda").manual_seed(42)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.zero_()
            elif parameter.ndim == 1:
                parameter.fill_(1)
            else:
                values = torch.empty(parameter.shape, device="cuda", dtype=DTYPE)
                values.normal_(std=config.initializer_range, generator=rng)
                parameter.copy_(values)
                del values
    if not smoke and sum(p.numel() for p in model.parameters()) != MODELS[model_key][2]:
        raise ValueError("Model parameter count does not match the published configuration")
    tokens = torch.randint(0, config.vocab_size, (1, SEQ_LEN), generator=torch.Generator().manual_seed(5))
    torch.cuda.empty_cache()
    return model, tokens


def adamw(parameters):
    return torch.optim.AdamW(parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0, fused=True)


class OptimizerOffload:
    """Hold GPU weights and run AdamW on pinned host masters and gradients."""

    def __init__(self, model):
        self.device_parameters = list(model.parameters())
        self.masters = []
        for parameter in self.device_parameters:
            master = torch.empty_like(parameter, device="cpu", pin_memory=True)
            master.copy_(parameter.detach(), non_blocking=True)
            self.masters.append(torch.nn.Parameter(master))
        self.host_gradients = [torch.empty_like(p, pin_memory=True) for p in self.masters]
        self.optimizer = adamw(self.masters)
        torch.cuda.synchronize()

    @torch.no_grad()
    def step(self):
        for gpu, host_grad in zip(self.device_parameters, self.host_gradients, strict=True):
            if gpu.grad is None:
                raise ValueError("Missing gradient in full-parameter optimizer offload")
            host_grad.copy_(gpu.grad, non_blocking=True)
        torch.cuda.synchronize()
        for gpu, host, host_grad in zip(self.device_parameters, self.masters, self.host_gradients, strict=True):
            gpu.grad = None
            host.grad = host_grad
        self.optimizer.step()
        for gpu, host in zip(self.device_parameters, self.masters, strict=True):
            gpu.copy_(host, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)


def sample_parameter_values(model):
    """Read a small spread of each parameter tensor outside the timed window."""
    return [
        p.detach().view(-1)[::max(1, p.numel() // 64)][:64].float().cpu().clone()
        for p in model.parameters()
    ]


def gpu_backward(model, tokens):
    logits = model(tokens, use_cache=False).logits[:, :-1]
    labels = tokens[:, 1:].reshape(-1)
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels, reduction="sum")
    loss = loss_sum.float() / labels.numel()
    loss.backward()
    return loss


def slideformer_engine(model, root):
    sys.path.insert(0, str(root))
    offloader = importlib.import_module("offload_transformer").SlideFormerOffloader
    from transformers.masking_utils import create_causal_mask
    from utils import model_compat

    if "cache_position" not in inspect.signature(create_causal_mask).parameters:
        def decoder_mask(decoder, hidden_states, attention_mask=None, position_ids=None,
                         cache_position=None, past_key_values=None):
            return create_causal_mask(
                config=decoder.config, inputs_embeds=hidden_states, attention_mask=attention_mask,
                position_ids=position_ids, past_key_values=past_key_values,
            )

        model_compat.build_decoder_attention_mask = decoder_mask
    scratch = root.parent / "tmp"
    from optimizer.layer_adam.builder import CPUAdamLoader

    build_path = scratch / "slideformer-cpu-adam"
    build_path.mkdir(parents=True, exist_ok=True)
    compile_args = CPUAdamLoader.get_compile_args
    CPUAdamLoader.get_extension_path = lambda self: str(build_path)
    CPUAdamLoader.get_compile_args = lambda self: [flag for flag in compile_args(self) if flag != "-g"]
    return offloader(
        model=model, device=torch.device("cuda:0"), dtype=DTYPE, enable_timing=False,
        enable_memory_stats=False, offload_dir=str(scratch), auto_backward_in_forward=False,
        optimizer_kwargs={
            "lr": LR, "betas": BETAS, "bias_correction": True, "weight_decay": 0.0, "eps": EPS,
            "fp32_optimizer_state": True, "num_layer": len(model.model.layers) + 2,
            "nvme_offload_fraction": 0.0, "prefetch": True, "offload_dir": str(scratch),
        },
    )


def run_llmq(tokens, method, steps):
    import pyllmq

    start_setup = time.perf_counter()
    options = pyllmq.LLamaOptions()
    options.master_dtype = "bfloat16"
    options.momentum_type = "bfloat16"
    options.variance_type = "bfloat16"
    options.use_cuda_graphs = False
    options.matmul_type = "e4m3" if method == "llmq_fp8" else "bfloat16"
    options.gradient_type = "e5m2" if method == "llmq_fp8" else "bfloat16"
    inputs = np.ascontiguousarray(tokens.numpy(), dtype=np.int32)
    targets = np.full(inputs.shape, -100, dtype=np.int32)
    targets[:, :-1] = inputs[:, 1:]
    trainer = pyllmq.LLMQTrainer.from_pretrained(
        "Benchmark/QwenPilot", 1, "bfloat16", options, 1, SEQ_LEN, 1, False, False,
    )
    setup_seconds = time.perf_counter() - start_setup
    losses, durations = [], []
    for index in range(WARMUP + steps):
        start = time.perf_counter()
        trainer.step(inputs, targets)
        values = trainer.update(LR, *BETAS, index + 1, 0.0, float("inf"))
        dt = time.perf_counter() - start
        loss, norm = float(values["loss"]), float(values["norm"])
        if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid LLMQ loss or gradient norm at step {index + 1}: {values}")
        losses.append(loss)
        if index < WARMUP:
            warmup_seconds = dt
        else:
            durations.append(dt)
        print(f"{method} step {index + 1}: {dt:.3f}s, loss {loss:.5f}", file=sys.stderr)
    return {
        "status": "passed",
        "losses": losses,
        "setup_seconds": setup_seconds,
        "warmup_seconds": warmup_seconds,
        "timed_steps": steps,
        "step_seconds": durations,
        "total_seconds": sum(durations),
        "supervised_positions": int(np.count_nonzero(targets != -100)),
    }


def run_method(model, tokens, method, steps, slide_root):
    import copy

    if method.startswith("llmq"):
        return run_llmq(tokens, method, steps)

    start_setup = time.perf_counter()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = copy.deepcopy(model)
    engine = None
    release = None
    before = sample_parameter_values(model)
    try:
        if method == "megatrain":
            engine = CPUMasterModel(
                model, CPUMasterConfig(
                    dtype=DTYPE, dataset_name="synthetic", max_seq_len=SEQ_LEN, batch_size=1,
                    attn_implementation="sdpa", checkpoint_interval=2, num_grad_slabs=4,
                ),
            )
            optimizer = adamw(model.parameters())
            mask = causal_mask(torch.ones_like(tokens)).to(DTYPE)

            def update():
                loss, _, _ = engine.forward_and_backward(tokens, mask, tokens)
                optimizer.step()
                engine._sync_params_to_gpu()
                optimizer.zero_grad(set_to_none=True)
                return loss

        elif method == "slideformer":
            engine = slideformer_engine(model, slide_root)
            gpu_tokens = tokens.cuda()
            mask = torch.ones_like(gpu_tokens)

            def update():
                loss = engine(input_ids=gpu_tokens, attention_mask=mask, labels=gpu_tokens).loss
                loss.backward()
                engine.wait_for_completion()
                return loss

        else:
            model.cuda()
            gpu_tokens = tokens.cuda()
            if method == "optimizer_offload":
                optimizer = OptimizerOffload(model)
            elif method.startswith("flashoptim"):
                from flashoptim import FlashAdamW, enable_gradient_release

                optimizer = FlashAdamW(
                    model.parameters(), lr=LR, betas=BETAS, eps=EPS,
                    weight_decay=0.0, master_weight_bits=None,
                )
                if method == "flashoptim_release":
                    release = enable_gradient_release(model, optimizer)
            else:
                optimizer = adamw(model.parameters())

            def update():
                loss = gpu_backward(model, gpu_tokens)
                optimizer.step()
                if method != "optimizer_offload":
                    optimizer.zero_grad(set_to_none=True)
                return loss

        torch.cuda.synchronize()
        setup_seconds = time.perf_counter() - start_setup
        losses, durations = [], []
        warmup_seconds = None
        for index in range(WARMUP + steps):
            start = time.perf_counter()
            loss = update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            loss = float(loss.detach()) if isinstance(loss, torch.Tensor) else float(loss)
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {index + 1}")
            losses.append(loss)
            if index < WARMUP:
                warmup_seconds = elapsed
            else:
                durations.append(elapsed)
            print(f"{method} step {index + 1}: {elapsed:.3f}s, loss {loss:.5f}", file=sys.stderr)
        after = sample_parameter_values(model)
        changed = sum(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
        if changed == 0:
            raise ValueError("No sampled parameter values changed")
        if steps and losses[-1] > losses[0] + 0.05:
            raise ValueError("Loss increased on the fixed synthetic batch")
        result = {
            "status": "passed",
            "parameter_tensors_sampled": len(before),
            "sampled_parameter_tensors_changed": changed,
            "losses": losses,
            "setup_seconds": setup_seconds,
            "warmup_seconds": warmup_seconds,
            "timed_steps": steps,
            "step_seconds": durations,
            "total_seconds": sum(durations),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        }
        if method.startswith("flashoptim"):
            moment_dtypes = sorted({
                str(quantized.dtype)
                for state in optimizer.state.values()
                for value in state.values()
                if isinstance((quantized := getattr(value, "_quantized", None)), torch.Tensor)
            })
            if not moment_dtypes:
                raise ValueError("FlashOptim did not store any actual INT8 moment tensors")
            result["quantized_moment_dtypes"] = moment_dtypes
        return result
    finally:
        if release is not None:
            release.remove()
        if method == "megatrain" and engine is not None:
            engine.cleanup()


def emit(result):
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--slide-root", type=Path, default=Path("sota-deps/SlideFormer").resolve())
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original, tokens = seed_model(args.model, args.smoke)
    checkpoint_context = TemporaryDirectory(prefix="megatrain-llmq-", dir="/dev/shm") if any(
        method.startswith("llmq") for method in args.methods
    ) else nullcontext()
    with checkpoint_context as checkpoint:
        if checkpoint is not None:
            os.environ["HF_HOME"] = checkpoint
            snapshot = Path(checkpoint) / "hub" / "models--Benchmark--QwenPilot" / "snapshots" / "synthetic"
            original.save_pretrained(snapshot)
            config_path = snapshot / "config.json"
            serialized = json.loads(config_path.read_text())
            serialized["rope_theta"] = original.config.rope_parameters["rope_theta"]
            for key in ("bos_token_id", "eos_token_id"):
                if serialized.get(key) is None:
                    serialized[key] = 0
            for key in ("pad_token_id", "head_dim"):
                if serialized.get(key) is None:
                    serialized.pop(key, None)
            config_path.write_text(json.dumps(serialized))
        run_suite(args, original, tokens)

def run_suite(args, original, tokens):
    for method in args.methods:
        desc = {
            "model": args.model, "method": method, "smoke": args.smoke,
            "parameter_count": sum(p.numel() for p in original.parameters()),
            "model_vram_mib": torch.cuda.get_device_properties(0).total_memory / MIB,
            "batch_size": 1, "sequence_length": SEQ_LEN, "seed": 42, "token_seed": 5,
            "precision": (
                "BF16 compute, FP32 master and Adam states" if method == "slideformer"
                else "BF16 compute and weights, INT8 Adam states" if method.startswith("flashoptim")
                else "FP8 matmuls, BF16 weights and Adam states" if method == "llmq_fp8"
                else "BF16 compute, weights and Adam states"
            ),
        }
        print(f"{args.model} {method}", file=sys.stderr, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        monitor = MemoryMonitor()
        try:
            result = run_method(
                original, tokens, method, 0 if args.smoke else TIMED, args.slide_root,
            )
        except Exception as error:
            result = {
                "status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "error",
                "error": f"{type(error).__name__}: {error}",
            }
        finally:
            monitor.close()
        result["peak_board_vram_sampled_mib"] = monitor.vram_mib
        result["peak_process_rss_sampled_mib"] = monitor.ram_mib
        emit(desc | result)


if __name__ == "__main__":
    main()
