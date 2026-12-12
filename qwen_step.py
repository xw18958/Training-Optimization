"""One FP32 full-parameter AdamW step on the pretrained Qwen2.5-1.5B."""

import argparse
import copy
import hashlib
import json
import math
import sys
from tempfile import TemporaryFile
import time
from urllib.request import urlopen

from experiment import MIB, causal_mask, offload_engine, verify_against_native

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import Qwen2Config, Qwen2ForCausalLM


MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHECKPOINT_SHA256 = "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
BUDGET_MIB = 5120
LEARNING_RATE = 1e-5


def fetch(filename):
    return urlopen(f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}", timeout=45)


def load_checkpoint(model, checkpoint_path=None):
    # A memory-backed file keeps the 3.09 GB download off the system and SSD disks.
    checkpoint = open(checkpoint_path, "rb") if checkpoint_path else TemporaryFile(dir="/dev/shm")
    with checkpoint:
        if not checkpoint_path:
            print("Downloading official Qwen2.5-1.5B checkpoint", file=sys.stderr)
            with fetch("model.safetensors?download=true") as response:
                for index, block in enumerate(iter(lambda: response.read(8 * MIB), b""), 1):
                    checkpoint.write(block)
                    if index % 64 == 0:
                        print(f"Checkpoint downloaded: {index * 8} MiB", file=sys.stderr)
            checkpoint.flush()
            checkpoint.seek(0)
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Qwen checkpoint SHA-256 mismatch")
        state = load_file(f"/proc/self/fd/{checkpoint.fileno()}")
        keys = model.load_state_dict(state, strict=False)
        if set(keys.missing_keys) - {"lm_head.weight"} or keys.unexpected_keys:
            raise ValueError(f"Unexpected checkpoint keys: {keys}")


def make_qwen_model():
    with fetch("config.json") as response:
        config = Qwen2Config(**json.load(response))
    config._attn_implementation = "sdpa"
    config.use_cache = False
    return Qwen2ForCausalLM(config)


def make_qwen(checkpoint_path=None):
    model = make_qwen_model()
    load_checkpoint(model, checkpoint_path)
    model.tie_weights()
    with fetch("tokenizer.json") as response:
        tokenizer = Tokenizer.from_str(response.read().decode())
    text = "在显存有限时，可以把模型权重和优化器状态留在主机内存，逐层传到 GPU 完成前向和反向计算。"
    tokens = torch.tensor([tokenizer.encode(text).ids], dtype=torch.long)
    return model, tokens


def check_native_budget(model):
    torch.cuda.reset_peak_memory_stats()
    try:
        copy.deepcopy(model).cuda()
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "cuda_oom_loading_fp32_weights",
            "peak_pytorch_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        }
    raise AssertionError("Native FP32 model unexpectedly fit the selected GPU budget")


def check_step(model, tokens):
    named_parameters = list(model.named_parameters())
    hashes_before = [parameter_digest(parameter) for _, parameter in named_parameters]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    engine = offload_engine(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, foreach=False)
    mask = causal_mask(torch.ones_like(tokens))
    try:
        start = time.perf_counter()
        forward_loss, _, _ = engine.forward_and_backward(tokens, mask, tokens)
        for name, parameter in named_parameters:
            if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
                raise AssertionError(f"Unexpected master parameter type or device: {name}")
            if parameter.grad is None:
                raise AssertionError(f"Missing gradient: {name}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=float("inf"), error_if_nonfinite=True
        ).item()
        optimizer.step()
        engine._sync_params_to_gpu()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_seconds = time.perf_counter() - start
        loss_after, _ = engine.compute_loss(tokens, mask, tokens)
        if not (math.isfinite(loss_after) and loss_after < forward_loss):
            raise AssertionError(f"Fixed-batch loss did not decrease: {forward_loss} -> {loss_after}")
        changed = sum(
            before != parameter_digest(parameter)
            for before, (_, parameter) in zip(hashes_before, named_parameters, strict=True)
        )
        if changed != len(named_parameters):
            raise AssertionError(f"Only {changed}/{len(named_parameters)} parameter tensors changed")
        return {
            "status": "passed",
            "steps_completed": 1,
            "loss_before": forward_loss,
            "loss_after": loss_after,
            "gradient_norm": grad_norm,
            "parameter_tensors_updated": changed,
            "step_seconds": round(step_seconds, 3),
            "peak_pytorch_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
            "peak_pytorch_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
        }
    finally:
        engine.cleanup()


def parameter_digest(parameter):
    return hashlib.sha256(memoryview(parameter.detach().numpy()).cast("B")).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check a tiny tied-weight Qwen against autograd")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vram = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(BUDGET_MIB * MIB / vram)

    if args.smoke:
        config = Qwen2Config(
            vocab_size=256, hidden_size=96, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
            attn_implementation="sdpa", use_cache=False,
        )
        model = Qwen2ForCausalLM(config)
        tokens = torch.randint(1, config.vocab_size, (2, 32))
        print(json.dumps(verify_against_native(model, (tokens, torch.ones_like(tokens), tokens))))
        return

    model, tokens = make_qwen()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 1_543_714_304:
        raise AssertionError(f"Unexpected parameter count: {parameter_count}")
    print(f"Verified checkpoint. Comparing {parameter_count:,} FP32 parameters", file=sys.stderr)
    baseline = check_native_budget(model)
    print("Native FP32 load exceeded the cap. Running one offloaded update.", file=sys.stderr)
    result = {
        "model": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "gpu": torch.cuda.get_device_name(),
        "model_parameters": parameter_count,
        "sequence_length": tokens.size(1),
        "pytorch_cuda_allocator_budget_mib": BUDGET_MIB,
        "native_fp32": baseline,
        "megatrain_fp32": check_step(model, tokens),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
