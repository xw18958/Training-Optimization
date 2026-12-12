"""Compare native and MegaTrain full-parameter updates under a small CUDA budget."""

import argparse
import copy
import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import torch
import torch.nn.functional as F
from infinity import CPUMasterConfig, CPUMasterModel
from transformers import LlamaConfig, LlamaForCausalLM


MIB = 1024**2
BUDGET_MIB = 128
STEPS = 3
SEED = 42
LEARNING_RATE = 1e-3


def make_model_and_batch(tiny):
    config = LlamaConfig(
        vocab_size=256 if tiny else 1024,
        hidden_size=96 if tiny else 384,
        intermediate_size=256 if tiny else 1024,
        num_hidden_layers=4 if tiny else 16,
        num_attention_heads=4 if tiny else 6,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        use_cache=False,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(config)
    tokens = torch.randint(1, config.vocab_size, (2, 32))
    keep = torch.ones_like(tokens)
    keep[1, -5:] = 0
    labels = tokens.masked_fill(keep == 0, -100)
    return model, (tokens, keep, labels)


def weight_hash(model):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(memoryview(parameter.detach().cpu().numpy()).cast("B"))
    return digest.hexdigest()


def offload_engine(model):
    config = CPUMasterConfig(
        dataset_name="synthetic",
        dtype=torch.float32,
        attn_implementation="sdpa",
        checkpoint_interval=2,
        num_grad_slabs=4,
    )
    return CPUMasterModel(model, config)


def causal_mask(keep):
    seq_len = keep.size(1)
    # MegaTrain calls decoder layers directly, so supply the causal padding mask.
    blocked = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
    blocked = blocked | (keep[:, None, None, :] == 0)
    mask = torch.zeros_like(blocked, dtype=torch.float32)
    return mask.masked_fill_(blocked, torch.finfo(torch.float32).min)


def offload_backward(engine, batch):
    tokens, keep, labels = batch
    loss, _, _ = engine.forward_and_backward(tokens, causal_mask(keep), labels)
    return loss


def native_loss(model, batch):
    tokens, keep, labels = batch
    logits = model(tokens, attention_mask=keep).logits[:, :-1]
    targets = labels[:, 1:].reshape(-1)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets, reduction="sum")
    return loss / (targets != -100).sum()


def adamw(model):
    return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, foreach=False)


def verify_against_native(model, batch):
    native = copy.deepcopy(model).cuda()
    native_batch = tuple(tensor.cuda() for tensor in batch)
    offload_optimizer, native_optimizer = adamw(model), adamw(native)
    engine = offload_engine(model)
    worst_gradient_error = 0.0
    worst_weight_error = 0.0
    loss_errors = []
    try:
        for _ in range(STEPS):
            offload_loss = offload_backward(engine, batch)
            reference_loss = native_loss(native, native_batch)
            reference_loss.backward()
            loss_errors.append(abs(offload_loss - reference_loss.item()))
            torch.testing.assert_close(offload_loss, reference_loss.item(), atol=2e-6, rtol=2e-6)
            for actual, expected in zip(model.parameters(), native.parameters(), strict=True):
                expected_gradient = expected.grad.cpu()
                torch.testing.assert_close(actual.grad, expected_gradient, atol=2e-6, rtol=3e-4)
                worst_gradient_error = max(
                    worst_gradient_error, (actual.grad - expected_gradient).abs().max().item()
                )
            offload_optimizer.step()
            native_optimizer.step()
            engine._sync_params_to_gpu()
            offload_optimizer.zero_grad(set_to_none=True)
            native_optimizer.zero_grad(set_to_none=True)
            for actual, expected in zip(model.parameters(), native.parameters(), strict=True):
                expected_weight = expected.detach().cpu()
                torch.testing.assert_close(actual.detach(), expected_weight, atol=2e-6, rtol=3e-4)
                worst_weight_error = max(
                    worst_weight_error, (actual.detach() - expected_weight).abs().max().item()
                )
    finally:
        engine.cleanup()
    return {
        "status": "passed",
        "steps_completed": STEPS,
        "max_loss_error": max(loss_errors),
        "max_gradient_error": worst_gradient_error,
        "max_updated_weight_error": worst_weight_error,
    }


def train(model, batch, offload):
    engine = None
    losses, step_seconds = [], []
    stage = "setup"
    try:
        if offload:
            engine = offload_engine(model)
        else:
            model.cuda()
            batch = tuple(tensor.cuda() for tensor in batch)
        optimizer = adamw(model)
        for _ in range(STEPS):
            start = time.perf_counter()
            if offload:
                stage = "forward/backward"
                loss = offload_backward(engine, batch)
            else:
                stage = "forward"
                loss_tensor = native_loss(model, batch)
                stage = "backward"
                loss_tensor.backward()
                loss = loss_tensor.item()
            if any(parameter.grad is None for parameter in model.parameters()):
                raise AssertionError("A trainable parameter has no gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            stage = "AdamW update"
            optimizer.step()
            if engine is not None:
                engine._sync_params_to_gpu()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_seconds.append(round(time.perf_counter() - start, 4))
            losses.append(loss)
    except torch.cuda.OutOfMemoryError as error:
        if offload:
            raise
        return {
            "status": "cuda_oom",
            "stage": stage,
            "steps_completed": len(losses),
            "error": str(error),
        }
    finally:
        if engine is not None:
            engine.cleanup()
    return {
        "status": "passed",
        "steps_completed": len(losses),
        "losses": losses,
        "step_seconds": step_seconds,
        "final_weights_sha256": weight_hash(model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "native", "offload"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_vram = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(BUDGET_MIB * MIB / total_vram, 0)
    torch.cuda.reset_peak_memory_stats(0)

    model, batch = make_model_and_batch(tiny=args.mode == "parity")
    result = {
        "mode": args.mode,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial_weights_sha256": weight_hash(model),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_allocator_budget_mib": BUDGET_MIB,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    if args.mode == "parity":
        result.update(verify_against_native(model, batch))
    else:
        result.update(train(model, batch, offload=args.mode == "offload"))
    result["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated(0) / MIB, 3)
    result["peak_cuda_reserved_mib"] = round(torch.cuda.max_memory_reserved(0) / MIB, 3)
    print(json.dumps(result, indent=2))
    if args.mode == "offload" and result["initial_weights_sha256"] == result["final_weights_sha256"]:
        raise AssertionError("Training did not change model weights")


if __name__ == "__main__":
    main()
