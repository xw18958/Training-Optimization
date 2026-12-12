"""Compare matched full-parameter BF16 training runs on one GPU."""

import argparse
import copy
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sota_training import BETAS, EPS, LR, MIB, adamw, sample_parameter_values, seed_model


# Optimizer, gradient release, loss implementation.
METHODS = {
    "native": ("adamw", False, "pytorch"),
    "native_graph": ("adamw", False, "pytorch"),
    "native_liger_model": ("adamw", False, "pytorch"),
    "native_liger_model_graph": ("adamw", False, "pytorch"),
    "native_liger_ce": ("adamw", False, "liger_ce"),
    "int8": ("flashadamw", False, "pytorch"),
    "int8_release": ("flashadamw", True, "pytorch"),
    "int8_liger_ce": ("flashadamw", False, "liger_ce"),
    "int8_liger_ce_release": ("flashadamw", True, "liger_ce"),
    "hybrid_release": ("hybrid", True, "pytorch"),
    "hybrid_deferred_graph": ("hybrid", False, "pytorch"),
    "hybrid_release_graph": ("hybrid", True, "pytorch"),
    "hybrid_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_unpacked_fused_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_release": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_release_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_packed_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_packed_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_fused_grad_graph": ("hybrid", True, "pytorch"),
    "hybrid_fused_grad_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_fused_grad_head_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_fused_grad_ce_overlap_graph": ("hybrid", True, "graph_ce"),
    "hybrid_fused_grad_flash_ce_overlap_graph": ("hybrid", True, "graph_ce"),
    "hybrid_fused_grad_flash_ce_head_overlap_graph": ("hybrid", True, "graph_ce"),
    "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph": ("hybrid", True, "graph_ce"),
    "hybrid_compiled_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_packed_compiled_overlap_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_fp8_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_model_fp8_head_graph": ("hybrid", True, "pytorch"),
    "hybrid_liger_ce_release": ("hybrid", True, "liger_ce"),
    "combined": ("flashadamw", True, "liger_linear_ce"),
}
CUMULATIVE_METHODS = {
    "native": "A",
    "native_graph": "A+B",
    "hybrid_deferred_graph": "A+B+C",
    "hybrid_release_graph": "A+B+C+D",
    "hybrid_overlap_graph": "A+B+C+D+E",
    "hybrid_unpacked_fused_overlap_graph": "A+B+C+D+E+F",
    "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph": "Qwen optimized reference",
}
BACKWARD_REFERENCE = "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph"
BACKWARD_MODES = ("current", "residual_norm", "grouped_tiles", "serial", "parallel")
LIGER_MODELS = {
    "native_liger_model", "native_liger_model_graph",
    "hybrid_liger_model_release", "hybrid_liger_model_release_graph",
    "hybrid_liger_model_overlap_graph",
    "hybrid_liger_model_packed_graph", "hybrid_liger_model_packed_overlap_graph",
    "hybrid_fused_grad_graph", "hybrid_fused_grad_overlap_graph",
    "hybrid_fused_grad_head_overlap_graph",
    "hybrid_fused_grad_ce_overlap_graph", "hybrid_fused_grad_flash_ce_overlap_graph",
    "hybrid_fused_grad_flash_ce_head_overlap_graph",
    "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph",
    "hybrid_liger_model_fp8_graph", "hybrid_liger_model_fp8_head_graph",
    "hybrid_packed_compiled_overlap_graph",
}
FP8_MODELS = {"hybrid_liger_model_fp8_graph", "hybrid_liger_model_fp8_head_graph"}
FUSED_GRAD_MODELS = {
    "hybrid_unpacked_fused_overlap_graph",
    "hybrid_fused_grad_graph", "hybrid_fused_grad_overlap_graph", "hybrid_fused_grad_head_overlap_graph",
    "hybrid_fused_grad_ce_overlap_graph", "hybrid_fused_grad_flash_ce_overlap_graph",
    "hybrid_fused_grad_flash_ce_head_overlap_graph",
    "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph",
}
COMPILED_MODELS = {"hybrid_compiled_overlap_graph", "hybrid_packed_compiled_overlap_graph"}
PACKED_MODELS = {
    "hybrid_liger_model_packed_graph", "hybrid_liger_model_packed_overlap_graph", "hybrid_packed_compiled_overlap_graph",
} | (FUSED_GRAD_MODELS - {"hybrid_unpacked_fused_overlap_graph"})


def fingerprint(samples):
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample.numpy().tobytes())
    return digest.hexdigest()


def quality_workload(directory, sequence_length, training_steps, validation_count=8,
                     train_seed=42, validation_offset=0, reuse_model=None):
    from qwen_step import CHECKPOINT_SHA256, fetch, load_checkpoint, make_qwen_model
    from tokenizers import Tokenizer
    from transformers import Qwen2Config, Qwen2ForCausalLM

    local_config = directory / "config.json"
    if reuse_model is not None:
        original = reuse_model
    elif local_config.is_file():
        config = Qwen2Config(**json.loads(local_config.read_text()))
        config._attn_implementation = "sdpa"
        config.use_cache = False
        with torch.device("meta"):
            original = Qwen2ForCausalLM(config)
        original.to_empty(device="cpu")
        original.model.rotary_emb = type(original.model.rotary_emb)(config)
    else:
        original = make_qwen_model()
    if reuse_model is None:
        original.to(torch.bfloat16)
        load_checkpoint(original, directory / "model.safetensors")
        original.tie_weights()
    local_tokenizer = directory / "tokenizer.json"
    if local_tokenizer.is_file():
        tokenizer = Tokenizer.from_file(str(local_tokenizer))
    else:
        with fetch("tokenizer.json") as response:
            tokenizer = Tokenizer.from_str(response.read().decode())
    raw_text = (directory / "input.txt").read_bytes()
    paragraphs = raw_text.decode().strip().split("\n\n")
    boundary = int(len(paragraphs) * 0.8)

    def batches(paragraphs, count, seed, allow_repeat=False):
        ids = tokenizer.encode("\n\n".join(paragraphs), add_special_tokens=False).ids
        blocks = len(ids) // sequence_length
        if not blocks or (blocks < count and not allow_repeat):
            raise ValueError("Insufficient contiguous text for the requested batches")
        rng = torch.Generator().manual_seed(seed)
        indices = torch.cat([torch.randperm(blocks, generator=rng) for _ in range(math.ceil(count / blocks))])[:count].tolist()
        selected = [ids[i * sequence_length:(i + 1) * sequence_length] for i in indices]
        return torch.tensor(selected, device="cuda", dtype=torch.long).unsqueeze(1), blocks

    train, train_blocks = batches(paragraphs[:boundary], training_steps, train_seed, allow_repeat=True)
    validation, _ = batches(paragraphs[boundary:], validation_count+validation_offset, 43)
    validation = validation[validation_offset:].contiguous()
    return original, train, validation, {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "text_sha256": hashlib.sha256(raw_text).hexdigest(),
        "dataset": "Tiny Shakespeare",
        "validation_batches": len(validation),
        "unique_train_blocks": train_blocks,
    }


def run(original, batches, validation, method, warmup_steps, timed_steps, profile, trace_replay, eval_every=None, backward_mode=None, hash_weights=False, fp8_mode=None):
    gc.collect()
    torch.cuda.empty_cache()
    model = copy.deepcopy(original).cuda().train()
    from transformers.models.qwen2 import modeling_qwen2

    reference_rope = modeling_qwen2.apply_rotary_pos_emb
    if method in FP8_MODELS:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_head = method == "hybrid_liger_model_fp8_head_graph"
        convert_to_float8_training(
            model,
            module_filter_fn=lambda _module, name: fp8_head or name != "lm_head",
            config=Float8LinearConfig(pad_inner_dim=fp8_head),
        )
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Expected to preserve tied embeddings")
    packed = method in PACKED_MODELS
    flash_attention = "_flash_ce_" in method
    initial_digest = None
    if packed:
        from packed_qwen import pack_qwen_projections

        initial_digest = fingerprint(sample_parameter_values(model))
        original_count = sum(p.numel() for p in model.parameters())
        # This benchmark calls the decoder with no padding, explicit mask, or KV cache.
        pack_qwen_projections(model, causal_flash=flash_attention)
        if sum(p.numel() for p in model.parameters()) != original_count:
            raise ValueError("Packing changed the total parameter count")
    parameters = list(model.parameters())
    before = sample_parameter_values(model)
    tokens = batches[0].clone()
    labels = tokens[:, 1:].reshape(-1)
    optimizer_name, release_gradients, loss_name = METHODS[method]
    use_graph = method.endswith("_graph")
    update_stream = torch.cuda.Stream() if method.endswith("_overlap_graph") else None
    overlap_head = None
    if method.endswith("_head_overlap_graph"):
        from packed_qwen import TiedLMHeadGradient

        overlap_head = TiedLMHeadGradient(model.lm_head, update_stream)
    if loss_name == "liger_linear_ce":
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        fused_loss = LigerFusedLinearCrossEntropyLoss()

        def compute_loss(hidden):
            return fused_loss(model.lm_head.weight, hidden, labels)
    elif loss_name == "liger_ce":
        from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss

        fused_loss = LigerCrossEntropyLoss(loss_dtype=torch.float32, in_place=True)

        def compute_loss(hidden):
            return fused_loss(model.lm_head(hidden), labels)
    elif loss_name == "graph_ce":
        from graph_cross_entropy import graph_cross_entropy

        def compute_loss(hidden):
            head = overlap_head if overlap_head is not None else model.lm_head
            return graph_cross_entropy(head(hidden), labels)
    else:
        def compute_loss(hidden):
            head = overlap_head if overlap_head is not None else model.lm_head
            return F.cross_entropy(head(hidden).float(), labels)

    release = None
    quantized_parameters = []
    bulk_parameters = []
    if optimizer_name == "hybrid":
        # Keep the largest gradients short-lived and batch small tensors into fused AdamW.
        threshold = min(1_048_576, max(p.numel() for p in parameters) // 4)
        for p in parameters:
            if p.numel() > threshold or (overlap_head is not None and p is overlap_head.weight):
                quantized_parameters.append(p)
            else:
                bulk_parameters.append(p)
    elif optimizer_name == "flashadamw":
        quantized_parameters = parameters
    else:
        bulk_parameters = parameters

    bulk_optimizer = adamw(bulk_parameters) if bulk_parameters else None
    if use_graph and bulk_optimizer is not None:
        for group in bulk_optimizer.param_groups:
            group["capturable"] = True
    flash_optimizer = None
    if quantized_parameters:
        from flashoptim import FlashAdamW, enable_gradient_release

        flash_optimizer = FlashAdamW(
            quantized_parameters, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0, master_weight_bits=None,
        )
        if release_gradients:
            if update_stream is None:
                release = enable_gradient_release(model, flash_optimizer)
            else:
                def enqueue_update(parameter, group):
                    update_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(update_stream):
                        if overlap_head is not None and parameter is overlap_head.weight:
                            overlap_head.merge_into_embedding_gradient()
                        flash_optimizer.step_param(parameter, group)
                    parameter.grad.record_stream(update_stream)
                    # The release hook clears the gradient after pre_step returns.
                    return False

                release = enable_gradient_release(model, flash_optimizer, pre_step=enqueue_update)

    optimizers = [optimizer for optimizer in (bulk_optimizer, flash_optimizer) if optimizer is not None]
    step_after_backward = [optimizer for optimizer in optimizers if release is None or optimizer is bulk_optimizer]

    losses = []
    durations = []
    all_step_seconds = []
    evaluation_records = []
    allocated_peaks = []
    reserved_peaks = []
    phase_times = []
    graph = None
    graph_setup_seconds = None
    graph_events = []
    kernel_profile = None
    main_priority = 0
    if fp8_mode is not None:
        from fp8_training import PRESETS as FP8_PRESETS

        if FP8_PRESETS[fp8_mode].get("priority"):
            main_priority = torch.cuda.Stream.priority_range()[1]  # highest; the update stream stays at 0 (lowest)
    warmup_stream = torch.cuda.Stream(priority=main_priority) if use_graph else None
    model_patches = []

    def decode(input_tokens):
        attention_context = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION) if flash_attention else nullcontext()
        with attention_context:
            return model.model(input_tokens, use_cache=False).last_hidden_state[:, :-1].flatten(0, 1)

    @torch.no_grad()
    def validation_losses():
        reference = copy.deepcopy(original).cuda().eval()
        trained = dict(model.named_parameters())
        if packed:
            from packed_qwen import unpacked_parameters

            trained = unpacked_parameters(model)
        for name, parameter in reference.named_parameters():
            parameter.copy_(trained[name])
        losses = []
        with patch.object(modeling_qwen2, "apply_rotary_pos_emb", reference_rope):
            for batch in validation:
                hidden = reference.model(batch, use_cache=False).last_hidden_state[:, :-1].flatten(0, 1)
                logits = reference.lm_head(hidden).float()
                losses.append(float(F.cross_entropy(logits, batch[:, 1:].reshape(-1))))
        return losses

    def evaluate(step):
        start = time.perf_counter()
        values = validation_losses()
        evaluation_records.append({
            "step": step, "mean_loss": statistics.mean(values),
            "evaluation_seconds": time.perf_counter() - start,
        })
        return values

    def train_step(events=()):
        if events:
            events[0].record()
        loss = compute_loss(decode(tokens))
        if events:
            events[1].record()
        loss.backward()
        if events:
            events[2].record()
        for optimizer in step_after_backward:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if update_stream is not None:
            torch.cuda.current_stream().wait_stream(update_stream)
        if events:
            events[3].record()
        return loss.detach()

    try:
        if method == "hybrid_unpacked_fused_overlap_graph":
            from fused_grad_adam import fuse_linear_adam

            projections = [
                linear for layer in model.model.layers
                for linear in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
            ]
            fuse_linear_adam(projections, flash_optimizer, update_stream)
        elif backward_mode in ("serial", "parallel"):
            from parallel_ffn_backward import schedule_ffn_gradients

            schedule_ffn_gradients(model, flash_optimizer, update_stream, parallel=backward_mode == "parallel")
        elif method in FUSED_GRAD_MODELS:
            from fused_grad_adam import fuse_ffn_adam

            fuse_ffn_adam(model, flash_optimizer, update_stream, tile_group_rows=8 if backward_mode == "grouped_tiles" else 0,
                          tune_gate=backward_mode == "attention_tied_gate")
        if backward_mode in ("attention", "attention_tied", "attention_tied_gate"):
            from extended_fusion import fuse_attention

            fuse_attention(model, flash_optimizer, update_stream)
        if backward_mode in ("tied", "attention_tied", "attention_tied_gate"):
            from extended_fusion import fuse_tied

            fuse_tied(model.model.embed_tokens, overlap_head, flash_optimizer)
        elif method == "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph":
            from packed_qwen import overlap_tied_embedding_gradient

            overlap_tied_embedding_gradient(model.model.embed_tokens, overlap_head, flash_optimizer)
        if method in LIGER_MODELS:
            from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen2

            for name in ("Qwen2RMSNorm", "Qwen2MLP", "apply_rotary_pos_emb"):
                model_patches.append(patch.object(modeling_qwen2, name, getattr(modeling_qwen2, name)))
                model_patches[-1].start()
            apply_liger_kernel_to_qwen2(model=model, fused_linear_cross_entropy=False, swiglu=not packed)
        fp8_stats = None
        if fp8_mode is not None:
            from fp8_training import install
            overlap_head, fp8_stats = install(model, flash_optimizer, update_stream, overlap_head, fp8_mode)
        if backward_mode == "residual_norm":
            from residual_norm_backward import fuse_residual_backward

            fuse_residual_backward(model)
        if method in COMPILED_MODELS:
            for layer in model.model.layers:
                layer.compile(dynamic=False, fullgraph=True, options={"triton.cudagraphs": False})
        validation_before = validation_losses() if validation is not None else None
        if validation_before is not None:
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        steps = warmup_steps + timed_steps
        loop_start = time.perf_counter()
        for step in range(steps):
            torch.cuda.reset_peak_memory_stats()
            capturing = use_graph and step == warmup_steps
            if capturing:
                if flash_optimizer is not None and any(
                    not state["step"].is_cuda for state in flash_optimizer.state.values()
                ):
                    raise RuntimeError("CUDA Graph with FlashAdamW requires device step counters")
                graph = torch.cuda.CUDAGraph()
                if profile:
                    graph_events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)]
                setup_start = time.perf_counter()
                with torch.cuda.graph(graph, stream=warmup_stream):
                    graph_loss = train_step(graph_events)
                graph_setup_seconds = time.perf_counter() - setup_start
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if profile and not use_graph else []
            tracing = trace_replay and capturing
            if tracing:
                kernel_profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
                kernel_profile.start()
            start = time.perf_counter()
            if len(batches) > 1:
                tokens.copy_(batches[step])
            if graph is not None:
                graph.replay()
                loss = graph_loss
                events = graph_events
            elif warmup_stream is not None:
                if len(batches) > 1:
                    warmup_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup_stream):
                    loss = train_step()
            else:
                loss = train_step(events)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            all_step_seconds.append(elapsed)
            if tracing:
                kernel_profile.stop()
                print(kernel_profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=60), file=sys.stderr)
                import os
                if os.environ.get("TRACE_JSON"):
                    kernel_profile.export_chrome_trace(f"{os.environ['TRACE_JSON']}.{fp8_mode or 'A'}.json")
            allocated_peaks.append(torch.cuda.max_memory_allocated() / MIB)
            reserved_peaks.append(torch.cuda.max_memory_reserved() / MIB)
            losses.append(float(loss.detach()))
            del loss
            if not math.isfinite(losses[-1]):
                raise ValueError(f"Nonfinite loss at step {step + 1}")
            if step >= warmup_steps:
                durations.append(elapsed)
                if events:
                    phase_times.append([a.elapsed_time(b) for a, b in zip(events[:-1], events[1:])])
            if eval_every is not None:
                if (step + 1) % eval_every == 0 and step + 1 < steps:
                    values = evaluate(step + 1)
                    print(
                        f"{CUMULATIVE_METHODS.get(method, method)} {step + 1}/{steps}: "
                        f"training {statistics.mean(losses[-100:]):.5f}, heldout {statistics.mean(values):.5f}",
                        file=sys.stderr, flush=True,
                    )
            else:
                print(f"{backward_mode or method} {step + 1}: {elapsed:.3f}s, loss {losses[-1]:.6f}", file=sys.stderr, flush=True)

        validation_after = evaluate(steps) if validation is not None else None
        loop_and_eval_seconds = time.perf_counter() - loop_start
        if eval_every is not None:
            print(
                f"{CUMULATIVE_METHODS.get(method, method)} {steps}/{steps}: {loop_and_eval_seconds:.2f}s, "
                f"training {statistics.mean(losses[-100:]):.5f}, heldout {statistics.mean(validation_after):.5f}",
                file=sys.stderr, flush=True,
            )
        states = {p: state for optimizer in optimizers for p, state in optimizer.state.items()}
        updated = sum(int(states.get(p, {}).get("step", -1)) == steps for p in parameters)
        if updated != len(parameters) or any(p.grad is not None for p in parameters):
            raise ValueError("Expected every parameter to update once per step and all gradients to be cleared")
        after = sample_parameter_values(model)
        changed = sum(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
        if not changed or (len(batches) == 1 and losses[-1] >= losses[0]):
            raise ValueError("Expected weights to change and, for a fixed batch, loss to decrease")
        moment_dtypes = sorted({
            str(tensor.dtype)
            for state in states.values()
            for value in state.values()
            if isinstance(tensor := getattr(value, "_quantized", value), torch.Tensor)
        })
        if flash_optimizer is not None and not {"torch.int8", "torch.uint8"}.issubset(moment_dtypes):
            raise ValueError("Expected signed and unsigned 8-bit optimizer buffers")
        flash_parameter_count = sum(p.numel() for p in quantized_parameters)
        full_digest = None
        if hash_weights:
            digest = hashlib.sha256()
            for parameter in parameters:
                digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy())
            full_digest = digest.hexdigest()
        return {
            "full_final_weight_sha256": full_digest,
            "ablation": CUMULATIVE_METHODS.get(method),
            "ffn_backward_schedule": backward_mode,
            "cuda_graph": use_graph,
            "optimizer": optimizer_name,
            "gradient_release": release_gradients,
            "flash_parameter_count": flash_parameter_count,
            "flash_parameter_tensors": len(quantized_parameters),
            "bulk_parameter_tensors": len(bulk_parameters),
            "loss_implementation": loss_name,
            "liger_model_kernels": method in LIGER_MODELS,
            "fp8_linear_layers": method in FP8_MODELS or fp8_mode is not None,
            "fp8_lm_head": method == "hybrid_liger_model_fp8_head_graph" or bool(fp8_stats and fp8_stats["head"]),
            "fp8_stats": fp8_stats["finish"]() if fp8_stats else None,
            "packed_projections": packed,
            "fused_ffn_grad_adam": method in FUSED_GRAD_MODELS and backward_mode not in ("serial", "parallel"),
            "compiled_layers": method in COMPILED_MODELS,
            "cuda_graph_setup_seconds": graph_setup_seconds,
            "separate_optimizer_stream": update_stream is not None, "main_stream_priority": main_priority,
            "separate_lm_head_gradient": overlap_head is not None,
            "sparse_embedding_gradient": method == "hybrid_fused_grad_flash_ce_sparse_head_overlap_graph",
            "force_flash_attention": flash_attention,
            "median_phase_ms": dict(zip(
                ("forward_loss", "backward_with_gradient_release", "optimizer_after_backward"),
                (statistics.median(phase) for phase in zip(*phase_times)),
            )),
            "backward_and_update_ms": [backward + update for _, backward, update in phase_times],
            "median_step_seconds": statistics.median(durations),
            "timed_step_seconds": durations,
            "all_step_seconds": all_step_seconds,
            "loop_and_evaluation_seconds": loop_and_eval_seconds,
            "training_loop_seconds": loop_and_eval_seconds - sum(row["evaluation_seconds"] for row in evaluation_records),
            "peak_allocated_mib": max(allocated_peaks),
            "peak_reserved_mib": max(reserved_peaks),
            "allocated_mib_by_step": allocated_peaks,
            "losses": losses,
            "final_100_step_mean_loss": statistics.mean(losses[-100:]),
            "validation_curve": evaluation_records,
            "validation_loss_before": statistics.mean(validation_before) if validation_before is not None else None,
            "validation_loss_after": statistics.mean(validation_after) if validation_after is not None else None,
            "validation_batch_losses_after": validation_after,
            "updated_parameter_tensors": updated,
            "changed_sampled_parameter_tensors": changed,
            "initial_weight_sample_sha256": initial_digest or fingerprint(before),
            "final_weight_sample_sha256": fingerprint(after),
            "optimizer_tensor_dtypes": moment_dtypes,
        }
    finally:
        for model_patch in reversed(model_patches):
            model_patch.stop()
        if release is not None:
            release.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=("native", "combined"))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--blas", choices=("default", "cublas", "cublaslt"), default="default")
    parser.add_argument("--trace-replay", choices=METHODS)
    parser.add_argument("--quality-dir", type=Path)
    parser.add_argument("--timed-steps", type=int)
    parser.add_argument("--iterations", type=int, help="Total optimizer updates, including the three warmup steps")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--cumulative", action="store_true")
    parser.add_argument("--partial-results", type=Path)
    parser.add_argument("--backward-study", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.seq_len < 2:
        parser.error("Expose exactly one GPU and choose a sequence length of at least two")
    torch.set_num_threads(4)
    torch.backends.cuda.preferred_blas_library(args.blas)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selected_methods = (BACKWARD_REFERENCE,) if args.backward_study else CUMULATIVE_METHODS if args.cumulative else args.methods
    warmup_steps = 3 if not args.smoke or any(method.endswith("_graph") for method in selected_methods) else 1
    timed_steps = args.timed_steps if args.timed_steps is not None else (2 if args.smoke else 5)
    if args.iterations is not None:
        if args.smoke or args.quality_dir is None or args.timed_steps is not None or args.eval_every < 1:
            parser.error("Use --iterations with a real-text checkpoint, positive evaluation interval and no separate timed step count")
        timed_steps = args.iterations - warmup_steps
    if timed_steps < 1 or (args.smoke and args.quality_dir):
        parser.error("Choose positive timed steps and use pretrained validation separately from the smoke test")
    validation = None
    quality_info = None
    gradient_checks = None
    if args.smoke and args.backward_study:
        from parallel_ffn_backward import verify_gradients
        from residual_norm_backward import verify_residual_backward

        gradient_checks = {"matrix_products": verify_gradients(), "residual_norm": verify_residual_backward()}
    setup_start = time.perf_counter()
    if args.quality_dir:
        original, batches, validation, quality_info = quality_workload(
            args.quality_dir, args.seq_len, warmup_steps + timed_steps,
            validation_count=32 if args.iterations is not None else 8,
        )
    else:
        original, _ = seed_model("1.5b", args.smoke)
        batches = torch.randint(
            0, original.config.vocab_size, (1, 1, args.seq_len), generator=torch.Generator().manual_seed(5),
        ).cuda()
    shared_setup_seconds = time.perf_counter() - setup_start
    methods = [(mode, BACKWARD_REFERENCE, mode) for mode in BACKWARD_MODES] if args.backward_study else [
        (method, method, None) for method in dict.fromkeys(("native", *selected_methods))
    ]
    results = {}
    for name, method, backward_mode in methods:
        row = run(
            original, batches, validation, method, warmup_steps, timed_steps, args.profile,
            method == args.trace_replay, args.eval_every if args.iterations is not None else None, backward_mode,
        )
        results[name] = row
        if args.partial_results is not None:
            with args.partial_results.open("a") as progress:
                print(json.dumps({"method": name, "result": row}), file=progress)
    native = next(iter(results.values()))
    for method, row in results.items():
        if row["initial_weight_sample_sha256"] != native["initial_weight_sample_sha256"]:
            raise ValueError(f"Initial weight samples differ for {method}")
        differences = [abs(a - b) for a, b in zip(native["losses"], row["losses"], strict=True)]
        row["max_absolute_loss_difference"] = max(differences)
        row["passed_loss_tolerance"] = differences[0] <= 0.02 and max(differences) <= 0.05
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "precision": "BF16 weights; FP8 matmuls in the designated variants",
        "blas": args.blas,
        "attention": "SDPA in every group",
        "smoke": args.smoke,
        "parameters": sum(p.numel() for p in original.parameters()),
        "batch_size": 1,
        "sequence_length": args.seq_len,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "shared_setup_seconds": shared_setup_seconds,
        "quality_workload": quality_info,
        "gradient_checks": gradient_checks,
        "evaluation_model": "Unpacked Qwen2.5 with the original PyTorch inference path" if validation is not None else None,
        "max_absolute_loss_difference": max(row["max_absolute_loss_difference"] for row in results.values()),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
