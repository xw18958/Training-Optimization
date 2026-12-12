"""One-GPU BiomedCLIP pilot on cached ARCH PubMed image–caption pairs."""

import argparse
import copy
import gc
import hashlib
import io
import json
import math
import random
import statistics
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

from fused_grad_adam import fuse_linear_adam


METHODS = (
    "native", "native_graph", "int8_deferred_graph", "int8_release_graph", "int8_graph", "int8_fused_graph",
    "int8_fused_prio_graph", "int8_fused_prio_fp8_graph", "int8_fused_prio_fp8_tuned_graph",
    "int8_fused_prio_fp8e4_graph",
)
ABLATIONS = dict(zip(METHODS, ("A", "A+B", "A+B+C", "A+B+C+D", "A+B+C+D+E", "A+B+C+D+E+F", "A+B+C+D+E+F+G",
                               "A+B+C+D+E+F+G+H", "A+B+C+D+E+F+G+H+I", "A+B+C+D+E+F+G+H(E4M3 gradients)"),
                     strict=True))
# G (added 2026-12-13): F with the main (capture) stream at the highest CUDA priority, so main-stream kernels are
# dispatched before update-stream kernels whenever SMs free up. The math is identical to F.
# H (added 2026-12-13): G with every encoder projection in FP8 (clip_fp8.py); the FFN FP8 weight copies are written by
# the fused FP8 dW + AdamW epilogue. I: H with the fused FP8 dW + AdamW launches autotuned for CLIP's shapes.
LR = 1e-5
CHECKPOINT = "open_clip_pytorch_model.bin"
BIOCLIP_SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
SEED = 42


def load_model(snapshot):
    with (snapshot / CHECKPOINT).open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if checkpoint_sha256 != BIOCLIP_SHA256:
        raise ValueError("Cached BiomedCLIP checkpoint checksum mismatch")
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{snapshot.resolve()}", pretrained_hf=False, device="cpu", precision="fp32",
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model.to(dtype=torch.bfloat16)
    # Fix both groups' training objective across eager and replay, including attention dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return model, preprocess, tokenizer, checkpoint_sha256


def load_data(archive, preprocess, tokenizer, count, holdout, context, batch, full_split):
    with zipfile.ZipFile(archive) as data:
        captions = json.loads(data.read("pubmed_set/captions.json"))
        images = {
            PurePosixPath(name).stem: name for name in data.namelist()
            if name.startswith("pubmed_set/images/") and PurePosixPath(name).suffix.lower() in {".jpg", ".png"}
        }
        if len(images) != len(captions) or {row["uuid"] for row in captions.values()} != set(images):
            raise ValueError("ARCH PubMed archive image and caption inventories differ")
        pairs = [(row["uuid"], " ".join(row["caption"].split())) for row in captions.values()]
        random.Random(SEED).shuffle(pairs)
        chosen = []
        seen = set()
        for image_id, caption in pairs:
            key = caption.casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            chosen.append((image_id, caption))
            if not full_split and len(chosen) == count + holdout:
                break
        if len(chosen) < holdout + batch or (not full_split and len(chosen) != count + holdout):
            raise ValueError("Too few unique ARCH captions for this study")
        train_count = len(chosen) - holdout
        pixels = None
        for index, (image_id, _) in enumerate(chosen):
            with Image.open(io.BytesIO(data.read(images[image_id]))) as image:
                image_tensor = preprocess(image.convert("RGB"))
            if pixels is None:
                pixels = torch.empty((len(chosen), *image_tensor.shape), dtype=torch.bfloat16, pin_memory=full_split)
            pixels[index].copy_(image_tensor)
    input_ids = tokenizer(
        [caption for _, caption in chosen], max_length=context, padding="max_length", truncation=True,
        return_tensors="pt",
    ).input_ids
    fingerprint = hashlib.sha256("\n".join(image_id for image_id, _ in chosen).encode()).hexdigest()
    validation = pixels[train_count:].cuda(), input_ids[train_count:].cuda()
    if not full_split:
        train = pixels[:train_count].cuda(), input_ids[:train_count].cuda()
        return train, None, validation, fingerprint, len(captions)

    generator = torch.Generator().manual_seed(SEED + 1)
    epoch_length = train_count - train_count % batch
    epochs = [torch.randperm(train_count, generator=generator)[:epoch_length] for _ in range(math.ceil(count / epoch_length))]
    order = torch.cat(epochs)[:count].reshape(-1, batch)
    train = pixels[:train_count], input_ids[:train_count]
    return train, order, validation, fingerprint, len(captions)


def encode(model, images, tokens):
    image, text, scale = model(images, tokens)
    return image.float(), text.float(), scale.float()


def contrastive(logits, targets):
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) * 0.5


@torch.no_grad()
def retrieval(model, heldout, batch_size):
    model.eval()
    images = []
    texts = []
    for pixels, tokens in zip(*(tensor.split(batch_size) for tensor in heldout), strict=True):
        image, text, scale = encode(model, pixels, tokens)
        images.append(image)
        texts.append(text)
    logits = scale * (torch.cat(images) @ torch.cat(texts).T)
    targets = torch.arange(logits.size(0), device=logits.device)
    metrics = {"contrastive_loss": float(contrastive(logits, targets))}
    for direction, scores in (("image_to_text", logits), ("text_to_image", logits.T)):
        rankings = scores.topk(5, dim=1).indices.eq(targets[:, None])
        metrics[f"{direction}_r1"] = float(rankings[:, 0].float().mean())
        metrics[f"{direction}_r5"] = float(rankings.any(dim=1).float().mean())
    return metrics


def sample_weights(model):
    return {
        name: parameter.detach().flatten()[::max(1, parameter.numel() // 32)][:32].cpu().clone()
        for name, parameter in model.named_parameters()
    }


def optimizer_setup(model, method, capturable):
    large = [p for p in model.parameters() if p.numel() > 1_048_576] if method.startswith("int8") else []
    large_ids = {id(p) for p in large}
    native = torch.optim.AdamW(
        (p for p in model.parameters() if id(p) not in large_ids), lr=LR, weight_decay=0.0,
        fused=True, capturable=capturable,
    )
    if not large:
        return native, None, None, None, []

    from flashoptim import FlashAdamW, enable_gradient_release

    quantized = FlashAdamW(large, lr=LR, weight_decay=0.0, master_weight_bits=None)
    if method == "int8_deferred_graph":
        return native, quantized, None, None, []
    if method == "int8_release_graph":
        return native, quantized, enable_gradient_release(model, quantized), None, []
    update_stream = torch.cuda.Stream()

    def enqueue(parameter, group):
        update_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(update_stream):
            quantized.step_param(parameter, group)
        parameter.grad.record_stream(update_stream)
        return False

    release = enable_gradient_release(model, quantized, pre_step=enqueue)
    fused = []
    if method.startswith("int8_fused") and "fp8" in method:
        from clip_fp8 import install
        fused_names, _ = install(model, quantized, update_stream, large_ids, tuned="tuned" in method,
                                 grad_e4="fp8e4" in method)
        return native, quantized, release, update_stream, fused_names
    if method in ("int8_fused_graph", "int8_fused_prio_graph"):
        fused = [
            (name, module) for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and id(module.weight) in large_ids
            and (".mlp.fc" in name or name.endswith((".intermediate.dense", ".output.dense")))
        ]
        if not any(name.startswith("visual.") for name, _ in fused) or not any(name.startswith("text.") for name, _ in fused):
            raise ValueError("Expected compatible feed-forward linears in both encoders")
        fuse_linear_adam([module for _, module in fused], quantized, update_stream)
    return native, quantized, release, update_stream, [name for name, _ in fused]


def run(original, train, order, heldout, method, batch_size, warmup, steps, eval_every, trace_dir=None):
    gc.collect()
    torch.cuda.empty_cache()
    model = copy.deepcopy(original).cuda().train()
    before = sample_weights(model)
    use_graph = method != "native"
    native, quantized, hook, update_stream, fused = optimizer_setup(model, method, use_graph)
    images, tokens = [tensor[:batch_size].cuda().clone() for tensor in train]
    staging = [torch.empty_like(x[:batch_size], pin_memory=True) for x in train] if order is not None else None
    labels = torch.arange(batch_size, device="cuda")
    main_priority = torch.cuda.Stream.priority_range()[1] if "_prio" in method else 0
    capture_stream = torch.cuda.Stream(priority=main_priority) if use_graph else None
    graph = None
    capture_ms = None
    losses, times, all_times, peaks, reserved = [], [], [], [], []
    evaluation_records = []

    def train_step():
        image, text, scale = encode(model, images, tokens)
        loss = contrastive(scale * (image @ text.T), labels)
        loss.backward()
        native.step()
        native.zero_grad(set_to_none=True)
        if quantized is not None and hook is None:
            quantized.step()
            quantized.zero_grad(set_to_none=True)
        if update_stream is not None:
            torch.cuda.current_stream().wait_stream(update_stream)
        return loss.detach()

    def evaluate(iteration):
        evaluation_start = time.perf_counter()
        # Use the same unmodified OpenCLIP inference path for every checkpoint.
        evaluation = copy.deepcopy(original).cuda()
        evaluation.load_state_dict(model.state_dict())
        metrics = retrieval(evaluation, heldout, batch_size)
        evaluation_ms = 1000 * (time.perf_counter() - evaluation_start)
        evaluation_records.append({"step": iteration, "evaluation_ms": evaluation_ms, **metrics})
        return metrics

    try:
        torch.cuda.synchronize()
        loop_start = time.perf_counter()
        for step in range(warmup + steps):
            torch.cuda.reset_peak_memory_stats()
            if use_graph and step == warmup:
                if quantized is not None and any(not state["step"].is_cuda for state in quantized.state.values()):
                    raise RuntimeError("The CUDA Graph FlashOptim patch is required")
                start = time.perf_counter()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    static_loss = train_step()
                capture_ms = 1000 * (time.perf_counter() - start)
            start = time.perf_counter()
            if staging is None:
                window = slice(step * batch_size, (step + 1) * batch_size)
                images.copy_(train[0][window])
                tokens.copy_(train[1][window])
            else:
                for source, buffer, target in zip(train, staging, (images, tokens), strict=True):
                    torch.index_select(source, 0, order[step], out=buffer)
                    target.copy_(buffer, non_blocking=True)
            if graph is not None:
                graph.replay()
                loss = static_loss
            elif capture_stream is not None:
                capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(capture_stream):
                    loss = train_step()
            else:
                loss = train_step()
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            value = float(loss)
            if not math.isfinite(value):
                raise RuntimeError(f"{method} step {step + 1} has nonfinite loss")
            losses.append(value)
            all_times.append(elapsed)
            if step >= warmup:
                times.append(elapsed)
            peaks.append(torch.cuda.max_memory_allocated())
            reserved.append(torch.cuda.max_memory_reserved())
            if eval_every and (step + 1) % eval_every == 0 and step + 1 < warmup + steps:
                metrics = evaluate(step + 1)
                print(f"{ABLATIONS[method]} step {step + 1}: training loss {statistics.mean(losses[-100:]):.5f}, heldout {metrics['contrastive_loss']:.5f}", file=sys.stderr, flush=True)
        metrics = evaluate(warmup + steps)
        loop_ms = 1000 * (time.perf_counter() - loop_start)
        traced = 0
        if trace_dir is not None and graph is not None:
            # Profile three extra replays after evaluation; they are not part of the timed or evaluated run, but they
            # are real updates, so the per-parameter step check below counts them.
            traced = 3
            from torch.profiler import ProfilerActivity, profile
            trace_dir.mkdir(parents=True, exist_ok=True)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace_dir / f"{method}.json"))
        print(f"{ABLATIONS[method]}: {warmup + steps} steps in {loop_ms:.1f} ms, heldout {metrics['contrastive_loss']:.5f}", file=sys.stderr, flush=True)

        states = dict(native.state)
        if quantized is not None:
            states.update(quantized.state)
            if not any(
                isinstance(buffer := getattr(value, "_quantized", None), torch.Tensor) and buffer.dtype == torch.int8
                for state in quantized.state.values() for value in state.values()
            ):
                raise ValueError("Expected actual 8-bit optimizer states")
        named = dict(model.named_parameters())
        skipped = [name for name, param in named.items()
                   if int(states.get(param, {}).get("step", -1)) != warmup + steps + traced]
        if skipped or any(parameter.grad is not None for parameter in named.values()):
            raise ValueError(f"Expected one update per parameter per step and cleared gradients. Skipped: {skipped}")
        after = sample_weights(model)
        changed = {
            prefix: sum(name.startswith(prefix) and not torch.equal(value, after[name]) for name, value in before.items())
            for prefix in ("visual.", "text.")
        }
        if not all(changed.values()):
            raise RuntimeError("No weight changes detected in one of the CLIP encoders")
        digest = hashlib.sha256()
        for name, sample in before.items():
            digest.update(name.encode())
            digest.update(sample.view(torch.uint16).numpy().tobytes())
        return {
            "median_step_ms": statistics.median(times), "timed_step_ms": times,
            "ablation": ABLATIONS[method], "all_step_ms": all_times,
            "loop_and_evaluation_ms": loop_ms,
            "training_loop_total_ms": loop_ms - sum(row["evaluation_ms"] for row in evaluation_records),
            "peak_allocated_gib": max(peaks) / 2**30, "peak_reserved_gib": max(reserved) / 2**30,
            "graph_capture_ms": capture_ms, "profiled_extra_replays_after_evaluation": traced, "losses": losses, "mean_training_loss": statistics.mean(losses),
            "final_100_step_mean_loss": statistics.mean(losses[-100:]),
            "heldout": metrics, "heldout_curve": evaluation_records,
            "features": {
                "cuda_graph": use_graph, "hybrid_8bit_adamw": quantized is not None,
                "immediate_release": hook is not None, "separate_update_stream": update_stream is not None,
                "main_stream_priority": main_priority,
                "fused_ffn_weight_gradient_update": bool(fused),
            },
            "initial_sample_sha256": digest.hexdigest(), "updated_parameter_tensors": len(named),
            "changed_sampled_tensors_by_encoder": changed, "fused_weight_gradients": fused,
            "fp8_stats": model._fp8_report() if hasattr(model, "_fp8_report") else None,
        }
    finally:
        if hook is not None:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--iterations", type=int, help="Total updates including warmup, using the full training split")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.batch < 2 or args.steps < 1 or not 2 <= args.context <= 256:
        parser.error("Expose one GPU and use batch >= 2, context 2–256, and positive step count")
    torch.set_num_threads(4)
    warmup = 3
    if (args.iterations is not None and (args.smoke or args.iterations <= warmup)) or args.eval_every < 1:
        parser.error("Choose total iterations greater than warmup, separately from smoke mode")
    batch, context, steps, heldout_count = (2, 32, 2, 8) if args.smoke else (args.batch, args.context, args.steps, 64)
    full_split = args.iterations is not None
    if full_split:
        steps, heldout_count = args.iterations - warmup, 256
    setup_started = time.perf_counter()
    model, preprocess, tokenizer, checkpoint_sha256 = load_model(args.snapshot)
    train, order, heldout, split_sha256, corpus_pairs = load_data(
        args.archive, preprocess, tokenizer, batch * (warmup + steps), heldout_count, context, batch, full_split,
    )
    original = copy.deepcopy(model).cuda()
    heldout_before = retrieval(original, heldout, batch)
    del original
    shared_setup_ms = 1000 * (time.perf_counter() - setup_started)
    methods = dict.fromkeys(("native", *args.methods))
    results = {
        method: run(model, train, order, heldout, method, batch, warmup, steps, args.eval_every if full_split else None)
        for method in methods
    }
    base = results["native"]
    for row in results.values():
        if row["initial_sample_sha256"] != base["initial_sample_sha256"]:
            raise ValueError("Initial checkpoint samples differ by method")
        row["max_step_loss_difference"] = max(abs(a - b) for a, b in zip(base["losses"], row["losses"], strict=True))
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "model": "BiomedCLIP ViT-B/16 + PubMedBERT",
        "checkpoint_sha256": checkpoint_sha256, "split_sha256": split_sha256, "seed": SEED, "smoke": args.smoke,
        "parameters": sum(p.numel() for p in model.parameters()), "weights": "BF16", "dropout": 0,
        "dataset": "ARCH PubMed subset", "corpus_pairs": corpus_pairs, "train_pairs": batch * (warmup + steps),
        "unique_training_pairs_in_split": train[0].size(0), "shared_setup_ms": shared_setup_ms,
        "heldout_pairs": heldout_count, "batch_size": batch, "text_context": context,
        "warmup_steps": warmup, "timed_steps": steps, "heldout_before": heldout_before, "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
