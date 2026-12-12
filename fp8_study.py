"""FP8 study entry point for the single-RTX-4090 Qwen2.5-1.5B trainer (keeps the BF16 path runnable).

  --microbench            real-shape FP8 GEMM / fused-kernel microbenchmarks
  --check                 Level 1: kernel-level numerics vs references with identical FP8 inputs
  --smoke                 Level 2: two-layer, real-width Qwen, 5 steps with CUDA Graph, every mode
  --quality-dir D --modes A B ... --rounds 2    paired short trials (3 warmup + 20 timed, reverse order per round)
  --quality-dir D --confirm-best MODE --seeds 101 102 103   independent confirmation on other data orders
  --trace MODE            kernel-level profile of one CUDA Graph replay
"""
import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

import combined_training as c

BASE = dict(method=c.BACKWARD_REFERENCE, backward_mode="attention_tied_gate")


def gpu_state():
    q = "index,name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return dict(gpus=out, compute_apps=procs)
    except Exception as e:  # informational only
        return dict(error=str(e))


def one_run(model, data, val, mode, warm, steps, hash_weights=False, trace=False):
    torch.cuda.synchronize()
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    start_mib = torch.cuda.memory_allocated() / c.MIB
    r = c.run(model, data, val, BASE["method"], warm, steps, True, trace, backward_mode=BASE["backward_mode"],
              hash_weights=hash_weights, fp8_mode=None if mode == "A" else mode)
    r["initial_allocated_mib"] = start_mib
    r.update(mode=mode, timed_s=sum(r["timed_step_seconds"]), train_loss=statistics.mean(r["losses"][warm:]),
             peak_gib=r["peak_allocated_mib"] / 1024, peak_reserved_gib=r["peak_reserved_mib"] / 1024,
             mean_step_ms=1000 * sum(r["timed_step_seconds"]) / steps,
             bw_ms=statistics.mean(r["backward_and_update_ms"]))
    return r


def study(args):
    torch.use_deterministic_algorithms(args.deterministic)
    warm, steps = 3, args.steps
    model, data, val, meta = c.quality_workload(args.quality_dir, 512, warm + steps, validation_count=args.val_count,
                                                train_seed=args.train_seed, validation_offset=args.val_offset)
    rows = []
    report = dict(gpu=torch.cuda.get_device_name(), workload=meta, warmup=warm, timed=steps, batch=1, seq=512,
                  params=sum(p.numel() for p in model.parameters()), rows=rows, mode_order=args.modes,
                  train_seed=args.train_seed, validation_offset=args.val_offset, lr=c.LR, betas=c.BETAS, eps=c.EPS,
                  deterministic=args.deterministic, gpu_state_start=gpu_state(), command=sys.argv)
    for i in range(args.rounds):
        for mode in (args.modes if i % 2 == 0 else args.modes[::-1]):
            before = gpu_state()
            r = one_run(model, data, val, mode, warm, steps, args.deterministic)
            r.update(trial=i, gpu_state_before=before)
            if rows:
                assert rows[0]["initial_weight_sample_sha256"] == r["initial_weight_sample_sha256"]
                assert rows[0]["validation_loss_before"] == r["validation_loss_before"]
            rows.append(r)
            print(f"{mode} round {i}: {r['timed_s']:.4f}s ({r['mean_step_ms']:.2f} ms/step) peak {r['peak_gib']:.3f} GiB "
                  f"train {r['train_loss']:.5f} val {r['validation_loss_after']:.5f}", file=sys.stderr, flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    report["gpu_state_end"] = gpu_state()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


def trace(args):
    warm = 3
    model, data, val, meta = c.quality_workload(args.quality_dir, 512, warm + 2, validation_count=1)
    for mode in args.modes:
        r = one_run(model, data, None, mode, warm, 2, trace=True)
        print(mode, r["mean_step_ms"], r["median_phase_ms"], file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quality-dir", type=Path)
    p.add_argument("--modes", nargs="+", default=["A"])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--train-seed", type=int, default=42)
    p.add_argument("--val-count", type=int, default=8)
    p.add_argument("--val-offset", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--microbench", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm-best")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    if args.trace:
        trace(args)
    elif args.microbench:
        import fp8_layout_bench
        import fp8_ops
        fp8_ops.micro()
        fp8_layout_bench.main()
    elif args.check:
        import fp8_check
        print(json.dumps(fp8_check.run_all(), indent=2))
    elif args.smoke:
        import fp8_check
        print(json.dumps(fp8_check.smoke(args.modes), indent=2))
    elif args.confirm_best:
        base_out = args.out
        for seed in args.seeds:
            args.train_seed, args.val_offset, args.val_count = seed, 8, 32
            args.modes, args.rounds = ["A", args.confirm_best], 1
            args.out = base_out.with_name(f"{base_out.stem}_seed{seed}{base_out.suffix}")
            study(args)
    else:
        study(args)


if __name__ == "__main__":
    main()
