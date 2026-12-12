"""Matched short paired Qwen trials with separate setup, evaluation and timed steps."""
import argparse
import gc
import json
import statistics
from pathlib import Path

import torch
import combined_training as c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quality-dir", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--modes", nargs="+", default=["current", "attention", "attention_tied", "attention_tied_gate"])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    warm = 3
    steps = 2 if args.smoke else args.steps
    seq = 128 if args.smoke else 512
    if args.quality_dir:
        assert not args.smoke
        model, data, val, meta = c.quality_workload(args.quality_dir, seq, warm+steps)
    else:
        model, _ = c.seed_model("1.5b", args.smoke)
        data = torch.randint(0, model.config.vocab_size, (1, 1, seq), generator=torch.Generator().manual_seed(5)).cuda()
        val, meta = None, {"dataset": "fixed synthetic"}
    rows = []
    report = dict(gpu=torch.cuda.get_device_name(), workload=meta, warmup=warm, timed=steps,
                  batch=1, seq=seq, params=sum(p.numel() for p in model.parameters()), rows=rows,
                  precision="BF16", lr=c.LR, betas=c.BETAS, eps=c.EPS, deterministic=args.deterministic)
    for i in range(args.rounds):
        for mode in (args.modes if i % 2 == 0 else args.modes[::-1]):
            assert mode in ("current", "attention", "attention_tied", "tied", "attention_tied_gate")
            torch.cuda.synchronize()
            gc.collect()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            start_mib = torch.cuda.memory_allocated() / c.MIB
            r = c.run(model, data, val, c.BACKWARD_REFERENCE, warm, steps, True, False,
                      backward_mode=mode, hash_weights=args.deterministic)
            r["initial_allocated_mib"] = start_mib
            if rows:
                assert rows[0]["initial_weight_sample_sha256"] == r["initial_weight_sample_sha256"]
                assert rows[0]["validation_loss_before"] == r["validation_loss_before"]
            r.update(trial=i, timed_s=sum(r["timed_step_seconds"]), train_loss=statistics.mean(r["losses"][warm:]),
                     peak_gib=r["peak_allocated_mib"]/1024, bw_ms=statistics.mean(r["backward_and_update_ms"]))
            rows.append(r)
            print(mode, i, r["timed_s"], r["peak_gib"], r["train_loss"], r["validation_loss_after"], flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
