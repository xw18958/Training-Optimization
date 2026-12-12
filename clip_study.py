"""Paired BiomedCLIP speed study on top of clip_training.py: rounds in alternating order, optional kernel traces.

  python clip_study.py --snapshot S --archive Z --modes int8_fused_graph int8_fused_prio_graph --rounds 2 --out R
  python clip_study.py --snapshot S --archive Z --modes int8_fused_graph --rounds 1 --trace-dir T --out R
"""

import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

import clip_training as ct


def gpu_state():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return out.splitlines()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=ct.METHODS, default=["int8_fused_graph", "int8_fused_prio_graph"])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--heldout", type=int, default=64)
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--iterations", type=int, help="clip_training's long protocol: full split, 256 held-out pairs")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    warmup = 3
    started = time.perf_counter()
    model, preprocess, tokenizer, checkpoint_sha256 = ct.load_model(a.snapshot)
    full = a.iterations is not None
    if full:
        a.steps, a.heldout = a.iterations - warmup, 256
    train, order, heldout, split_sha256, corpus_pairs = ct.load_data(
        a.archive, preprocess, tokenizer, a.batch * (warmup + a.steps), a.heldout, a.context, a.batch, full)
    original = copy.deepcopy(model).cuda()
    heldout_before = ct.retrieval(original, heldout, a.batch)
    del original
    rows = []
    report = dict(gpu=torch.cuda.get_device_name(), model="BiomedCLIP ViT-B/16 + PubMedBERT",
                  checkpoint_sha256=checkpoint_sha256, split_sha256=split_sha256, corpus_pairs=corpus_pairs,
                  batch_size=a.batch, text_context=a.context, warmup_steps=warmup, timed_steps=a.steps,
                  heldout_pairs=a.heldout, heldout_before=heldout_before, mode_order=a.modes, rounds=a.rounds,
                  full_split=full, fp8_env={k: v for k, v in os.environ.items() if k.startswith("CLIP_FP8")},
                  setup_ms=1000 * (time.perf_counter() - started), gpu_state_start=gpu_state(), command=sys.argv,
                  rows=rows)
    for i in range(a.rounds):
        for mode in (a.modes if i % 2 == 0 else a.modes[::-1]):
            before = gpu_state()
            r = ct.run(model, train, order, heldout, mode, a.batch, warmup, a.steps, a.eval_every if full else None,
                       a.trace_dir if i == 0 else None)
            r.update(mode=mode, trial=i, gpu_state_before=before, mean_step_ms=statistics.mean(r["timed_step_ms"]),
                     timed_total_ms=sum(r["timed_step_ms"]),
                     train_loss=statistics.mean(r["losses"][warmup:]))
            if rows and rows[0]["initial_sample_sha256"] != r["initial_sample_sha256"]:
                raise ValueError("Initial checkpoint samples differ by mode")
            rows.append(r)
            h = r["heldout"]
            print(f"{mode} round {i}: median {r['median_step_ms']:.2f} ms mean {r['mean_step_ms']:.2f} ms "
                  f"peak {r['peak_allocated_gib']:.3f} GiB train {r['train_loss']:.5f} heldout {h['contrastive_loss']:.5f} "
                  f"i2t@1 {h['image_to_text_r1']:.3f} t2i@1 {h['text_to_image_r1']:.3f}", file=sys.stderr, flush=True)
            a.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    report["gpu_state_end"] = gpu_state()
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
