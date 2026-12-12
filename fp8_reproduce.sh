#!/usr/bin/env bash
# One-click reproduction of the FP8 study on an RTX 4090 server (run from any directory).
# Formal timing uses GPU 0 alone (A is re-measured in every round, so all comparisons are paired on one card);
# checks, tuning and the seed confirmation use GPU 1.
set -euo pipefail
source "${WORK_DIR:?set WORK_DIR to this repository}/fp8_env.sh"   # cd + PYTHONPATH + caches; defines $py and $DATA

# Level 1: kernel numerics vs references with identical FP8 inputs (bit-exact casts, cache, producers, dW+AdamW)
CUDA_VISIBLE_DEVICES=1 $py -B fp8_study.py --check > results/fp8_check.json
# Level 2: two-layer real-width Qwen, 5 steps under CUDA Graph, every mode
CUDA_VISIBLE_DEVICES=1 $py -B fp8_study.py --smoke --modes A B C C4 D E1post E1 E2 E3row E3norm E F G H \
  > results/fp8_smoke.json
# Phase 1 microbenchmarks (scaled_mm/cuBLASLt, Triton layouts) and the autotuning that mode H reads
CUDA_VISIBLE_DEVICES=1 $py -B fp8_study.py --microbench
CUDA_VISIBLE_DEVICES=1 $py -B fp8_tune.py dw dx overheads variants    # writes results/fp8_tuned.json
# Level 3 / formal cumulative ablation: 3 warmup + 20 timed steps, 2 rounds (forward then reverse order)
CUDA_VISIBLE_DEVICES=0 $py -B fp8_study.py --quality-dir "$DATA" \
  --modes A B C C4 D E1post E1 E2 E3row E3norm E F G H --rounds 2 --out results/fp8_cumulative.json
# Best candidate vs A on three other data orders and 32 other held-out batches
CUDA_VISIBLE_DEVICES=1 $py -B fp8_study.py --quality-dir "$DATA" --confirm-best H --seeds 101 102 103 \
  --out results/fp8_confirm.json
# Kernel-time breakdown (one CUDA Graph replay per ladder mode) and the summary tables
CUDA_VISIBLE_DEVICES=0 TRACE_JSON="$TMPDIR/traces/formal" $py -B fp8_study.py --trace --quality-dir "$DATA" \
  --modes A B C D E F G H 2> results/fp8_trace_formal.txt
python3 fp8_breakdown.py "$TMPDIR/traces/formal" A B C D E F G H > results/fp8_kernel_breakdown.json
python3 fp8_summary.py --study results/fp8_cumulative.json \
  --confirm results/fp8_confirm_seed101.json results/fp8_confirm_seed102.json results/fp8_confirm_seed103.json \
  --breakdown results/fp8_kernel_breakdown.json --out results/fp8_summary
sha256sum results/fp8_*.json results/fp8_*.jsonl results/fp8_summary.md > results/fp8_SHA256SUMS
