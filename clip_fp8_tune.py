"""Autotune the fused FP8 dW + 8-bit AdamW + FP8-cache kernel for BiomedCLIP's FFN shapes (CUDA-Graph timing).
Writes results/clip_fp8_tuned.json (used by clip_training mode I) and every timing to results/clip_fp8_tune.jsonl."""

import json
from pathlib import Path

import torch

from fp8_ops import bench
from fp8_quant import E4, E5
from fp8_tune import DW_CONFIGS, state
from fused_grad_adam import _weight_gradient_adam

OUT = Path(__file__).resolve().parent / "results"
SHAPES = [(3072, 768, 1584), (768, 3072, 1584), (3072, 768, 1024), (768, 3072, 1024)]  # (rows, cols, padded tokens)
REP = 10


def main():
    best = {}
    for r, c, mp in SHAPES:
        s = state(r, c)
        xt = torch.randn((c, mp), device="cuda").to(E4)
        dyt = (torch.randn((r, mp), device="cuda") * 4).to(E5)
        cache = torch.zeros((r, c), device="cuda", dtype=E4)
        cache_t = torch.zeros((c, r), device="cuda", dtype=E4)
        one = torch.full((), 1e-2, device="cuda")
        amax, out = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        times = {}
        for bk, st, wp, g in DW_CONFIGS:
            grid = (r // 64 * (c // 64),) if g else (r // 64, c // 64)

            def run():
                for _ in range(REP):
                    _weight_gradient_adam[grid](
                        dyt, xt, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, mp, 1e-5, 0.9, 0.999,
                        1e-8, 64, 64, bk, g, None, None, None, None, None, None, None, None, one, one, cache, cache_t,
                        one, amax, cache_scale_out=out, dy_t=True, x_t=True, token_stride=mp, num_stages=st,
                        num_warps=wp)
            try:
                times[(bk, st, wp, g)] = bench(run) / REP
            except Exception as e:  # e.g. shared-memory overflow
                times[(bk, st, wp, g)] = float("inf")
                print("skip", (r, c, mp), (bk, st, wp, g), str(e).splitlines()[-1][:120], flush=True)
        key = f"{r}x{c}x{mp}"
        cfg = min(times, key=times.get)
        best[key] = list(cfg)
        row = dict(shape=key, default_ms=times[(128, 3, 8, 1)], best=list(cfg), best_ms=times[cfg],
                   all={f"{k}": v for k, v in times.items()})
        print(json.dumps({k: v for k, v in row.items() if k != "all"}), flush=True)
        with open(OUT / "clip_fp8_tune.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
    (OUT / "clip_fp8_tuned.json").write_text(json.dumps({"dw": best}, indent=1))


if __name__ == "__main__":
    main()
