"""Layout microbenchmark for the fused FP8 weight-gradient + 8-bit AdamW kernel and an FP8 Triton dX kernel.

Question: can Triton's FP8 tl.dot on SM89 consume the natural token-major operands (dy [T, N], x [T, K]) as fast as
token-contiguous (transposed) copies? The answer decides whether quantization must also write transposed copies.
Uses disposable weights and optimizer buffers only.
"""
import json
import sys

import torch
import triton
import triton.language as tl

from fp8_ops import E4, E5, bench, mm
from fused_grad_adam import _weight_gradient_adam

SHAPES = {  # name: (outputs, inputs, tokens)
    "gate_up": (17920, 1536, 512), "down": (1536, 8960, 512),
    "qkv": (2048, 1536, 512), "o": (1536, 1536, 512), "head": (151936, 1536, 511),
}
# Baseline BF16 launch settings copied from fuse_linear_adam / extended_fusion.launch.
BF16_CFG = {"gate_up": (64, 3, 1, False), "down": (32, 3, 0, False), "qkv": (64, 4, 0, True),
            "o": (64, 4, 0, True), "head": (64, 3, 4, True)}


def state(r, c):
    z = lambda shape, dt: torch.zeros(shape, device="cuda", dtype=dt)
    w = (torch.randn((r, c), device="cuda") * 0.02).to(torch.bfloat16)
    return dict(w=w, m=z((r, c), torch.int8), ms=z((r, c // 32), torch.float16), v=z((r, c), torch.uint8),
                vs=z((r, c // 32), torch.float16), step=z((), torch.int64).fill_(3))


def launch(s, dy, x, tokens, bk, stages, group, runtime, warps=4, fp8=None, dy_t=False, x_t=False, cache=None):
    r, c = s["w"].shape
    grid = (r // 64 * (c // 64),) if group else (r // 64, c // 64)
    rt = (0.9, 0.999, 1e-5, 1e-8, 0.0) if runtime else (None,) * 5
    sc = fp8 if fp8 is not None else (None, None)
    ca = cache if cache is not None else (None,) * 4
    _weight_gradient_adam[grid](
        dy, x, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, tokens, 1e-5, 0.9, 0.999, 1e-8,
        64, 64, bk, group, None, None, None, *rt, *sc, *ca, dy_t=dy_t, x_t=x_t, token_stride=512,
        num_stages=stages, num_warps=warps)


@triton.jit
def _dx_fp8(dy, w, sy, sw, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[M, K] = dy[M, N] @ w[N, K]; w is the row-major FP8 weight (reduction dim N is not contiguous).
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BK), tl.float32)
    for t in range(N // BN):
        n = t * BN + tl.arange(0, BN)
        a = tl.load(dy + rows[:, None] * N + n[None, :], rows[:, None] < M, 0.)
        b = tl.load(w + n[:, None] * K + cols[None, :])
        acc = tl.dot(a, b, acc)
    acc = acc * (tl.load(sy) * tl.load(sw))
    tl.store(out + rows[:, None] * K + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M)


def main():
    torch.manual_seed(0)
    names = sys.argv[1:] or list(SHAPES)
    for name in names:
        r, c, n = SHAPES[name]
        s = state(r, c)
        dy = (torch.randn((n, r), device="cuda") * 1e-3).to(torch.bfloat16)
        x = torch.randn((n, c), device="cuda").to(torch.bfloat16)
        bk, stages, group, runtime = BF16_CFG[name]
        row = dict(shape=name, outputs=r, inputs=c, tokens=n)
        row["bf16_fused_ms"] = bench(lambda: launch(s, dy, x, n, bk, stages, group, runtime))
        one = torch.ones((), device="cuda")
        dy8, x8 = dy.to(E5), x.to(E4)
        dyt = torch.zeros((r, 512), device="cuda", dtype=E5)
        xt = torch.zeros((c, 512), device="cuda", dtype=E4)
        dyt[:, :n] = dy8.T
        xt[:, :n] = x8.T
        cache, cache_t = torch.empty((r, c), device="cuda", dtype=E4), torch.empty((c, r), device="cuda", dtype=E4)
        amax = torch.zeros((), device="cuda")
        results = {}
        for layout, (a, b, ta, tb) in {"natural": (dy8, x8, False, False), "dy_t": (dyt, x8, True, False),
                                         "both_t": (dyt, xt, True, True)}.items():
            for bk8, st, wp in [(64, 3, 4), (128, 3, 4), (128, 4, 8), (64, 4, 8)]:
                key = f"{layout}_bk{bk8}_s{st}_w{wp}"
                try:
                    results[key] = bench(lambda: launch(s, a, b, n, bk8, st, group, runtime, wp, (one, one), ta, tb))
                except Exception as e:  # record compile failures instead of silently skipping
                    results[key] = "error: " + str(e)[-200:]
        row["fp8_fused_ms"] = results
        best = min((v, k) for k, v in results.items() if isinstance(v, float))
        row["fp8_best"] = best
        layout = best[1].split("_bk")[0]
        a, b = {"natural": (dy8, x8), "dy_t": (dyt, x8), "both_t": (dyt, xt)}[layout]
        bk8, st, wp = [int(t[1:] if t[0] != "b" else t[2:]) for t in best[1].split("_")[-3:]]
        flags = (layout != "natural", layout == "both_t")
        row["fp8_best_with_cache_ms"] = bench(lambda: launch(s, a, b, n, bk8, st, group, runtime, wp, (one, one),
                                                               *flags, cache=(cache, cache_t, one, amax)))
        row["fp8_best_with_row_cache_ms"] = bench(lambda: launch(s, a, b, n, bk8, st, group, runtime, wp,
                                                                   (one, one), *flags, cache=(cache, None, one, amax)))
        # dX: cuBLASLt with transposed FP8 weight copy vs Triton reading the row-major FP8 weight.
        if name != "head":
            w8 = s["w"].to(E4)
            w8t = w8.T.contiguous()
            dym = dy8.contiguous()
            row["dx_bf16_ms"] = bench(lambda: dy.mm(s["w"]))
            row["dx_scaled_mm_wt_ms"] = bench(lambda: mm(dym, w8t, one, one))
            out = torch.empty((n, c), device="cuda", dtype=torch.bfloat16)
            tri = {}
            for bm, bn, bk_, st, wp in [(64, 64, 128, 3, 4), (128, 64, 128, 3, 8), (64, 128, 64, 3, 4),
                                        (128, 128, 64, 3, 8)]:
                try:
                    grid = (triton.cdiv(n, bm), c // bk_)
                    tri[f"{bm}x{bn}x{bk_}_s{st}_w{wp}"] = bench(
                        lambda: _dx_fp8[grid](dym, w8, one, one, out, n, r, c, bm, bn, bk_, num_stages=st, num_warps=wp))
                except Exception as e:
                    tri[f"{bm}x{bn}x{bk_}_s{st}_w{wp}"] = "error: " + str(e)[-200:]
            row["dx_triton_row_major_w_ms"] = tri
        print(json.dumps(row), flush=True)
        del s, dy, x, dy8, x8, dyt, xt, cache, cache_t
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
