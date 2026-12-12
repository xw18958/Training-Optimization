"""Kernel autotuning and overhead microbenchmarks for the FP8 study (disposable weights; CUDA Graph timing).

Writes results/fp8_kernels.jsonl (every timing) and results/fp8_tuned.json (best launch settings, used by mode H):
  dw: fused FP8 weight-gradient + 8-bit AdamW + FP8 cache epilogue, per projection kind (block_k, stages, warps, group)
  dx: FP8 input-gradient kernel per (N, K) (BM, BN, BK, stages, warps, group[, split])
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

import fp8_quant as fq
from fp8_ops import bench
from fp8_quant import E4, E5, ScaleBank, dx_fp8, fw_fp8
from fused_grad_adam import _weight_gradient_adam

OUT = Path(__file__).resolve().parent / "results"
SHAPES = {"gate": (17920, 1536), "down": (1536, 8960), "qkv": (2048, 1536), "o": (1536, 1536)}
BF16_CFG = {"gate": (64, 3, 1), "down": (32, 3, 0), "qkv": (64, 4, 0), "o": (64, 4, 0)}  # baseline launches
DW_CONFIGS = [(bk, st, wp, g) for bk, st, wp in [(64, 3, 4), (64, 4, 4), (128, 3, 4), (128, 4, 4), (128, 3, 8),
                                                 (128, 4, 8)] for g in (0, 1)]
DX_CONFIGS = [(bm, bn, bk, st, wp, 8) for bm, bn, bk, st, wp in [
    (64, 64, 128, 3, 4), (64, 128, 128, 3, 4), (64, 64, 128, 4, 4), (128, 64, 128, 3, 8), (128, 128, 128, 3, 8),
    (64, 64, 256, 3, 8), (64, 128, 64, 3, 4), (128, 64, 64, 3, 4), (128, 128, 64, 3, 8), (64, 64, 64, 4, 4),
    (128, 64, 256, 3, 8), (64, 128, 256, 3, 8)]]
HEAD_DX = [(bm, bn, bk, st, wp, 8, sp) for sp in (4, 8, 16) for bm, bn, bk, st, wp in [
    (64, 64, 128, 3, 4), (64, 128, 128, 3, 4), (128, 64, 128, 3, 8), (128, 128, 128, 3, 8), (64, 64, 256, 3, 8),
    (128, 64, 256, 3, 8)]]


def log(row):
    print(json.dumps(row), flush=True)
    with open(OUT / "fp8_kernels.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def state(r, c):
    z = lambda shape, dt: torch.zeros(shape, device="cuda", dtype=dt)
    return dict(w=(torch.randn((r, c), device="cuda") * 0.02).to(torch.bfloat16), m=z((r, c), torch.int8),
                ms=z((r, c // 32), torch.float16), v=z((r, c), torch.uint8), vs=z((r, c // 32), torch.float16),
                step=z((), torch.int64).fill_(3))


def try_bench(fn):
    try:
        return bench(fn)
    except Exception as e:  # record failures (e.g. shared-memory overflow) instead of hiding them
        return "error: " + str(e).splitlines()[-1][:160]


def tune_dw():
    best = {}
    for kind, (r, c) in SHAPES.items():
        s = state(r, c)
        runtime = (0.9, 0.999, 1e-5, 1e-8, 0.0) if kind in ("qkv", "o") else (None,) * 5
        x = torch.randn((512, c), device="cuda").to(torch.bfloat16)
        dy = (torch.randn((512, r), device="cuda") * 1e-3).to(torch.bfloat16)
        bk, st, g = BF16_CFG[kind]
        grid0 = (r // 64 * (c // 64),) if g else (r // 64, c // 64)
        base = bench(lambda: _weight_gradient_adam[grid0](
            dy, x, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8, 64, 64,
            bk, g, None, None, None, *runtime, num_stages=st))
        one = torch.full((), 1.0, device="cuda")
        xt = x.to(E4).T.contiguous()
        dyt = dy.to(E5).T.contiguous()
        cache = torch.empty((r, c), device="cuda", dtype=E4)
        amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        times = {}
        for bk, st, wp, g in DW_CONFIGS:
            grid = (r // 64 * (c // 64),) if g else (r // 64, c // 64)
            times[f"{bk},{st},{wp},{g}"] = try_bench(lambda: _weight_gradient_adam[grid](
                dyt, xt, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8,
                64, 64, bk, g, None, None, None, *runtime, one, one, cache, None, one, amax,
                cache_scale_out=out_scale, dy_t=True, x_t=True, token_stride=512, num_stages=st, num_warps=wp))
        ok = {k: v for k, v in times.items() if isinstance(v, float)}
        pick = min(ok, key=ok.get)
        best[kind] = [int(t) for t in pick.split(",")]
        log(dict(kernel="dw_fused_adam", kind=kind, bf16_baseline_ms=base, fp8_ms=times, best=pick,
                 best_ms=ok[pick], speedup_vs_bf16=base / ok[pick]))
        del s, x, dy, xt, dyt, cache
        torch.cuda.empty_cache()
    return best


def tune_dx():
    best = {}
    for kind, (n_out, k_in) in SHAPES.items():
        w = (torch.randn((n_out, k_in), device="cuda") * 0.02).to(torch.bfloat16)
        dy = (torch.randn((512, n_out), device="cuda") * 1e-3).to(torch.bfloat16)
        w8, dy8 = w.to(E4), dy.to(E5)
        one = torch.full((), 1.0, device="cuda")
        base = bench(lambda: dy.mm(w))
        times = {}
        for cfg in DX_CONFIGS:
            if n_out % cfg[1] or k_in % cfg[2]:
                continue
            fq.DX_CFG[(n_out, k_in)] = cfg
            times[",".join(map(str, cfg))] = try_bench(lambda: dx_fp8(dy8, one, w8, one))
        fq.DX_CFG.pop((n_out, k_in), None)
        ok = {k: v for k, v in times.items() if isinstance(v, float)}
        pick = min(ok, key=ok.get)
        no_promote = bench(lambda: dx_fp8(dy8, one, w8, one, promote=False))
        wt = w8.T.contiguous()
        scaled = bench(lambda: torch._scaled_mm(dy8, wt.T, one, one, out_dtype=torch.bfloat16))
        best[f"{n_out}x{k_in}"] = [int(t) for t in pick.split(",")]
        log(dict(kernel="dx", kind=kind, bf16_mm_ms=base, fp8_ms=times, best=pick, best_ms=ok[pick],
                 default_no_promotion_ms=no_promote, scaled_mm_with_transposed_copy_ms=scaled,
                 speedup_vs_bf16=base / ok[pick]))
    # Tied head: BF16 gradient quantized in registers (static power-of-two scale), split reduction.
    v, k_in = 151936, 1536
    w = (torch.randn((v, k_in), device="cuda") * 0.02).to(torch.bfloat16)
    g = (torch.randn((511, v), device="cuda") * 1e-6).to(torch.bfloat16)
    w8 = w.to(E4)
    s = torch.full((), 2.0 ** -24, device="cuda")
    base = bench(lambda: g.mm(w))
    times = {}
    for cfg in HEAD_DX:
        fq.DX_CFG[(v, k_in)] = cfg
        times[",".join(map(str, cfg))] = try_bench(lambda: dx_fp8(g, s, w8, s, a_bf16=True))
    fq.DX_CFG.pop((v, k_in), None)
    ok = {k: t for k, t in times.items() if isinstance(t, float)}
    pick = min(ok, key=ok.get)
    best[f"{v}x{k_in}"] = [int(t) for t in pick.split(",")]
    x = torch.randn((511, k_in), device="cuda").to(torch.bfloat16)
    x8 = x.to(E4)
    log(dict(kernel="dx", kind="head", bf16_mm_ms=base, fp8_ms=times, best=pick, best_ms=ok[pick],
             speedup_vs_bf16=base / ok[pick], head_forward_bf16_ms=bench(lambda: F.linear(x, w)),
             head_forward_fp8_ms=bench(lambda: fw_fp8(x8, s, w8, s))))
    return best


def overheads():
    """Quantization producers: fused vs unfused (delayed scale, normal + transposed outputs)."""
    from liger_kernel.ops.rms_norm import rms_norm_forward
    from packed_qwen import _packed_swiglu
    bank = ScaleBank()
    sites = {n: bank.site(n, d) for n, d in [("x", E4), ("h", E4), ("g", E5), ("dy", E5)]}
    bank.finalize()
    bank.scale.fill_(1e-3)
    x = torch.randn(512, 1536, device="cuda").to(torch.bfloat16)
    wn = torch.ones(1536, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(512, 17920, device="cuda").to(torch.bfloat16)
    dh = torch.randn(512, 8960, device="cuda").to(torch.bfloat16)
    h = torch.empty(512, 8960, device="cuda", dtype=torch.bfloat16)
    dgu = torch.empty_like(gu)
    q_h, qt_h = torch.empty(512, 8960, device="cuda", dtype=E4), torch.empty(8960, 512, device="cuda", dtype=E4)
    q_g, qt_g = torch.empty(512, 17920, device="cuda", dtype=E5), torch.empty(17920, 512, device="cuda", dtype=E5)
    row = dict(kernel="quant_overheads")
    row["rmsnorm_liger_ms"] = bench(lambda: rms_norm_forward(x, wn, 1e-6, 0.0, "llama", None))
    y = rms_norm_forward(x, wn, 1e-6, 0.0, "llama", None)[0]
    row["cast_delayed_x_n+t_ms"] = bench(lambda: bank.quant(y, sites["x"], True, True, dynamic=False))
    row["cast_dynamic_x_n+t_ms"] = bench(lambda: bank.quant(y, sites["x"], True, True, dynamic=True))
    row["rmsnorm_quant_fused_ms"] = bench(lambda: fq.rmsnorm_quant(x, wn, 1e-6, bank, sites["x"], True))
    row["swiglu_bf16_ms"] = bench(lambda: _packed_swiglu[(512, 9)](gu, h, h, 8960, 1024, False))
    row["cast_delayed_h_n+t_ms"] = bench(lambda: bank.quant(h, sites["h"], True, True, dynamic=False))
    row["swiglu_quant_fused_ms"] = bench(lambda: fq._swiglu_quant[(8, 140)](
        gu, q_h, qt_h, bank.scale[1], bank.amax[1], bank.sat[1], 512, 8960, 512, 448.0, 64, 64, True, num_warps=4))
    row["swiglu_back_bf16_ms"] = bench(lambda: _packed_swiglu[(512, 9)](gu, dgu, dh, 8960, 1024, True))
    row["cast_delayed_dgu_n+t_ms"] = bench(lambda: bank.quant(dgu, sites["g"], True, True, dynamic=False))
    row["swiglu_back_quant_fused_ms"] = bench(lambda: fq._swiglu_back_quant[(8, 140)](
        gu, dh, q_g, qt_g, bank.scale[2], bank.amax[2], bank.sat[2], 512, 8960, 512, 57344.0, 64, 64, True,
        num_warps=4))
    dy = torch.randn(512, 1536, device="cuda").to(torch.bfloat16)
    row["cast_delayed_dy1536_n+t_ms"] = bench(lambda: bank.quant(dy, sites["dy"], True, True, dynamic=False))
    log(row)


def variants():
    """Decisions for E: (1) FFN dW in BF16 vs FP8 once the cache epilogue is included; (2) cost of the transposed
    cache that lets cuBLAS do dX; (3) fused RMSNorm+quant row-block size."""
    row = dict(kernel="variants")
    for kind, (r, c) in SHAPES.items():
        s = state(r, c)
        runtime = (0.9, 0.999, 1e-5, 1e-8, 0.0) if kind in ("qkv", "o") else (None,) * 5
        x = torch.randn((512, c), device="cuda").to(torch.bfloat16)
        dy = (torch.randn((512, r), device="cuda") * 1e-3).to(torch.bfloat16)
        one = torch.full((), 1.0, device="cuda")
        cache, cache_t = torch.empty((r, c), device="cuda", dtype=E4), torch.empty((c, r), device="cuda", dtype=E4)
        amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        bk, st, g = BF16_CFG[kind]
        grid0 = (r // 64 * (c // 64),) if g else (r // 64, c // 64)
        for name, ct in (("row", None), ("row+t", cache_t)):
            row[f"{kind}_bf16_dw_cache_{name}_ms"] = bench(lambda: _weight_gradient_adam[grid0](
                dy, x, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8, 64,
                64, bk, g, None, None, None, *runtime, None, None, cache, ct, one, amax, cache_scale_out=out_scale,
                num_stages=st))
        xt, dyt = x.to(E4).T.contiguous(), dy.to(E5).T.contiguous()
        bk, st, wp, g = {"gate": (128, 3, 8, 1), "down": (128, 4, 8, 1), "qkv": (128, 3, 8, 1),
                         "o": (128, 3, 8, 0)}[kind]
        grid = (r // 64 * (c // 64),) if g else (r // 64, c // 64)
        for name, ct in (("row", None), ("row+t", cache_t)):
            row[f"{kind}_fp8_dw_cache_{name}_ms"] = bench(lambda: _weight_gradient_adam[grid](
                dyt, xt, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8,
                64, 64, bk, g, None, None, None, *runtime, one, one, cache, ct, one, amax,
                cache_scale_out=out_scale, dy_t=True, x_t=True, token_stride=512, num_stages=st, num_warps=wp))
        del s, x, dy, cache, cache_t, xt, dyt
        torch.cuda.empty_cache()
    bank = ScaleBank()
    site = bank.site("x", E4)
    bank.finalize()
    bank.scale.fill_(1e-2)
    x = torch.randn(512, 1536, device="cuda").to(torch.bfloat16)
    wn = torch.ones(1536, device="cuda", dtype=torch.bfloat16)
    for bm in (1, 2, 4, 8, 16):
        for bn in (256, 512):
            for t in (False, True):
                row[f"rmsnorm_quant_bm{bm}_bn{bn}_t{int(t)}_ms"] = try_bench(
                    lambda: fq.rmsnorm_quant(x, wn, 1e-6, bank, site, t, bm=bm, bn=bn))
    log(row)


TUNED_DW = {"gate": (128, 3, 8, 1), "down": (128, 4, 8, 1), "qkv": (128, 3, 8, 1), "o": (128, 3, 8, 0)}


def _dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax, out_scale, persist, prefetch=0):
    r, c = s["w"].shape
    bk, st, wp, g = TUNED_DW[kind]
    runtime = (0.9, 0.999, 1e-5, 1e-8, 0.0) if kind in ("qkv", "o") else (None,) * 5
    tiles = r // 64 * (c // 64)
    grid = (min(persist, tiles),) if persist else ((tiles,) if g else (r // 64, c // 64))

    def run():
        _weight_gradient_adam[grid](
            dyt, xt, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8,
            64, 64, bk, g, None, None, None, *runtime, one, one, cache, cache_t, one, amax,
            cache_scale_out=out_scale, dy_t=True, x_t=True, token_stride=512, persist=grid[0] if persist else 0,
            prefetch=prefetch if persist else 0, num_stages=st, num_warps=wp)
    return run


def persist():
    """Persistent (SM-limited) dW+AdamW: bit-identity vs the normal launch, isolated time vs P, and a two-stream
    overlap test (one layer's FP8 dX work on one stream, its dW+AdamW updates on another, inside one CUDA Graph)."""
    torch.manual_seed(5)
    row = dict(kernel="persist")
    ps = (32, 48, 64, 96, 128, 192, 256)
    bufs = {}
    for kind, (r, c) in SHAPES.items():
        base = state(r, c)
        base["m"].random_(-100, 100)
        base["v"].random_(0, 200)
        base["ms"].fill_(1e-3)
        base["vs"].fill_(1e-6)
        x = torch.randn((512, c), device="cuda").to(torch.bfloat16)
        dy = (torch.randn((512, r), device="cuda") * 1e-3).to(torch.bfloat16)
        xt, dyt = x.to(E4).T.contiguous(), dy.to(E5).T.contiguous()
        one = torch.full((), 1e-2, device="cuda")
        outs = {}
        for p in (0, 64):
            s = {k: v.clone() for k, v in base.items()}
            cache = torch.zeros((r, c), device="cuda", dtype=E4)
            cache_t = torch.zeros((c, r), device="cuda", dtype=E4) if kind in ("gate", "o") else None
            amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
            _dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax, out_scale, p)()
            torch.cuda.synchronize()
            outs[p] = (s, cache, cache_t, amax)
        (s0, c0, t0, a0), (s1, c1, t1, a1) = outs[0], outs[64]
        row[f"{kind}_bit_mismatch_P64"] = sum(int((s0[k].view(torch.uint8) != s1[k].view(torch.uint8)).sum())
                                             for k in ("w", "m", "ms", "v", "vs")) \
            + int((c0.view(torch.uint8) != c1.view(torch.uint8)).sum()) \
            + (int((t0.view(torch.uint8) != t1.view(torch.uint8)).sum()) if t0 is not None else 0) + int(a0 != a1)
        s = {k: v.clone() for k, v in base.items()}
        cache = torch.zeros((r, c), device="cuda", dtype=E4)
        cache_t = torch.zeros((c, r), device="cuda", dtype=E4) if kind in ("gate", "o") else None
        amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        for p in (0,) + ps:
            row[f"{kind}_alone_P{p}_ms"] = bench(_dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax,
                                                              out_scale, p))
        w8 = (torch.randn((r, c), device="cuda") * 20).to(E4)
        bufs[kind] = dict(s=s, xt=xt, dyt=dyt, cache=cache, cache_t=cache_t, amax=amax, out=out_scale, one=one,
                          g8=dy.to(E5), w8=w8, w8t=w8.T.contiguous() if kind in ("gate", "o") else None)
        del outs, base
    # Two streams: per layer, main = dX (cuBLAS for gate/o, Triton for down/qkv), side = dW+AdamW of the same kind.
    order = ["o", "qkv", "down", "gate"]  # backward order inside a decoder layer
    side = torch.cuda.Stream()

    def layer_pair(p, layers=4):
        def run():
            main = torch.cuda.current_stream()
            for _ in range(layers):
                for kind in order:
                    b = bufs[kind]
                    if b["w8t"] is not None:
                        torch._scaled_mm(b["g8"], b["w8t"].T, b["one"], b["one"], out_dtype=torch.bfloat16)
                    else:
                        dx_fp8(b["g8"], b["one"], b["w8"], b["one"])
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        _dw_launcher(kind, b["s"], b["xt"], b["dyt"], b["cache"], b["cache_t"], b["one"], b["amax"],
                                     b["out"], p)()
            main.wait_stream(side)
        return run

    def main_only(layers=4):
        def run():
            for _ in range(layers):
                for kind in order:
                    b = bufs[kind]
                    if b["w8t"] is not None:
                        torch._scaled_mm(b["g8"], b["w8t"].T, b["one"], b["one"], out_dtype=torch.bfloat16)
                    else:
                        dx_fp8(b["g8"], b["one"], b["w8"], b["one"])
        return run

    def side_only(p, layers=4):
        def run():
            for _ in range(layers):
                for kind in order:
                    b = bufs[kind]
                    _dw_launcher(kind, b["s"], b["xt"], b["dyt"], b["cache"], b["cache_t"], b["one"], b["amax"],
                                 b["out"], p)()
        return run

    row["overlap_main_only_4layers_ms"] = bench(main_only())
    for p in (0,) + ps:
        row[f"overlap_side_only_P{p}_4layers_ms"] = bench(side_only(p))
        row[f"overlap_both_P{p}_4layers_ms"] = bench(layer_pair(p))
    log(row)


def persist_prefetch():
    """Persistent loop with cross-tile prefetch: bit identity vs the normal launch, isolated time and overlap."""
    torch.manual_seed(5)
    row = dict(kernel="persist_prefetch")
    ps = (64, 96, 128, 192, 256)
    bufs = {}
    for kind, (r, c) in SHAPES.items():
        base = state(r, c)
        base["m"].random_(-100, 100)
        base["v"].random_(0, 200)
        base["ms"].fill_(1e-3)
        base["vs"].fill_(1e-6)
        x = torch.randn((512, c), device="cuda").to(torch.bfloat16)
        dy = (torch.randn((512, r), device="cuda") * 1e-3).to(torch.bfloat16)
        xt, dyt = x.to(E4).T.contiguous(), dy.to(E5).T.contiguous()
        one = torch.full((), 1e-2, device="cuda")
        outs = {}
        for p, pf in ((0, 0), (64, 1), (96, 1)):
            s = {k: v.clone() for k, v in base.items()}
            cache = torch.zeros((r, c), device="cuda", dtype=E4)
            cache_t = torch.zeros((c, r), device="cuda", dtype=E4) if kind in ("gate", "o") else None
            amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
            _dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax, out_scale, p, pf)()
            torch.cuda.synchronize()
            outs[p] = (s, cache, cache_t, amax)
        s0, c0, t0, a0 = outs[0]
        for p in (64, 96):
            s1, c1, t1, a1 = outs[p]
            row[f"{kind}_bit_mismatch_Q{p}"] = sum(int((s0[k].view(torch.uint8) != s1[k].view(torch.uint8)).sum())
                                                  for k in ("w", "m", "ms", "v", "vs")) \
                + int((c0.view(torch.uint8) != c1.view(torch.uint8)).sum()) \
                + (int((t0.view(torch.uint8) != t1.view(torch.uint8)).sum()) if t0 is not None else 0) + int(a0 != a1)
        s = {k: v.clone() for k, v in base.items()}
        cache = torch.zeros((r, c), device="cuda", dtype=E4)
        cache_t = torch.zeros((c, r), device="cuda", dtype=E4) if kind in ("gate", "o") else None
        amax, out_scale = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        row[f"{kind}_alone_P0_ms"] = bench(_dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax, out_scale, 0))
        for p in ps:
            row[f"{kind}_alone_Q{p}_ms"] = bench(_dw_launcher(kind, s, xt, dyt, cache, cache_t, one, amax,
                                                              out_scale, p, 1))
        w8 = (torch.randn((r, c), device="cuda") * 20).to(E4)
        bufs[kind] = dict(s=s, xt=xt, dyt=dyt, cache=cache, cache_t=cache_t, amax=amax, out=out_scale, one=one,
                          g8=dy.to(E5), w8=w8, w8t=w8.T.contiguous() if kind in ("gate", "o") else None)
        del outs, base
    order = ["o", "qkv", "down", "gate"]
    side = torch.cuda.Stream()

    def dx(b):
        if b["w8t"] is not None:
            torch._scaled_mm(b["g8"], b["w8t"].T, b["one"], b["one"], out_dtype=torch.bfloat16)
        else:
            dx_fp8(b["g8"], b["one"], b["w8"], b["one"])

    def dw(b, p, pf):
        return _dw_launcher(b["kind"], b["s"], b["xt"], b["dyt"], b["cache"], b["cache_t"], b["one"], b["amax"],
                            b["out"], p, pf)

    for kind in bufs:
        bufs[kind]["kind"] = kind

    def both(p, pf, layers=4):
        def run():
            main = torch.cuda.current_stream()
            for _ in range(layers):
                for kind in order:
                    dx(bufs[kind])
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        dw(bufs[kind], p, pf)()
            main.wait_stream(side)
        return run

    def side_only(p, pf, layers=4):
        def run():
            for _ in range(layers):
                for kind in order:
                    dw(bufs[kind], p, pf)()
        return run

    row["overlap_main_only_4layers_ms"] = bench(lambda: [dx(bufs[k]) for _ in range(4) for k in order])
    row["overlap_side_only_P0_4layers_ms"] = bench(side_only(0, 0))
    row["overlap_both_P0_4layers_ms"] = bench(both(0, 0))
    for p in ps:
        row[f"overlap_side_only_Q{p}_4layers_ms"] = bench(side_only(p, 1))
        row[f"overlap_both_Q{p}_4layers_ms"] = bench(both(p, 1))
    log(row)


def main():
    OUT.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["dw", "dx", "overheads"]
    tuned_path = OUT / "fp8_tuned.json"
    tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
    if "dw" in what:
        tuned["dw"] = tune_dw()
    if "dx" in what:
        tuned["dx"] = tune_dx()
    if "overheads" in what:
        overheads()
    if "variants" in what:
        variants()
    if "persist" in what:
        persist()
    if "prefetch" in what:
        persist_prefetch()
    tuned_path.write_text(json.dumps(tuned, indent=1))
    print(json.dumps(tuned))


if __name__ == "__main__":
    main()
