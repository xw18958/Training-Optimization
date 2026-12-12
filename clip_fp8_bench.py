"""Does FP8 pay off at BiomedCLIP's GEMM shapes? BF16 vs FP8 (cuBLASLt scaled_mm / our Triton dX) per linear,
plus the per-step quantization each FP8 linear needs. CUDA-Graph timing, 10 calls per replay to hide launch cost.
Writes results/clip_fp8_bench.json with per-op times and a projected per-step saving for each encoder."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fp8_ops import bench
from fp8_quant import E4, E5, ScaleBank, dx_fp8, fw_fp8

OUT = Path(__file__).resolve().parent / "results" / "clip_fp8_bench.json"
REP = 10
# (encoder, tokens per step, layers, linears: name -> (in, out, input shared with, weight updated by fused AdamW))
ENCODERS = {
    "vit": (1576, 12, {"qkv": (768, 2304, None, False), "proj": (768, 768, None, False),
                       "fc1": (768, 3072, None, True), "fc2": (3072, 768, None, True)}),
    "bert": (1024, 12, {"q": (768, 768, None, False), "k": (768, 768, "q", False), "v": (768, 768, "q", False),
                        "out": (768, 768, None, False), "fc1": (768, 3072, None, True), "fc2": (3072, 768, None, True)}),
}


def t(fn):
    def many():
        for _ in range(REP):
            y = fn()
        return y
    return bench(many) / REP


def pad16(m):
    return (m + 15) // 16 * 16


def main():
    torch.manual_seed(0)
    report = {}
    for enc, (m, layers, linears) in ENCODERS.items():
        mp = pad16(m)
        bank = ScaleBank()
        sx, sg, sw = bank.site("x", E4), bank.site("g", E5), bank.site("w", E4)
        bank.finalize()
        bank.dynamic = False
        bank.scale.fill_(1.0 / 64)
        rows = {}
        for name, (k, n, shared, fused) in linears.items():
            x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
            xp = torch.zeros((mp, k), device="cuda", dtype=torch.bfloat16)
            xp[:m] = x
            w = (torch.randn((n, k), device="cuda") * 0.02).to(torch.bfloat16)
            b = torch.zeros(n, device="cuda", dtype=torch.bfloat16)
            dy = (torch.randn((m, n), device="cuda") * 1e-3).to(torch.bfloat16)
            dyp = torch.zeros((mp, n), device="cuda", dtype=torch.bfloat16)
            dyp[:m] = dy
            x8, x8t, s1 = bank.quant(xp, sx, normal=True, transposed=True, t_stride=mp)
            g8, g8t, s2 = bank.quant(dyp, sg, normal=True, transposed=True, t_stride=mp)
            w8, w8t, s3 = bank.quant(w, sw, normal=True, transposed=True, t_stride=n)
            one = torch.ones((), device="cuda")
            r = dict(
                bf16_fwd=t(lambda: F.linear(x, w, b)),
                fp8_fwd=t(lambda: fw_fp8(x8, s1, w8, s3, b)),
                bf16_dx=t(lambda: dy.mm(w)),
                fp8_dx_cublas=t(lambda: torch._scaled_mm(g8, w8t.T, s2, s3, out_dtype=torch.bfloat16)),
                fp8_dx_triton=t(lambda: dx_fp8(g8, s2, w8, s3)),
                bf16_dw=t(lambda: dy.T.mm(x)),
                fp8_dw=t(lambda: torch._scaled_mm(g8t, x8t.T, s2, s1, out_dtype=torch.bfloat16)),
                quant_x=0.0 if shared else t(lambda: bank.quant(xp, sx, normal=True, transposed=True, t_stride=mp)),
                quant_g=t(lambda: bank.quant(dyp, sg, normal=True, transposed=True, t_stride=mp)),
                quant_w=0.0 if fused else t(lambda: bank.quant(w, sw, normal=True, transposed=True, t_stride=n)),
                pad_copy=t(lambda: xp[:m].copy_(x)),
            )
            r["fp8_dx"] = min(r["fp8_dx_cublas"], r["fp8_dx_triton"])
            bf16 = r["bf16_fwd"] + r["bf16_dx"] + r["bf16_dw"]
            gemm8 = r["fp8_fwd"] + r["fp8_dx"] + r["fp8_dw"]
            over = r["quant_x"] + r["quant_g"] + r["quant_w"]
            r.update(bf16_total=bf16, fp8_gemm_total=gemm8, fp8_overhead=over, fp8_total=gemm8 + over,
                     gemm_speedup=bf16 / gemm8, net_saving_per_layer_ms=bf16 - gemm8 - over)
            rows[name] = {k2: round(v, 5) if isinstance(v, float) else v for k2, v in r.items()}
            print(enc, name, {k2: rows[name][k2] for k2 in ("bf16_total", "fp8_gemm_total", "fp8_overhead",
                                                             "gemm_speedup", "net_saving_per_layer_ms")}, flush=True)
        total_bf16 = layers * sum(r["bf16_total"] for r in rows.values())
        report[enc] = dict(tokens=m, padded_tokens=mp, layers=layers, linears=rows,
                           bf16_gemm_ms_per_step=total_bf16,
                           fp8_gemm_only_ms_per_step=layers * sum(r["fp8_gemm_total"] for r in rows.values()),
                           fp8_overhead_ms_per_step=layers * sum(r["fp8_overhead"] for r in rows.values()),
                           projected_net_saving_ms_per_step=layers * sum(r["net_saving_per_layer_ms"]
                                                                         for r in rows.values()))
        print(enc, {k2: v for k2, v in report[enc].items() if k2 != "linears"}, flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
