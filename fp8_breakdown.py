"""Per-mode GPU kernel time by category from the chrome traces of one CUDA Graph replay (fp8_study.py --trace).

Usage: fp8_breakdown.py TRACE_PREFIX MODE... > results/fp8_kernel_breakdown.json
"""
import json
import sys
from collections import defaultdict

QUANT = ("_cast2d", "_amax_kernel", "_begin_step", "_rmsnorm_quant")
FUSED_PRODUCERS = ("_swiglu_quant", "_swiglu_back_quant")  # also do the SwiGLU work that A does in _packed_swiglu


def category(name):
    if name.startswith("_weight_gradient_adam"):
        return "dw_adam"
    if name.startswith(("_dx_kernel", "_split_reduce")):
        return "fp8_dx_triton"
    if "e4m3" in name or "e5m2" in name:
        return "fp8_gemm_cublas"
    if "gemm" in name or "cutlass" in name:
        return "bf16_gemm"
    if "flash" in name:
        return "attention"
    if name.startswith(QUANT):
        return "fp8_quant"
    if name.startswith(FUSED_PRODUCERS):
        return "fp8_fused_swiglu"
    if name.startswith("_packed_swiglu"):
        return "bf16_swiglu"
    return "other"


def main():
    prefix, modes = sys.argv[1], sys.argv[2:]
    out = {}
    for mode in modes:
        events = json.load(open(f"{prefix}.{mode}.json"))["traceEvents"]
        sums, counts = defaultdict(float), defaultdict(int)
        for e in events:
            if e.get("cat") == "kernel" and e.get("ph") == "X":
                c = category(e["name"])
                sums[c] += e["dur"] / 1000.0
                counts[c] += 1
        out[mode] = dict(ms={k: round(v, 3) for k, v in sorted(sums.items())}, calls=dict(counts),
                         total_ms=round(sum(sums.values()), 3))
    a_swiglu = out.get("A", {}).get("ms", {}).get("bf16_swiglu", 0.0)
    for mode, row in out.items():
        ms = row["ms"]
        # Conversion overhead: pure quantization kernels plus the extra time of fused SwiGLU+quant kernels over the
        # BF16 SwiGLU kernels they replace.
        fused = ms.get("fp8_fused_swiglu", 0.0)
        extra = fused - (a_swiglu - ms.get("bf16_swiglu", 0.0)) if fused else 0.0
        row["fp8_conversion_overhead_ms"] = round(ms.get("fp8_quant", 0.0) + max(extra, 0.0), 3)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
