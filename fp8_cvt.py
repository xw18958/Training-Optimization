"""Exact FP8 helpers for Triton on SM89.

Triton's built-in fp32 -> FP8 cast rounds twice on this GPU (E4M3 through FP16, E5M2 through BF16), which leaves
~0.4-0.7% of elements one FP8 step off round-to-nearest-even. The PTX cvt.rn.satfinite instructions round once
(and saturate to the largest finite value), matching torch's tensor.to(float8) bit for bit.

FP8 mma.sync on SM89 also accumulates with reduced precision (error grows with the reduction length), so FP8 GEMMs
add each K-chunk's partial product into an FP32 accumulator on the CUDA cores; `opaque` stops Triton from fusing that
add back into the tensor-core accumulation.
"""
import triton
import triton.language as tl


@triton.jit
def fp8_rn(x, dtype: tl.constexpr):
    if dtype == tl.float8e5:
        r = tl.inline_asm_elementwise("{ .reg .b16 t; cvt.rn.satfinite.e5m2x2.f32 t, $1, $1; cvt.u32.u16 $0, t; }",
                                      "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)
    else:
        r = tl.inline_asm_elementwise("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; cvt.u32.u16 $0, t; }",
                                      "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)
    return r.to(tl.uint8).to(dtype, bitcast=True)


@triton.jit
def opaque(x):
    return tl.inline_asm_elementwise("mov.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
