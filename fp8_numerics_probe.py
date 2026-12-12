"""Probe: (1) Triton fp32->fp8 rounding vs PyTorch RNE; (2) FP8 mma accumulation precision vs reduction length."""
import json
import torch
import triton
import triton.language as tl
from fp8_quant import E4, E5


@triton.jit
def _conv(x, out, n, ASM: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, i < n, 0.0)
    if ASM:
        q = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.u32.u16 $0, t; }",
            "=r,r,r", [v, v], dtype=tl.int32, is_pure=True, pack=1)
        tl.store(out + i, q.to(tl.uint8), i < n)
    else:
        tl.store(out + i, v.to(tl.float8e4nv).to(tl.uint8, bitcast=True), i < n)


@triton.jit
def _div(x, s, out, n, RN: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, i < n, 0.0).to(tl.float32)
    sc = tl.load(s)
    q = tl.math.div_rn(v, sc) if RN else v / sc
    tl.store(out + i, tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv), i < n)


@triton.jit
def _mm(a, b, out, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        MODE: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BK), tl.float32)
    for t in range(N // BN):
        n = t * BN + tl.arange(0, BN)
        x = tl.load(a + rows[:, None] * N + n[None, :], rows[:, None] < M, 0.0)
        y = tl.load(b + n[:, None] * K + cols[None, :])
        if MODE == 0:
            acc = tl.dot(x, y, acc)
        elif MODE == 1:
            acc = tl.dot(x, y, acc, max_num_imprecise_acc=32)
        else:
            part = tl.dot(x, y, tl.zeros((BM, BK), tl.float32))
            acc = acc + tl.inline_asm_elementwise("mov.f32 $0, $1;", "=f,f", [part], dtype=tl.float32,
                                                  is_pure=True, pack=1)
    tl.store(out + rows[:, None] * K + cols[None, :], acc, rows[:, None] < M)


def main():
    torch.manual_seed(0)
    res = {}
    x = torch.randn(1 << 22, device="cuda") * 50
    for asm in (False, True):
        out = torch.empty(x.numel(), device="cuda", dtype=torch.uint8)
        _conv[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), asm, 1024)
        ref = x.to(E4).view(torch.uint8)
        res[f"e4m3_convert_asm={asm}_mismatch"] = int((out != ref).sum())
    xb = (torch.randn(1 << 22, device="cuda") * 0.05).to(torch.bfloat16)
    xb[0] = 9.0
    sc = (xb.float().abs().max() / 448).reshape(())
    ref = (xb.float() / sc).clamp(-448, 448).to(E4).view(torch.uint8)
    for rn in (False, True):
        o = torch.empty(xb.numel(), device="cuda", dtype=E4)
        _div[(triton.cdiv(xb.numel(), 1024),)](xb, sc, o, xb.numel(), rn, 1024)
        res[f"div_rn={rn}_mismatch"] = int((o.view(torch.uint8) != ref).sum())
    for n in (1536, 17920, 151936):
        a = (torch.randn(512, n, device="cuda") * 4).to(E5)
        b = (torch.randn(n, 1536, device="cuda") * 4).to(E4)
        ref = a.double() @ b.double()
        for mode in (0, 1, 2):
            o = torch.empty(512, 1536, device="cuda")
            try:
                _mm[(8, 12)](a, b, o, 512, n, 1536, 64, 64, 128, mode, num_stages=3, num_warps=4)
                res[f"K={n}_mode={mode}_rel"] = float((o.double() - ref).norm() / ref.norm())
            except Exception as e:
                res[f"K={n}_mode={mode}_rel"] = "error " + str(e)[-200:]
        res[f"K={n}_torch_fp32_rel"] = float(((a.float() @ b.float()).double() - ref).norm() / ref.norm())
        s = torch.ones((), device="cuda")
        y = torch._scaled_mm(a, b.T.contiguous().T, s, s, out_dtype=torch.float32, use_fast_accum=False)
        res[f"K={n}_scaled_mm_rel"] = float((y.double() - ref).norm() / ref.norm())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
