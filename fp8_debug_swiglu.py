"""Debug: where do fused SwiGLU-backward FP8 values differ from the unfused reference?"""
import torch, triton, triton.language as tl
from packed_qwen import _packed_swiglu
from fp8_quant import E5


@triton.jit
def _dbg(gu, dh, out, W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MODE: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    off = rows[:, None] * (2 * W) + cols[None, :]
    gate = tl.load(gu + off).to(tl.float32)
    up = tl.load(gu + off + W)
    g = tl.load(dh + rows[:, None] * W + cols[None, :])
    sig = tl.sigmoid(gate)
    silu = gate * sig
    if MODE == 0:
        tl.store(out + off, (g * (silu * (1 - sig) + sig) * up).to(tl.bfloat16))
        tl.store(out + off + W, (g * silu).to(tl.bfloat16))
    else:
        tl.store(out + off, g * (silu * (1 - sig) + sig) * up)
        tl.store(out + off + W, g * silu)


torch.manual_seed(4)
gu = (torch.randn(512, 17920, device="cuda") * 2).to(torch.bfloat16)
dh = (torch.randn(512, 8960, device="cuda") * 1e-3).to(torch.bfloat16)
ref = torch.empty_like(gu)
_packed_swiglu[(512, triton.cdiv(8960, 1024))](gu, ref, dh, 8960, 1024, True)
for mode in (0, 1):
    o = torch.empty_like(gu)
    _dbg[(8, 140)](gu, dh, o, 8960, 64, 64, mode, num_warps=4)
    d = (o != ref)
    print("mode", mode, "gate-half mismatch", int(d[:, :8960].sum()), "up-half", int(d[:, 8960:].sum()))
    if d.any():
        i = d.nonzero()[:3]
        for r, c in i.tolist():
            print("  ", r, c, float(o[r, c]), float(ref[r, c]))
# tl.sigmoid in 1-D vs 2-D layouts, and exact fp32 math in torch
g32 = gu[:, :8960].float(); sig = torch.sigmoid(g32); silu = g32 * sig
t = (dh.float() * (silu * (1 - sig) + sig) * gu[:, 8960:].float()).to(torch.bfloat16)
print("torch-vs-ref gate-half mismatch", int((t != ref[:, :8960]).sum()))

import fp8_quant as fq
from fp8_quant import ScaleBank
bank = ScaleBank(); s_g = bank.site("dgu", E5); bank.finalize()
scale = ref.float().abs().max() / 57344 * 2
bank.scale[s_g] = scale
q, qt = torch.empty(512, 17920, device="cuda", dtype=E5), torch.empty(17920, 512, device="cuda", dtype=E5)
fq._swiglu_back_quant[(8, 140)](gu, dh, q, qt, bank.scale[s_g], bank.amax[s_g], bank.sat[s_g], 512, 8960, 512,
                                57344.0, 64, 64, True, num_warps=4)
z = ref.float() / scale
qr = z.clamp(-57344, 57344).to(E5)
d = q.view(torch.uint8) != qr.view(torch.uint8)
print("quant mismatch gate", int(d[:, :8960].sum()), "up", int(d[:, 8960:].sum()), "scale", float(scale))
for r, c in d.nonzero()[:6].tolist():
    print("  z=%.9g mine=%g ref=%g ref_bf16=%r" % (float(z[r, c]), float(q[r, c].float()), float(qr[r, c].float()),
                                                   float(ref[r, c])))
zz = z[d]
print("abs z of mismatches: min %g max %g" % (float(zz.abs().min()), float(zz.abs().max())))
print("fraction |z| < 2^-14 (e5m2 subnormal):", float((z.abs() < 2**-14).float().mean()))
