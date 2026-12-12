"""Level-1 checks for clip_fp8: FP8 forward / dX / dW at real BiomedCLIP shapes.
exact_*: against FP32 math on the same dequantized FP8 operands (layout, scales, padding); bf16_*: against plain BF16
(expected FP8 quantization error only). Also checks that ViT zero-padding rows do not change the weight gradient."""

import json

import torch
import torch.nn.functional as F

from clip_fp8 import FP8Lin, _FP8Linear, pad16
from fp8_quant import ScaleBank


def err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return dict(cos=round(float(F.cosine_similarity(a, b, dim=0)), 7),
                rel_l2=float((a - b).norm() / b.norm().clamp_min(1e-30)))


def case(name, m, k, n, follower=False):
    torch.manual_seed(m + k + n)
    bank = ScaleBank()
    lin = torch.nn.Linear(k, n, device="cuda", dtype=torch.bfloat16)
    lin2 = torch.nn.Linear(k, n, device="cuda", dtype=torch.bfloat16) if follower else None
    p = FP8Lin(lin, name, bank)
    p2 = FP8Lin(lin2, name + "_f", bank, leader=p) if follower else None
    bank.finalize()
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16).requires_grad_(True)
    dy = (torch.randn((m, n), device="cuda") * 1e-3).to(torch.bfloat16)
    y = _FP8Linear.apply(x, lin.weight, lin.bias, p)
    y.backward(dy)
    out = {}
    # Reconstruct the quantized operands the FP8 path used.
    mp = pad16(m)
    x8 = p.bufs["x8"][:m].float() * bank.used[p.sx]
    w8, _, sw = bank.quant(lin.weight.detach(), p.sw, normal=True, transposed=False, dynamic=True)
    wq = w8.float() * sw
    g8 = p.bufs["g8"][:m].float() * bank.used[p.sg]
    out["exact_fwd"] = err(y, x8 @ wq.T + lin.bias.float())
    out["exact_dx"] = err(x.grad, g8 @ wq)
    out["exact_dw"] = err(lin.weight.grad, g8.T @ x8)
    out["bf16_fwd"] = err(y, F.linear(x.detach(), lin.weight, lin.bias))
    out["bf16_dx"] = err(x.grad, dy @ lin.weight)
    out["bf16_dw"] = err(lin.weight.grad, dy.T @ x.detach())
    out["bias_grad_exact"] = bool(torch.equal(lin.bias.grad, dy.sum(0)))
    out["padded_tokens"] = mp
    if mp != m:
        out["pad_rows_zero_x8"] = bool((p.bufs["x8"][m:].view(torch.uint8) == 0).all())
        out["pad_rows_zero_g8"] = bool((p.bufs["g8"][m:].view(torch.uint8) == 0).all())
    if follower:
        y2 = _FP8Linear.apply(x, lin2.weight, lin2.bias, p2)
        out["follower_fwd_vs_bf16"] = err(y2, F.linear(x.detach(), lin2.weight, lin2.bias))
    out["saturated"] = int(bank.sat.sum())
    return out


def main():
    rows = {
        "vit_qkv_M1576": case("vit_qkv", 1576, 768, 2304),
        "vit_fc2_M1576": case("vit_fc2", 1576, 3072, 768),
        "bert_q_k_shared_M1024": case("bert_q", 1024, 768, 768, follower=True),
        "bert_fc1_M1024": case("bert_fc1", 1024, 768, 3072),
    }
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
