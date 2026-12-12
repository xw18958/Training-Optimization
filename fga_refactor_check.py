"""Bit-identity of the refactored fused dW+AdamW kernel (default launch) against the pre-refactor reference."""

import json

import torch

import fused_grad_adam as new
import fused_grad_adam_ref as ref

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2


def state(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return dict(
        w=(torch.randn((rows, cols), device="cuda", generator=g) * 0.02).to(torch.bfloat16),
        m=torch.randint(-100, 100, (rows, cols), device="cuda", dtype=torch.int8, generator=g),
        ms=torch.full((rows, cols // 32), 1e-3, device="cuda", dtype=torch.float16),
        v=torch.randint(0, 200, (rows, cols), device="cuda", dtype=torch.uint8, generator=g),
        vs=torch.full((rows, cols // 32), 1e-6, device="cuda", dtype=torch.float16),
        step=torch.full((), 3.0, device="cuda"),
    )


def same(a, b):
    return sum(int((a[k].view(torch.uint8) != b[k].view(torch.uint8)).sum()) for k in ("w", "m", "ms", "v", "vs"))


def bf16_case(rows, cols, tokens, runtime):
    g = torch.Generator(device="cuda").manual_seed(rows + cols + tokens)
    dy = (torch.randn((tokens, rows), device="cuda", generator=g) * 1e-3).to(torch.bfloat16)
    x = torch.randn((tokens, cols), device="cuda", generator=g).to(torch.bfloat16)
    base = state(rows, cols, 7)
    out = {}
    bk, st = (64, 4) if rows > cols else (32, 3)
    rt = (0.9, 0.999, 1e-5, 1e-8, 0.0) if runtime else (None,) * 5
    for name, mod in (("new", new), ("ref", ref)):
        s = {k: v.clone() for k, v in base.items()}
        mod._weight_gradient_adam[(rows // 64, cols // 64)](
            dy, x, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], rows, cols, tokens, 1e-5, 0.9, 0.999, 1e-8,
            64, 64, bk, 0, None, None, None, *rt, num_stages=st)
        out[name] = s
    torch.cuda.synchronize()
    return same(out["new"], out["ref"])


def fp8_case(rows, cols, tokens, transposed):
    g = torch.Generator(device="cuda").manual_seed(11)
    xt = torch.randn((cols, tokens), device="cuda", generator=g).to(E4)
    dyt = (torch.randn((rows, tokens), device="cuda", generator=g) * 4).to(E5)
    one = torch.full((), 1e-2, device="cuda")
    base = state(rows, cols, 9)
    out = {}
    for name, mod in (("new", new), ("ref", ref)):
        s = {k: v.clone() for k, v in base.items()}
        cache = torch.zeros((rows, cols), device="cuda", dtype=E4)
        cache_t = torch.zeros((cols, rows), device="cuda", dtype=E4) if transposed else None
        amax, scale_out = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        mod._weight_gradient_adam[(rows // 64 * (cols // 64),)](
            dyt, xt, s["w"], s["m"], s["ms"], s["v"], s["vs"], s["step"], rows, cols, tokens, 1e-5, 0.9, 0.999, 1e-8,
            64, 64, 128, 1, None, None, None, None, None, None, None, None, one, one, cache, cache_t, one, amax,
            cache_scale_out=scale_out, dy_t=True, x_t=True, token_stride=tokens, num_stages=3, num_warps=8)
        out[name] = (s, cache, cache_t, amax, scale_out)
    torch.cuda.synchronize()
    (a, ca, ta, ma, sa), (b, cb, tb, mb, sb) = out["new"], out["ref"]
    extra = int((ca.view(torch.uint8) != cb.view(torch.uint8)).sum()) + int(ma != mb) + int(sa != sb)
    if transposed:
        extra += int((ta.view(torch.uint8) != tb.view(torch.uint8)).sum())
    return same(a, b) + extra


def main():
    rows = {}
    for kind, (r, c, t) in {"clip_vit_fc1": (3072, 768, 1576), "clip_vit_fc2": (768, 3072, 1576),
                            "clip_bert_fc1": (3072, 768, 1024), "clip_bert_fc2": (768, 3072, 1024),
                            "qwen_gate": (17920, 1536, 512), "qwen_down": (1536, 8960, 512)}.items():
        rows[f"bf16_{kind}_mismatch"] = bf16_case(r, c, t, False)
    rows["bf16_runtime_beta_qwen_qkv_mismatch"] = bf16_case(2048, 1536, 512, True)
    rows["fp8_qwen_gate_transposed_mismatch"] = fp8_case(17920, 1536, 512, True)
    rows["fp8_qwen_down_mismatch"] = fp8_case(1536, 8960, 512, False)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
