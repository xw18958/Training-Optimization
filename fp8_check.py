"""Level 1 (kernel numerics) and Level 2 (two-layer real-width Qwen, CUDA Graph) checks for the FP8 study."""
import copy
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

import fp8_quant as fq
from fp8_quant import E4, E5, ScaleBank, dx_fp8, fw_fp8
from fused_grad_adam import _weight_gradient_adam

DEV = "cuda"


def err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return dict(cos=float(F.cosine_similarity(a, b, dim=0)), rel_l2=float((a - b).norm() / b.norm().clamp_min(1e-30)),
                finite=bool(torch.isfinite(a).all()))


def bits_equal(a, b):
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def ref_quant(x, scale, dtype):
    lim = fq.LIMIT[dtype]
    return (x.float() / scale).clamp(-lim, lim).to(dtype)


def check_quant():
    out = []
    torch.manual_seed(1)
    for m, n, dtype in [(512, 17920, E5), (512, 1536, E4), (511, 1536, E4), (512, 8960, E4)]:
        x = (torch.randn(m, n, device=DEV) * 0.05).to(torch.bfloat16)
        x[3, 7] = 9.0  # outlier sets the scale
        bank = ScaleBank()
        s = bank.site("x", dtype)
        bank.finalize()
        q, qt, scale = bank.quant(x, s, normal=True, transposed=True, dynamic=True)
        torch.cuda.synchronize()
        sref = x.float().abs().max() / fq.LIMIT[dtype]
        qr = ref_quant(x, sref, dtype)
        row = dict(shape=[m, n], dtype=str(dtype), scale_rel_err=float((scale - sref).abs() / sref),
                   normal_bit_mismatch=bits_equal(q, qr), transposed_bit_mismatch=bits_equal(qt[:, :m].T, qr),
                   transposed_pad_nonzero=int((qt[:, m:].view(torch.uint8) != 0).sum()),
                   underflow_fraction=float(((qr.float() == 0) & (x != 0)).float().mean()),
                   at_limit_fraction=float((qr.float().abs() == fq.LIMIT[dtype]).float().mean()))
        # Delayed path: a scale that is 4x too small must count saturated elements and clamp them.
        bank.scale[s] = sref / 4
        q2, _, _ = bank.quant(x, s, normal=True, dynamic=False)
        torch.cuda.synchronize()
        row["delayed_bit_mismatch"] = bits_equal(q2, ref_quant(x, sref / 4, dtype))
        row["delayed_saturated_counted"] = int(bank.sat[s])
        row["delayed_saturated_expected"] = int((x.float().abs() / (sref / 4) > fq.LIMIT[dtype]).sum())
        row["delayed_amax_recorded"] = float(bank.amax[s]) == float(x.float().abs().max())
        out.append(row)
    return out


def flash(p):
    from flashoptim import FlashAdamW
    return FlashAdamW([p], lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, master_weight_bits=None)


def check_fused_dw(fp8=True):
    """Fused FP8 dW + 8-bit AdamW + FP8 cache epilogue vs an unfused reference with identical FP8 inputs.
    fp8=False runs the unchanged BF16 baseline launch the same way, to show which Adam differences pre-exist."""
    results = []
    torch.manual_seed(2)
    cfg = {"gate": ((17920, 1536), (128, 4, 8), 1, False), "down": ((1536, 8960), (128, 3, 4), 0, False),
           "qkv": ((2048, 1536), (128, 3, 4), 0, True), "o": ((1536, 1536), (128, 3, 4), 0, True)}
    base_cfg = {"gate": (64, 3, 1), "down": (32, 3, 0), "qkv": (64, 4, 0), "o": (64, 4, 0)}
    for kind, ((r, c), (bk, stages, warps), grouping, runtime) in cfg.items():
        if not fp8:
            (bk, stages, grouping), warps = base_cfg[kind], 4
        w = torch.nn.Parameter((torch.randn(r, c, device=DEV) * 0.02).to(torch.bfloat16))
        ref = torch.nn.Parameter(w.detach().clone())
        opt, base = flash(w), flash(ref)
        bank = ScaleBank()
        sx, sg = bank.site("x", E4), bank.site("dy", E5)
        ws = bank.weight_site("w")
        bank.finalize()
        w8 = torch.empty_like(w, dtype=E4)
        w8t = torch.empty((c, r), device=DEV, dtype=E4) if kind in ("gate", "o") else None
        amax0 = w.detach().abs().max().float()
        bank.wamax[ws] = amax0
        for step in range(3):
            bank.begin_step()  # wnext <- amax of current weights
            x = torch.randn(512, c, device=DEV).to(torch.bfloat16)
            dy = (torch.randn(512, r, device=DEV) * 1e-3).to(torch.bfloat16)
            if fp8:
                _, x8t, xs = bank.quant(x, sx, normal=False, transposed=True, dynamic=True)
                _, g8t, gs = bank.quant(dy, sg, normal=False, transposed=True, dynamic=True)
                args = (g8t, x8t)
                extra = dict(dy_t=True, x_t=True, token_stride=512)
                fp8_args = (xs, gs, w8, w8t, bank.wnext[ws], bank.wamax[ws])
            else:
                args, extra, fp8_args = (dy, x), {}, (None,) * 6
            group = opt.param_groups[0]
            opt._ensure_state_initialized(w, group)
            st = opt.state[w]
            st["step"].add_(1)
            m, v = st["exp_avg"], st["exp_avg_sq"]
            dump = torch.empty_like(w)
            rt = (0.9, 0.999, 1e-5, 1e-8, 0.0) if runtime else (None,) * 5
            wnext = bank.wnext[ws].clone()
            grid = (r // 64 * (c // 64),) if grouping else (r // 64, c // 64)
            _weight_gradient_adam[grid](
                *args, w, m.kernel_tensor, m.kernel_scales_or_self, v.kernel_tensor, v.kernel_scales_or_self,
                st["step"], r, c, 512, 1e-5, 0.9, 0.999, 1e-8, 64, 64, bk, grouping, None, None, dump, *rt,
                *fp8_args, cache_scale_out=bank.wcache[ws] if fp8 else None, **extra, num_stages=stages,
                num_warps=warps)
            torch.cuda.synchronize()
            # Reference gradient from the same FP8 bits and scales (FP32 matmul), rounded to BF16 like the kernel.
            if fp8:
                gref = ((g8t.float() @ x8t.float().T) * (xs * gs)).to(torch.bfloat16)
            else:
                gref = (dy.float().T @ x.float()).to(torch.bfloat16)
            exact = (dy.float().T @ x.float())
            # Reference Adam update on the kernel's own BF16 gradient isolates the epilogue from GEMM order.
            ref.grad = dump.clone()
            base.step_param(ref, base.param_groups[0])
            ref.grad = None
            row = dict(kind=kind, fp8=fp8, shape=[r, c], step=step + 1,
                       grad_vs_fp8_reference=err(dump, gref),
                       grad_bf16_ulp_mismatch=int((dump != gref).sum()),
                       grad_vs_bf16_exact=err(dump, exact),
                       weight_mismatch=int((w != ref).sum()),
                       weight_max_abs_diff=float((w.detach().float() - ref.detach().float()).abs().max()),
                       )
            if fp8:
                row.update(cache_bit_mismatch=bits_equal(w8, ref_quant(w.detach(), wnext, E4)),
                           transposed_cache_bit_mismatch=bits_equal(w8t, w8.T) if w8t is not None else None,
                           cache_scale_ok=bool(bank.wcache[ws] == wnext),
                           cache_amax_ok=bool(bank.wamax[ws] == w.detach().abs().max().float()))
            for key in ("exp_avg", "exp_avg_sq"):
                for attr in ("kernel_tensor", "kernel_scales_or_self"):
                    a = getattr(opt.state[w][key], attr)
                    b = getattr(base.state[ref][key], attr)
                    row[f"{key}.{attr}_mismatch"] = int((a != b).sum())
            results.append(row)
        del w, ref, opt, base, w8
        torch.cuda.empty_cache()
    return results


def check_gemms():
    out = []
    torch.manual_seed(3)
    for name, (n_out, k, m) in {"gate_up": (17920, 1536, 512), "down": (1536, 8960, 512), "qkv": (2048, 1536, 512),
                                "o": (1536, 1536, 512), "head": (151936, 1536, 511)}.items():
        w = (torch.randn(n_out, k, device=DEV) * 0.02).to(torch.bfloat16)
        x = torch.randn(m, k, device=DEV).to(torch.bfloat16)
        dy = (torch.randn(m, n_out, device=DEV) * 1e-3).to(torch.bfloat16)
        bias = (torch.randn(n_out, device=DEV) * 0.1).to(torch.bfloat16) if name == "qkv" else None
        bank = ScaleBank()
        s1, s2, s3 = bank.site("x", E4), bank.site("w", E4), bank.site("dy", E5)
        bank.finalize()
        x8, _, sx = bank.quant(x, s1, dynamic=True)
        w8, _, sw = bank.quant(w, s2, dynamic=True)
        g8, _, sg = bank.quant(dy, s3, dynamic=True)
        y = fw_fp8(x8, sx, w8, sw, bias)
        dx = dx_fp8(g8, sg, w8, sw)
        dx_np = dx_fp8(g8, sg, w8, sw, promote=False)
        yref8 = ((x8.float() @ w8.float().T) * (sx * sw) + (bias.float() if bias is not None else 0))
        dxref8 = (g8.float() @ w8.float()) * (sg * sw)
        out.append(dict(shape=name, fw_vs_bf16=err(y, F.linear(x, w, bias)), fw_vs_fp8_reference=err(y, yref8),
                        dx_vs_bf16=err(dx, dy.mm(w)), dx_vs_fp8_reference=err(dx, dxref8),
                        dx_no_promotion_vs_fp8_reference=err(dx_np, dxref8)))
        del w, x, dy, w8, g8
        torch.cuda.empty_cache()
    return out


def check_producers():
    from liger_kernel.ops.rms_norm import rms_norm_forward
    from packed_qwen import _packed_swiglu
    torch.manual_seed(4)
    out = {}
    bank = ScaleBank()
    s_n, s_h, s_g = bank.site("norm", E4), bank.site("h", E4), bank.site("dgu", E5)
    bank.finalize()
    x = torch.randn(512, 1536, device=DEV).to(torch.bfloat16)
    wn = (1 + 0.1 * torch.randn(1536, device=DEV)).to(torch.bfloat16)
    y, _, rstd_ref, _, _, _ = rms_norm_forward(x, wn, 1e-6, 0.0, "llama", None)
    scale = y.float().abs().max() / 448 * 2
    bank.scale[s_n] = scale
    rstd, q, qt, _ = fq.rmsnorm_quant(x, wn, 1e-6, bank, s_n, True)
    torch.cuda.synchronize()
    qr = ref_quant(y, scale, E4)
    out["rmsnorm"] = dict(bit_mismatch=bits_equal(q, qr), transposed_mismatch=bits_equal(qt.T, qr),
                          rstd_bit_mismatch=int((rstd != rstd_ref).sum()),
                          amax_ok=bool(bank.amax[s_n] == y.float().abs().max()), saturated=int(bank.sat[s_n]))
    gu = (torch.randn(512, 17920, device=DEV) * 2).to(torch.bfloat16)
    h = torch.empty(512, 8960, device=DEV, dtype=torch.bfloat16)
    _packed_swiglu[(512, triton.cdiv(8960, 1024))](gu, h, h, 8960, 1024, False)
    scale = h.float().abs().max() / 448 * 2
    bank.scale[s_h] = scale
    q, qt = torch.empty(512, 8960, device=DEV, dtype=E4), torch.empty(8960, 512, device=DEV, dtype=E4)
    fq._swiglu_quant[(8, 140)](gu, q, qt, bank.scale[s_h], bank.amax[s_h], bank.sat[s_h], 512, 8960, 512, 448.0, 64,
                               64, True, num_warps=4)
    torch.cuda.synchronize()
    qr = ref_quant(h, scale, E4)
    out["swiglu_forward"] = dict(bit_mismatch=bits_equal(q, qr), transposed_mismatch=bits_equal(qt.T, qr),
                                 amax_ok=bool(bank.amax[s_h] == h.float().abs().max()))
    dh = (torch.randn(512, 8960, device=DEV) * 1e-3).to(torch.bfloat16)
    dgu = torch.empty_like(gu)
    _packed_swiglu[(512, triton.cdiv(8960, 1024))](gu, dgu, dh, 8960, 1024, True)
    scale = dgu.float().abs().max() / 57344 * 2
    bank.scale[s_g] = scale
    q, qt = torch.empty(512, 17920, device=DEV, dtype=E5), torch.empty(17920, 512, device=DEV, dtype=E5)
    fq._swiglu_back_quant[(8, 140)](gu, dh, q, qt, bank.scale[s_g], bank.amax[s_g], bank.sat[s_g], 512, 8960, 512,
                                    57344.0, 64, 64, True, num_warps=4)
    torch.cuda.synchronize()
    qr = ref_quant(dgu, scale, E5)
    out["swiglu_backward"] = dict(bit_mismatch=bits_equal(q, qr), transposed_mismatch=bits_equal(qt.T, qr),
                                  amax_ok=bool(bank.amax[s_g] == dgu.float().abs().max()))
    return out


def run_all():
    return dict(quant=check_quant(), gemms=check_gemms(), producers=check_producers(), fused_dw=check_fused_dw(),
                fused_dw_bf16_baseline=check_fused_dw(fp8=False))


# ---------------------------------------------------------------------- Level 2
def two_layer_model(layers=2):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    raw = json.loads((Path(os.environ["DATA_DIR"]) / "config.json").read_text())
    raw["num_hidden_layers"] = layers
    config = Qwen2Config(**raw)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    torch.manual_seed(7)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
    model.to_empty(device="cpu")
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".bias"):
                p.normal_(std=0.02)
            elif p.ndim == 1:
                p.fill_(1.0)
            else:
                p.normal_(std=0.02)
    model.to(torch.bfloat16)
    model.tie_weights()
    return model


def smoke(modes):
    import combined_training as c
    model = two_layer_model()
    data = torch.randint(0, model.config.vocab_size, (5, 1, 512), generator=torch.Generator().manual_seed(9)).cuda()
    modes = [m for m in modes if m != "A"]
    results = {}
    for mode in ["A", *modes]:
        torch.cuda.empty_cache()
        try:
            r = c.run(model, data, None, c.BACKWARD_REFERENCE, 3, 2, True, False, backward_mode="attention_tied_gate",
                      fp8_mode=None if mode == "A" else mode)
            results[mode] = dict(ok=True, losses=r["losses"], step_ms=[1000 * t for t in r["timed_step_seconds"]],
                                 updated=r["updated_parameter_tensors"], peak_gib=r["peak_allocated_mib"] / 1024,
                                 fp8=r.get("fp8_stats"))
        except Exception as e:
            import traceback
            results[mode] = dict(ok=False, error=traceback.format_exc()[-3000:])
    base = results["A"].get("losses")
    for mode, r in results.items():
        if r.get("ok") and base:
            r["max_abs_loss_diff_vs_A"] = max(abs(a - b) for a, b in zip(r["losses"], base))
    return results


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
