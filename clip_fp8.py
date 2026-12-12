"""FP8 linears for BiomedCLIP (ViT-B/16 + PubMedBERT), ported from the Qwen FP8 study (fp8_training.py).

Every encoder projection runs its forward, input gradient and weight gradient in FP8 on cuBLASLt (E4M3 activations
and weights, E5M2 gradients, delayed per-tensor scaling from fp8_quant.ScaleBank, FP32 accumulation).
  * FFN weights (fc1/fc2, intermediate/output dense) are updated by the fused FP8 dW + 8-bit AdamW kernel, whose
    epilogue also writes next step's FP8 weight copy and its transpose (the main Qwen win).
  * The other weights stay with their existing optimizers (FlashAdamW gradient release or fused torch AdamW): they are
    quantized once per step at forward time and receive a BF16 gradient from the FP8 weight-gradient GEMM.
cuBLASLt FP8 needs token counts divisible by 16, so the ViT's 8 x 197 = 1576 tokens are padded to 1584 with zero rows
inside persistent FP8 buffers (no extra copy; zero rows add nothing to weight gradients).
"""

import json
import os
from pathlib import Path
from types import MethodType

import torch

from fp8_quant import E4, E5, ScaleBank
from fused_grad_adam import _weight_gradient_adam, fuse_linear_adam

# Fused FP8 dW + AdamW launch (block_k, stages, warps, group): Qwen gate setting by default (mode H); mode I reads
# per-(rows, cols, padded tokens) settings from clip_fp8_tune.py's results/clip_fp8_tuned.json.
DW_DEFAULT = (128, 3, 8, 1)
TUNED = Path(__file__).resolve().parent / "results" / "clip_fp8_tuned.json"


def load_tuning():
    return {tuple(map(int, key.split("x"))): tuple(v) for key, v in json.loads(TUNED.read_text())["dw"].items()}


def pad16(m):
    return (m + 15) // 16 * 16


class FP8Lin:
    def __init__(self, lin, name, bank, opt=None, stream=None, fused=False, leader=None, dw_cfg=None, gdtype=E5):
        self.lin, self.name, self.bank = lin, name, bank
        self.w, self.bias = lin.weight, lin.bias
        self.n, self.k = self.w.shape
        assert self.w.dtype == torch.bfloat16 and self.w.is_contiguous() and self.n % 16 == 0 and self.k % 16 == 0
        self.fused, self.opt, self.stream, self.leader = fused, opt, stream, leader
        if leader is None:
            self.sx = bank.site(f"{name}.x", E4)
        self.sg = bank.site(f"{name}.dy", gdtype)
        self.gdtype = gdtype
        if fused:
            assert self.n % 64 == 0 and self.k % 64 == 0
            self.group = opt.param_groups[0]
            assert not self.group["weight_decay"] and not self.group["master_bytewidth"]
            self.wslot = bank.weight_site(name)
        else:
            self.sw = bank.site(f"{name}.w", E4)
        self.bufs = {}
        self.dw_cfg = dw_cfg or {}
        self.shared = None  # leader: (input data_ptr, x8, x8t, sx) for followers sharing the same input

    def buf(self, key, shape, dtype):
        b = self.bufs.get(key)
        if b is None or b.shape != shape:
            b = self.bufs[key] = torch.zeros(shape, device="cuda", dtype=dtype)
        return b

    def prepare(self):
        """Initial FP8 weight copy for fused weights (outside the timed loop, like optimizer-state allocation)."""
        if not self.fused:
            return
        b, w = self.bank, self.w.detach()
        amax = w.abs().amax().float()
        b.wamax[self.wslot] = amax
        b.wnext[self.wslot] = amax / 448.0
        b.wcache[self.wslot] = amax / 448.0
        self.w8 = (w.float() / b.wcache[self.wslot]).clamp(-448, 448).to(E4)
        self.w8t = self.w8.T.contiguous()

    def quant_input(self, x2d, mp):
        if self.leader is not None:
            ptr, x8, x8t, sx = self.leader.shared
            assert ptr == x2d.data_ptr(), f"{self.name}: input differs from its leader's"
            return x8, x8t, sx
        x8, x8t, sx = self.bank.quant(x2d, self.sx, normal=True, transposed=True, t_stride=mp,
                                      out=self.buf("x8", (mp, self.k), E4))
        self.shared = (x2d.data_ptr(), x8, x8t, sx)
        return x8, x8t, sx

    def forward2d(self, x2d):
        m = x2d.shape[0]
        mp = pad16(m)
        x8, x8t, sx = self.quant_input(x2d, mp)
        if self.fused:
            w8, w8t, sw = self.w8, None, self.bank.wcache[self.wslot]
        else:
            w8, w8t, sw = self.bank.quant(self.w.detach(), self.sw, normal=True, transposed=True, t_stride=self.n)
        out = torch._scaled_mm(x8, w8.T, sx, sw, bias=self.bias, out_dtype=torch.bfloat16, use_fast_accum=False)
        saved = (x8t, sx, sw) if w8t is None else (x8t, sx, sw, w8t)
        return out[:m], saved

    def backward2d(self, g2d, saved):
        m = g2d.shape[0]
        mp = pad16(m)
        x8t, sx, sw = saved[:3]
        w8t = saved[3] if len(saved) > 3 else self.w8t
        g8, g8t, sg = self.bank.quant(g2d, self.sg, normal=True, transposed=True, t_stride=mp,
                                      out=self.buf("g8", (mp, self.n), self.gdtype))
        dx = torch._scaled_mm(g8, w8t.T, sg, sw, out_dtype=torch.bfloat16, use_fast_accum=False)[:m]
        if self.fused:
            self.enqueue(x8t, g8t, sx, sg, mp)
            dw = None
        else:
            dw = torch._scaled_mm(g8t, x8t.T, sg, sx, out_dtype=torch.bfloat16, use_fast_accum=False)
        db = g2d.sum(dim=0) if self.bias is not None else None
        return dx, dw, db

    def launch(self, x8t, g8t, sx, sg, mp):
        w, opt, group, b = self.w, self.opt, self.group, self.bank
        opt._ensure_state_initialized(w, group)
        state = opt.state[w]
        state["step"].add_(1)
        mom, var = state["exp_avg"], state["exp_avg_sq"]
        b1, b2 = group["betas"]
        r, c = w.shape
        bk, stages, warps, g = self.dw_cfg.get((r, c, mp), DW_DEFAULT)
        grid = (r // 64 * (c // 64),) if g else (r // 64, c // 64)
        _weight_gradient_adam[grid](
            g8t, x8t, w, mom.kernel_tensor, mom.kernel_scales_or_self, var.kernel_tensor, var.kernel_scales_or_self,
            state["step"], r, c, mp, group["lr"], b1, b2, group["eps"], 64, 64, bk, g, None, None, None,
            None, None, None, None, None, sx, sg, self.w8, self.w8t, b.wnext[self.wslot], b.wamax[self.wslot],
            cache_scale_out=b.wcache[self.wslot], dy_t=True, x_t=True, token_stride=mp,
            num_stages=stages, num_warps=warps)

    def enqueue(self, x8t, g8t, sx, sg, mp):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.launch(x8t, g8t, sx, sg, mp)
        for t in (x8t, g8t, sx, sg):
            t.record_stream(self.stream)


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, p):
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out, saved = p.forward2d(x2d)
        ctx.p, ctx.shape, ctx.has_bias = p, shape, bias is not None
        ctx.save_for_backward(*saved)
        return out.view(*shape[:-1], p.n)

    @staticmethod
    def backward(ctx, dy):
        g2d = dy.reshape(-1, dy.shape[-1])
        if not g2d.is_contiguous():
            g2d = g2d.contiguous()
        dx, dw, db = ctx.p.backward2d(g2d, ctx.saved_tensors)
        return dx.view(ctx.shape), dw, (db if ctx.has_bias else None), None


def _forward(self, x):
    return _FP8Linear.apply(x, self.weight, self.bias, self._fp8)


def install(model, quantized, update_stream, large_ids, tuned=False, grad_e4=False):
    """Replace encoder projections with FP8 linears. Returns (fused FFN names, report callable).
    Diagnostics (environment): CLIP_FP8_PARTS = comma list of vit, text, attn, ffn (default all: both towers and
    both kinds; a linear is FP8 when its tower and its kind are both selected); CLIP_FP8_GRAD = e5 (default) or e4.
    FFN linears left in BF16 keep the BF16 fused dW + AdamW path of mode G."""
    parts = set(os.environ.get("CLIP_FP8_PARTS", "vit,text,attn,ffn").split(","))
    towers = {"vit", "text"} & parts or {"vit", "text"}
    kinds = {"attn", "ffn"} & parts or {"attn", "ffn"}
    gdtype = E4 if grad_e4 or os.environ.get("CLIP_FP8_GRAD", "e5") == "e4" else E5
    bf16_ffn = []
    bank = ScaleBank()
    bank.delayed = True
    lins = []
    dw_cfg = load_tuning() if tuned else {}
    managed = {id(p) for p in quantized.param_groups[0]["params"]}

    def make(lin, name, fused, leader=None):
        tower = "vit" if name.startswith("v") else "text"
        if tower not in towers or ("ffn" if fused else "attn") not in kinds:
            if fused:
                bf16_ffn.append(lin)
            return None
        if fused and (id(lin.weight) not in managed or id(lin.weight) not in large_ids):
            raise RuntimeError(f"{name}: FFN weight is not managed by FlashAdamW")
        p = FP8Lin(lin, name, bank, quantized, update_stream, fused, leader, dw_cfg, gdtype)
        lin._fp8 = p
        lin.forward = MethodType(_forward, lin)
        lins.append(p)
        return p

    for i, blk in enumerate(model.visual.trunk.blocks):
        make(blk.attn.qkv, f"v{i}.qkv", False)
        make(blk.attn.proj, f"v{i}.proj", False)
        make(blk.mlp.fc1, f"v{i}.fc1", True)
        make(blk.mlp.fc2, f"v{i}.fc2", True)
    for i, layer in enumerate(model.text.transformer.encoder.layer):
        sa = layer.attention.self
        q = make(sa.query, f"t{i}.q", False)
        make(sa.key, f"t{i}.k", False, leader=q)
        make(sa.value, f"t{i}.v", False, leader=q)
        make(layer.attention.output.dense, f"t{i}.out", False)
        make(layer.intermediate.dense, f"t{i}.fc1", True)
        make(layer.output.dense, f"t{i}.fc2", True)
    if bf16_ffn:
        fuse_linear_adam(bf16_ffn, quantized, update_stream)
    bank.finalize()
    for p in lins:
        p.prepare()
    model.register_forward_pre_hook(lambda module, args: bank.begin_step())

    def report():
        rep = bank.report()
        ratios = [float(p.w.detach().abs().amax().float() / (bank.wcache[p.wslot] * 448.0)) for p in lins if p.fused]
        rep.update(fp8_linears=len(lins), fused_ffn=sum(p.fused for p in lins), tuned=tuned,
                   parts=sorted(towers | kinds), grad_dtype=str(gdtype), bf16_fused_ffn=len(bf16_ffn),
                   dw_launch={f"{k[0]}x{k[1]}x{k[2]}": v for k, v in dw_cfg.items()},
                   max_weight_to_cache_range=max(ratios) if ratios else None,
                   fp8_weight_cache_mib=sum(2 * p.w.numel() for p in lins if p.fused) / 2**20)
        return rep

    model._fp8_report = report
    return [p.name for p in lins if p.fused], report
