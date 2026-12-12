"""Opt-in FP8 projection paths for the packed Qwen trainer (full-parameter update, BF16 master weights).

Every projection keeps its BF16 weight as the trained parameter. FP8 E4M3 is used for weights/activations and E5M2
(or E4M3) for output gradients; all GEMMs accumulate in FP32 and return BF16. Weight gradients feed the existing
8-bit AdamW epilogue. Modes are cumulative presets (see PRESETS).
"""
import json
import math
import os
from types import MethodType

import torch
import torch.nn.functional as F
import triton

import fp8_quant as fq
from fp8_quant import E4, E5, ScaleBank, dx_fp8, fw_fp8
from fused_grad_adam import _weight_gradient_adam
from packed_qwen import _EmbeddingWithDeferredGradient, _packed_swiglu
from extended_fusion import compact

ALL = frozenset({"fw", "dx", "dw"})


def _cfg(**kw):
    base = dict(ffn=frozenset(), attn=frozenset(), head=False, gdtype=E5, cache=None, delayed=False, fuse=False,
                normfuse=False, tcache=True, tuned=False, skip_layers=(), persist=(0, 0, 0), prefetch=False, priority=False)
    base.update(kw)
    return base


E_CHOICE = os.environ.get("FP8_E_CHOICE", "E3")
PRESETS = {
    "B": _cfg(ffn=frozenset({"fw"})),
    "C": _cfg(ffn=frozenset({"fw", "dx"})),
    "C4": _cfg(ffn=frozenset({"fw", "dx"}), gdtype=E4),
    "D": _cfg(ffn=ALL),
    "E1post": _cfg(ffn=ALL, cache="post"),
    "E1": _cfg(ffn=ALL, cache="fused"),
    "E2": _cfg(ffn=ALL, cache="fused", delayed=True),
    "E3": _cfg(ffn=ALL, cache="fused", delayed=True, fuse=True),
}
PRESETS["E3norm"] = dict(PRESETS["E3"], normfuse=True)  # fused RMSNorm+quant (measured slower; side row)
PRESETS["E3row"] = dict(PRESETS["E3"], tcache=False)  # row-major cache only, Triton dX everywhere (side row)
PRESETS["E"] = PRESETS[E_CHOICE]
PRESETS["F"] = dict(PRESETS["E"], attn=ALL)
PRESETS["G"] = dict(PRESETS["F"], head=True)
PRESETS["H"] = dict(PRESETS["G"], tuned=True)
PRESETS["H4"] = dict(PRESETS["H"], gdtype=E4)
# I: SM-limited persistent dW+AdamW kernels (grid = P programs looping over tiles) so the update stream leaves SMs
# to the main stream. HP<n> uses P=n for FFN and attention projections; HPA<n>/HPF<n> limit only one group;
# HPH<n> also limits the tied head update.
for _n in (16, 24, 32, 48, 64, 80, 96, 112, 128, 192, 256):
    PRESETS[f"HP{_n}"] = dict(PRESETS["H"], persist=(_n, _n, 0))
    PRESETS[f"HPF{_n}"] = dict(PRESETS["H"], persist=(_n, 0, 0))
    PRESETS[f"HPA{_n}"] = dict(PRESETS["H"], persist=(0, _n, 0))
    PRESETS[f"HPH{_n}"] = dict(PRESETS["H"], persist=(_n, _n, _n))
    # HQ*: the same with cross-tile prefetch of optimizer state + weights inside the persistent loop.
    PRESETS[f"HQ{_n}"] = dict(PRESETS[f"HP{_n}"], prefetch=True)
    PRESETS[f"HQF{_n}"] = dict(PRESETS[f"HPF{_n}"], prefetch=True)
    PRESETS[f"HQA{_n}"] = dict(PRESETS[f"HPA{_n}"], prefetch=True)
# HS: H with the main (capture) stream at the highest CUDA priority and the update stream at the lowest, so main-
# stream CTAs are dispatched first whenever update CTAs retire. Kernels and math are identical to H.
PRESETS["HS"] = dict(PRESETS["H"], priority=True)
PRESETS["HSA256"] = dict(PRESETS["HPA256"], priority=True)
PRESETS["Hfl"] = dict(PRESETS["H"], skip_layers=(0, -1))  # first and last decoder layers back to BF16

# Fused FP8 dW + AdamW launch settings (block_k, stages, warps) from fp8_layout_bench on the RTX 4090.
DW_FP8 = {"gate": (128, 4, 8), "down": (128, 3, 4), "qkv": (128, 3, 4), "o": (128, 3, 4)}
# Projections whose dX runs in cuBLASLt (scaled_mm) from a transposed FP8 cache written by the same AdamW epilogue:
# measured net win for gate_up (dX 0.189 -> 0.120 ms, epilogue +0.037 ms) and o; not for qkv or down.
DX_CUBLAS = {"gate", "o"}
TUNED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "fp8_tuned.json")


def load_tuning():
    if not os.path.exists(TUNED_PATH):
        raise FileNotFoundError(f"H mode needs {TUNED_PATH}; run fp8_tune.py first")
    t = json.load(open(TUNED_PATH))
    for key, v in t.get("dx", {}).items():
        n, k = map(int, key.split("x"))
        fq.DX_CFG[(n, k)] = tuple(v)
    return {k: tuple(v) for k, v in t.get("dw", {}).items()}


class Proj:
    """One packed projection: FP8/BF16 forward, input-gradient and fused weight-gradient + AdamW update."""

    def __init__(self, lin, name, kind, flags, cfg, bank, opt, stream, dw_cfg):
        self.w, self.bias, self.name, self.kind = lin.weight, lin.bias, name, kind
        self.opt, self.group, self.stream, self.bank = opt, opt.param_groups[0], stream, bank
        assert not self.group["weight_decay"] and not self.group["master_bytewidth"]
        assert self.w.is_contiguous() and self.w.dtype == torch.bfloat16 and all(z % 64 == 0 for z in self.w.shape)
        self.fw, self.dx, self.dw = "fw" in flags, "dx" in flags, "dw" in flags
        assert self.fw or not (self.dw or self.dx) or kind == "never", "FP8 backward requires the FP8 forward"
        self.cache = cfg["cache"] if (self.fw or self.dx) else None
        self.fp8_dw_cfg = dw_cfg.get(kind, DW_FP8.get(kind))
        self.dx_cublas = self.cache == "fused" and self.dx and cfg["tcache"] and kind in DX_CUBLAS
        self.persist = cfg["persist"][0 if kind in ("gate", "down") else 1]
        self.prefetch = cfg["prefetch"]
        self.w8t = None
        self.pre_x = self.pre_g = None
        if self.fw:
            self.sx = bank.site(f"{name}.x", E4)
        if self.dx or self.dw:
            self.sg = bank.site(f"{name}.dy", cfg["gdtype"])
        if self.cache == "fused":
            self.wslot = bank.weight_site(name)
        else:
            if self.fw:
                self.swf = bank.site(f"{name}.w_fw", E4)
            if self.dx:
                self.swb = bank.site(f"{name}.w_bw", E4)
            if self.cache == "post":
                self.swp = bank.site(f"{name}.w_post", E4)

    def prepare(self):
        """Initial FP8 weight cache (outside the timed loop, like optimizer-state allocation)."""
        if self.cache is None:
            return
        self.w8 = torch.empty_like(self.w, dtype=E4)
        w = self.w.detach()
        if self.cache == "fused":
            b = self.bank
            amax = w.abs().amax().float()
            b.wamax[self.wslot] = amax
            b.wnext[self.wslot] = amax / 448.0
            b.wcache[self.wslot] = amax / 448.0
            self.w8.copy_((w.float() / b.wcache[self.wslot]).clamp(-448, 448).to(E4))
            if self.dx_cublas:
                self.w8t = self.w8.T.contiguous()
        else:
            self.refresh_post(dynamic=True)

    def refresh_post(self, dynamic=True):
        q, _, _ = self.bank.quant(self.w.detach(), self.swp, dynamic=True, out=self.w8)

    def weight8(self, backward):
        if self.cache == "fused":
            return self.w8, self.bank.wcache[self.wslot]
        if self.cache == "post":
            return self.w8, self.bank.used[self.swp]
        q, _, s = self.bank.quant(self.w.detach(), self.swb if backward else self.swf, dynamic=True)
        return q, s

    # ------------------------------------------------------------------ forward / backward cores
    def forward(self, x2d):
        if not self.fw:
            return F.linear(x2d, self.w, self.bias), (x2d, None)
        if self.pre_x is not None:
            x8, x8t, sx = self.pre_x
            self.pre_x = None
        else:
            x8, x8t, sx = self.bank.quant(x2d, self.sx, normal=True, transposed=self.dw)
        w8, sw = self.weight8(False)
        out = fw_fp8(x8, sx, w8, sw, self.bias)
        if self.dw:
            return out, (x8t, sx)
        assert x2d is not None, "BF16 weight gradients need the BF16 input"
        return out, (x2d, None)

    def backward(self, g2d, saved):
        if self.pre_g is not None:
            g8, g8t, sg = self.pre_g
            self.pre_g = None
        elif self.dx or self.dw:
            g8, g8t, sg = self.bank.quant(g2d, self.sg, normal=self.dx, transposed=self.dw)
        if self.dx and self.dx_cublas:
            dx = torch._scaled_mm(g8, self.w8t.T, sg, self.bank.wcache[self.wslot], out_dtype=torch.bfloat16,
                                  use_fast_accum=False)
        elif self.dx:
            w8, sw = self.weight8(True)
            dx = dx_fp8(g8, sg, w8, sw)
        else:
            dx = g2d.mm(self.w)
        if self.dw:
            x8t, sx = saved
            self.enqueue(x8t, g8t, sx, sg)
        else:
            self.enqueue(saved[0], g2d, None, None)
        bias_grad = g2d.sum(dim=0) if self.bias is not None else None
        return dx, bias_grad

    # ------------------------------------------------------------------ fused weight gradient + AdamW
    def launch(self, x, dy, sx, sg):
        w, opt, group = self.w, self.opt, self.group
        opt._ensure_state_initialized(w, group)
        state = opt.state[w]
        step = state["step"]
        step.add_(1)
        m, v = state["exp_avg"], state["exp_avg_sq"]
        b1, b2 = group["betas"]
        r, c = w.shape
        runtime = (b1, b2, group["lr"], group["eps"], group["weight_decay"]) if self.kind in ("qkv", "o") \
            else (None,) * 5
        fused_cache = self.cache == "fused"
        cache = (self.w8, self.w8t, self.bank.wnext[self.wslot], self.bank.wamax[self.wslot]) if fused_cache \
            else (None,) * 4
        cache_out = self.bank.wcache[self.wslot] if fused_cache else None
        if sx is not None:
            bk, stages, warps = self.fp8_dw_cfg[:3]
            grouping = self.fp8_dw_cfg[3] if len(self.fp8_dw_cfg) > 3 else int(self.kind == "gate")
            layout = dict(dy_t=True, x_t=True, token_stride=x.shape[1])
            tokens = x.shape[1] if self.kind != "head" else 511
        else:  # exactly the BF16 baseline launch (fuse_linear_adam / extended_fusion.launch)
            warps, layout, tokens = 4, {}, x.shape[0]
            if self.kind in ("qkv", "o"):
                bk, stages, grouping = 64, 4, 0
            elif (r, c, tokens) == (17920, 1536, 512):
                bk, stages, grouping = 64, 3, 1
            else:
                bk, stages = (64, 4) if r > c else (32, 3)
                grouping = 0
        grid = (r // 64 * (c // 64),) if grouping else (r // 64, c // 64)
        persist = self.persist if sx is not None else 0
        if persist:
            grid = (min(persist, r // 64 * (c // 64)),)
        _weight_gradient_adam[grid](
            dy, x, w, m.kernel_tensor, m.kernel_scales_or_self, v.kernel_tensor, v.kernel_scales_or_self, step,
            r, c, tokens, group["lr"], b1, b2, group["eps"], 64, 64, bk, grouping, None, None, None, *runtime,
            sx, sg, *cache, cache_scale_out=cache_out, **layout, persist=grid[0] if persist else 0,
            prefetch=int(bool(persist) and self.prefetch), num_stages=stages, num_warps=warps)
        if self.cache == "post":
            self.refresh_post()

    def enqueue(self, x, dy, sx, sg):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.launch(x, dy, sx, sg)
        for t in (x, dy, sx, sg):
            if t is not None:
                t.record_stream(self.stream)


# ---------------------------------------------------------------------- autograd wrappers
class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, proj):
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        out, saved = proj.forward(x2d)
        ctx.save_for_backward(*saved)
        ctx.proj = proj
        return out.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        g2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        dx, bias_grad = ctx.proj.backward(g2d, ctx.saved_tensors)
        return dx.view(*dy.shape[:-1], dx.shape[1]), None, bias_grad, None


class _NormLinear(torch.autograd.Function):
    """Liger 'llama' RMSNorm fused with FP8 quantization of its output, followed by the FP8 projection."""

    @staticmethod
    def forward(ctx, h, norm_w, w, bias, proj, eps):
        from liger_kernel.ops.rms_norm import rms_norm_forward
        from liger_kernel.ops.utils import calculate_settings
        x = h.reshape(-1, h.shape[-1]).contiguous()
        m, n = x.shape
        bank = proj.bank
        if bank.dynamic:
            y, _, rstd, _, _, _ = rms_norm_forward(x, norm_w, eps, 0.0, "llama", None)
            proj.pre_x = bank.quant(y, proj.sx, normal=True, transposed=proj.dw)
        else:
            rstd, x8, x8t, sx = fq.rmsnorm_quant(x, norm_w, eps, bank, proj.sx, proj.dw)
            proj.pre_x = (x8, x8t, sx)
        out, saved = proj.forward(None)
        ctx.save_for_backward(x, norm_w, rstd, *saved)
        ctx.proj, ctx.shape = proj, h.shape
        ctx.settings = calculate_settings(n)
        return out.view(*h.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        from liger_kernel.ops.rms_norm import rms_norm_backward
        x, norm_w, rstd, *saved = ctx.saved_tensors
        g2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        dxy, bias_grad = ctx.proj.backward(g2d, saved)
        block, warps = ctx.settings
        dh, dnorm = rms_norm_backward(dxy, x, norm_w, rstd, 0.0, 0, block, warps, True, None, needs_dw=True)
        return dh.view(ctx.shape), dnorm, None, bias_grad, None, None


class _SwiGLUDown(torch.autograd.Function):
    """Packed SwiGLU fused with FP8 quantization, then the FP8 down projection. The backward hands the FP8
    gate/up gradient directly to the gate_up projection (its autograd input gradient is a zero-stride placeholder)."""

    @staticmethod
    def forward(ctx, gu, w, down, gate):
        gu2 = gu.reshape(-1, gu.shape[-1]).contiguous()
        m, width = gu2.shape[0], gu2.shape[1] // 2
        bank = down.bank
        if bank.dynamic:
            h = gu2.new_empty((m, width))
            _packed_swiglu[(m, triton.cdiv(width, 1024))](gu2, h, h, width, 1024, False)
            down.pre_x = bank.quant(h, down.sx, normal=True, transposed=True)
        else:
            s = down.sx
            h8 = torch.empty((m, width), device=gu.device, dtype=E4)
            h8t = torch.empty((width, 512), device=gu.device, dtype=E4)
            fq._swiglu_quant[(m // 64, width // 64)](gu2, h8, h8t, bank.scale[s], bank.amax[s], bank.sat[s], m,
                                                    width, 512, 448.0, 64, 64, True, num_warps=4)
            down.pre_x = (h8, h8t, bank.scale[s])
        out, saved = down.forward(None)
        ctx.save_for_backward(gu2, *saved)
        ctx.down, ctx.gate, ctx.shape = down, gate, gu.shape
        return out.view(*gu.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        gu2, *saved = ctx.saved_tensors
        down, gate = ctx.down, ctx.gate
        dh, _ = down.backward(dy.reshape(-1, dy.shape[-1]).contiguous(), saved)
        m, width = dh.shape
        bank = gate.bank
        s = gate.sg
        if bank.dynamic:
            dgu = torch.empty_like(gu2)
            _packed_swiglu[(m, triton.cdiv(width, 1024))](gu2, dgu, dh, width, 1024, True)
            gate.pre_g = bank.quant(dgu, s, normal=True, transposed=True)
        else:
            g8 = torch.empty((m, 2 * width), device=dh.device, dtype=bank.dtypes[s])
            g8t = torch.empty((2 * width, 512), device=dh.device, dtype=bank.dtypes[s])
            fq._swiglu_back_quant[(m // 64, width // 64)](gu2, dh, g8, g8t, bank.scale[s], bank.amax[s], bank.sat[s],
                                                         m, width, 512, fq.LIMIT[bank.dtypes[s]], 64, 64, True,
                                                         num_warps=4)
            gate.pre_g = (g8, g8t, bank.scale[s])
        placeholder = gu2.new_zeros(()).expand(ctx.shape)
        return placeholder, None, None, None


def _linear_forward(self, x):
    return _Linear.apply(x, self.weight, self.bias, self._fp8)


def _identity(self, h):
    return h


def install(model, opt, stream, head, mode):
    cfg = PRESETS[mode]
    bank = ScaleBank()
    bank.delayed = cfg["delayed"]
    dw_cfg = load_tuning() if cfg["tuned"] else {}
    managed = {id(p) for p in opt.param_groups[0]["params"]}
    projs = []
    layers = list(model.model.layers)
    skip = {i % len(layers) for i in cfg["skip_layers"]}

    def make(lin, name, kind, flags):
        if id(lin.weight) not in managed:
            raise RuntimeError(f"{name} is not managed by FlashAdamW")
        p = Proj(lin, name, kind, flags, cfg, bank, opt, stream, dw_cfg)
        lin._fp8 = p
        lin.forward = MethodType(_linear_forward, lin)
        projs.append(p)
        return p

    for i, layer in enumerate(layers):
        if i in skip:
            continue
        mlp, attn = layer.mlp, layer.self_attn
        if cfg["ffn"]:
            gate = make(mlp.gate_up_proj, f"l{i}.gate_up", "gate", cfg["ffn"])
            down = make(mlp.down_proj, f"l{i}.down", "down", cfg["ffn"])
            if cfg["fuse"]:
                if cfg["normfuse"]:
                    _fuse_norm(layer.post_attention_layernorm, mlp.gate_up_proj, gate)
                mlp.forward = MethodType(lambda self, x, d=down, g=gate: _SwiGLUDown.apply(
                    self.gate_up_proj(x), self.down_proj.weight, d, g), mlp)
        if cfg["attn"]:
            qkv = make(attn.qkv_proj, f"l{i}.qkv", "qkv", cfg["attn"])
            make(attn.o_proj, f"l{i}.o", "o", cfg["attn"])
            if cfg["normfuse"]:
                _fuse_norm(layer.input_layernorm, attn.qkv_proj, qkv)
    if cfg["head"]:
        head = _install_head(model, opt, bank, cfg, head)
        projs.append(head)
    bank.finalize()
    for p in projs:
        p.prepare()
    model.model.register_forward_pre_hook(lambda module, args: bank.begin_step())

    def finish():
        ratios = []
        for p in projs:
            if getattr(p, "cache", None) == "fused":
                ratios.append(float(p.w.detach().abs().amax().float() / (bank.wcache[p.wslot] * 448.0)))
        rep = bank.report()
        rep.update(mode=mode, config={k: (sorted(v) if isinstance(v, frozenset) else str(v)) for k, v in cfg.items()},
                   projections=len(projs), fp8_weight_cache_mib=sum(
                       p.w.numel() * (2 if getattr(p, "w8t", None) is not None else 1) for p in projs
                       if getattr(p, "cache", None)) / 2**20,
                   max_weight_to_cache_range=max(ratios) if ratios else None)
        return rep
    return head, dict(head=cfg["head"], finish=finish, bank=bank, projs=projs)


def _fuse_norm(norm, lin, proj):
    assert norm.offset == 0.0 and norm.casting_mode == "llama" and norm.in_place, "unexpected Liger RMSNorm config"
    eps = norm.variance_epsilon
    weight = norm.weight
    norm.forward = MethodType(_identity, norm)
    lin.forward = MethodType(lambda self, h: _NormLinear.apply(h, weight, self.weight, self.bias, proj, eps), lin)


# ---------------------------------------------------------------------- tied LM head (G)
class FP8TiedHead:
    """FP8 forward and input gradient for the tied output head. The tied dW + AdamW update stays BF16 (it is
    optimizer-bandwidth bound, extended_fusion.launch settings) and its epilogue also refreshes the FP8 copy of the
    shared matrix. Wraps the baseline TiedLMHeadGradient so fuse_tied's deferred-gradient bookkeeping is reused."""

    def __init__(self, orig, opt, bank):
        self.orig, self.weight, self.stream, self.opt, self.bank = orig, orig.weight, orig.stream, opt, bank
        self.kind, self.name, self.cache = "head", "head", "fused"
        self.group = opt.param_groups[0]
        self.w = self.weight
        self.sx = bank.site("head.x", E4)
        self.wslot = bank.weight_site("head")
        self.gscale = None
        self.persist = 0

    def prepare(self):
        b = self.bank
        w = self.w.detach()
        amax = w.abs().amax().float()
        b.wamax[self.wslot] = amax
        b.wnext[self.wslot] = amax / 448.0
        b.wcache[self.wslot] = amax / 448.0
        self.w8 = torch.empty_like(w, dtype=E4)
        self.w8.copy_((w.float() / b.wcache[self.wslot]).to(E4))

    def __call__(self, hidden):
        return _Head.apply(hidden, self.weight, self)

    def grad_scale(self, rows):
        # Mean cross entropy: |d loss / d logit| <= 1/rows. A power-of-two scale with headroom keeps the in-register
        # E5M2 quantization exact (multiply == divide) and unsaturated without an amax pass.
        if self.gscale is None or self.gscale[0] != rows:
            s = 2.0 ** math.ceil(math.log2(1.0 / (rows * 57344.0)))
            self.gscale = (rows, torch.full((), s, device=self.w.device, dtype=torch.float32))
        return self.gscale[1]


class _Head(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, head):
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        x8, _, sx = head.bank.quant(x2d, head.sx, normal=True)
        logits = fw_fp8(x8, sx, head.w8, head.bank.wcache[head.wslot])
        ctx.save_for_backward(x2d)
        ctx.head, ctx.shape = head, x.shape
        return logits.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad):
        (x2d,) = ctx.saved_tensors
        head = ctx.head
        g2d = grad.reshape(-1, grad.shape[-1])
        assert g2d.is_contiguous()
        dx = dx_fp8(g2d, head.grad_scale(g2d.shape[0]), head.w8, head.bank.wcache[head.wslot], a_bf16=True)
        head.orig.enqueue(g2d, x2d)  # fuse_tied's defer: BF16 dW is merged with the embedding rows later
        return dx.view(ctx.shape), None, None


def _install_head(model, opt, bank, cfg, head):
    emb = model.model.embed_tokens
    if head is None or not hasattr(head, "enqueue") or emb.weight is not head.weight:
        raise RuntimeError("FP8 head expects the tied TiedLMHeadGradient + fuse_tied baseline path")
    wrapper = FP8TiedHead(head, opt, bank)
    wrapper.persist = cfg["persist"][2]

    def update(tokens, grad):
        dy, x = head.pending
        head.pending = None
        mapping, rows = compact(tokens, grad, wrapper.w.shape[0])
        head.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(head.stream):
            _launch_head(wrapper, x, dy, mapping, rows)
        for t in (x, dy, mapping, rows):
            t.record_stream(head.stream)

    def embed_forward(self, ids):
        return _EmbeddingWithDeferredGradient.apply(ids, self.weight, update)

    emb.forward = MethodType(embed_forward, emb)
    return wrapper


def _launch_head(head, x, dy, mapping, values):
    # extended_fusion.launch for the tied matrix (grouped 4, block 64, 3 stages, runtime betas) + FP8 cache epilogue.
    opt, group, w = head.opt, head.group, head.w
    opt._ensure_state_initialized(w, group)
    state = opt.state[w]
    state["step"].add_(1)
    m, v = state["exp_avg"], state["exp_avg_sq"]
    b1, b2 = group["betas"]
    rows, cols = w.shape
    b = head.bank
    tiles = rows // 64 * (cols // 64)
    persist = min(head.persist, tiles) if head.persist else 0
    _weight_gradient_adam[(persist or tiles,)](
        dy, x, w, m.kernel_tensor, m.kernel_scales_or_self, v.kernel_tensor, v.kernel_scales_or_self, state["step"],
        rows, cols, x.shape[0], group["lr"], b1, b2, group["eps"], 64, 64, 64, 4, mapping, values, None,
        b1, b2, group["lr"], group["eps"], group["weight_decay"], None, None, head.w8, None, b.wnext[head.wslot],
        b.wamax[head.wslot], cache_scale_out=b.wcache[head.wslot], persist=persist, num_stages=3)
