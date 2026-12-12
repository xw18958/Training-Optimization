"""Extend the packed Qwen BF16 gradient/Adam kernel to attention and tied embeddings."""
from types import MethodType

import torch
import triton
import triton.language as tl

from fused_grad_adam import _linear_forward, _weight_gradient_adam
from packed_qwen import _EmbeddingWithDeferredGradient


@triton.jit
def _compact_rows(ids, order, dy, mapping, values, n: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    token = tl.load(ids + i)
    if token != tl.load(ids + i - 1, i > 0, -1):
        cols = j * block + tl.arange(0, block)
        total = tl.full((block,), 0.0, tl.float32)
        k = i
        current = token
        while k < n and current == token:
            pos = tl.load(order + k).to(tl.int32)
            total += tl.load(dy + pos * width + cols, cols < width, 0.0).to(tl.float32)
            k += 1
            current = tl.load(ids + k, k < n, -1)
        tl.store(values + i * width + cols, total, cols < width)
        if j == 0:
            tl.store(mapping + token, i)


def compact(tokens, dy, vocab):
    ids, order = tokens.flatten().sort(stable=True)
    n, width = ids.numel(), dy.shape[-1]
    mapping = torch.full((vocab,), -1, device=dy.device, dtype=torch.int32)
    values = dy.new_empty((n, width))
    _compact_rows[(n, triton.cdiv(width, 256))](ids, order, dy, mapping, values, n, width, 256)
    return mapping, values


def launch(opt, weight, x, dy, mapping=None, values=None, check=None):
    group = opt.param_groups[0]
    rows, cols = weight.shape
    if (rows % 64 or cols % 64 or group["weight_decay"] or group["master_bytewidth"]
            or weight.dtype != torch.bfloat16 or not x.is_contiguous() or not dy.is_contiguous()
            or not any(p is weight for p in group["params"])):
        raise ValueError("Expected a contiguous packed BF16 projection managed by FlashAdamW")
    opt._ensure_state_initialized(weight, group)
    state = opt.state[weight]
    state["step"].add_(1)
    m, v = state["exp_avg"], state["exp_avg_sq"]
    b1, b2 = group["betas"]
    # Reuse the same vocabulary slice across column tiles before moving on.
    grouped = 4 if mapping is not None else 0
    grid = (rows // 64 * (cols // 64),) if grouped else (rows // 64, cols // 64)
    _weight_gradient_adam[grid](
        dy, x, weight, m.kernel_tensor, m.kernel_scales_or_self, v.kernel_tensor,
        v.kernel_scales_or_self, state["step"], rows, cols, x.shape[0],
        group["lr"], b1, b2, group["eps"], 64, 64, 64, grouped, mapping, values, check,
        b1, b2, group["lr"], group["eps"], group["weight_decay"], num_stages=3 if grouped else 4,
    )


def fuse_attention(model, opt, stream):
    def update(x, dy, weight):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch(opt, weight, x, dy)
        x.record_stream(stream)
        dy.record_stream(stream)

    for layer in model.model.layers:
        for linear in (layer.self_attn.qkv_proj, layer.self_attn.o_proj):
            if not any(p is linear.weight for p in opt.param_groups[0]["params"]):
                # The toy smoke model routes its small output matrix to native AdamW.
                continue
            linear._update_weight = update
            linear.forward = MethodType(_linear_forward, linear)


def fuse_tied(embedding, head, opt):
    if (embedding.weight is not head.weight or embedding.padding_idx is not None
            or embedding.max_norm is not None or embedding.scale_grad_by_freq):
        raise ValueError("Expected a shared embedding without padding or renormalization")

    def defer(dy, x):
        if head.pending is not None:
            raise RuntimeError("Tied gradient not consumed")
        head.pending = (dy, x)

    def update(tokens, grad):
        dy, x = head.pending
        head.pending = None
        mapping, rows = compact(tokens, grad, head.weight.shape[0])
        head.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(head.stream):
            launch(opt, head.weight, x, dy, mapping, rows)
        for t in (x, dy, mapping, rows):
            t.record_stream(head.stream)

    def forward(self, ids):
        return _EmbeddingWithDeferredGradient.apply(ids, self.weight, update)

    head.enqueue = defer
    embedding.forward = MethodType(forward, embedding)


@torch.no_grad()
def verify():
    from flashoptim import FlashAdamW
    from packed_qwen import _merge_embedding_rows
    torch.manual_seed(324)
    results = []
    for r, c, n in [(2048, 1536, 512), (1536, 1536, 512), (151936, 1536, 511)]:
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        w = torch.nn.Parameter(rand(r, c).mul_(0.01))
        ref = torch.nn.Parameter(w.clone())
        def adam(p):
            return FlashAdamW([p], lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0., master_weight_bits=None)
        opt, base = adam(w), adam(ref)
        for i in range(3):
            x, dy = rand(n, c), rand(n, r).mul_(0.001)
            target = dy.t().mm(x)
            mapping = values = None
            if n == 511:
                tokens = torch.randint(0, 200, (512,), device="cuda")
                tokens[0], tokens[-1] = 0, r - 1
                grad = rand(512, c).mul_(0.01)
                ids, order = tokens.sort(stable=True)
                _merge_embedding_rows[(512, triton.cdiv(c, 256))](target, grad, ids, order, 512, c, -1, 256)
                mapping, values = compact(tokens, grad, r)
            actual = torch.empty_like(w) if i < 2 else None
            launch(opt, w, x, dy, mapping, values, actual)
            ref.grad = target
            base.step_param(ref)
            errors = {"weight": int((w != ref).sum())}
            if actual is not None:
                errors["gradient"] = int((target != actual).sum())
            for key in ("exp_avg", "exp_avg_sq"):
                for attr in ("kernel_tensor", "kernel_scales_or_self"):
                    a, b = [getattr(o.state[p][key], attr) for o, p in ((opt, w), (base, ref))]
                    errors[key + "." + attr] = int((a != b).sum())
            results.append(dict(shape=[r, c], step=i+1, gradient_dump=actual is not None, mismatches=errors))
            del target, actual
            ref.grad = None
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(verify(), indent=2))
