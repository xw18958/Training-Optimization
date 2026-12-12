"""Combine the residual gradient and the RMSNorm input gradient before storing them."""

from types import MethodType

import torch
import triton
import triton.language as tl
from liger_kernel.ops import LigerRMSNormFunction
from liger_kernel.ops.rms_norm import rms_norm_forward


@triton.jit
def _residual_rms_backward(
    norm_gradient, residual_gradient, inputs, weights, reciprocal_rms, input_gradient, weight_partials,
    rows: tl.constexpr, width: tl.constexpr, rows_per_program: tl.constexpr, tile: tl.constexpr,
):
    program = tl.program_id(0)
    columns = tl.arange(0, tile)
    valid = columns < width
    scale = tl.load(weights + columns, valid, 0).to(tl.float32)
    partial = tl.full((tile,), 0, tl.float32)
    for row in range(program * rows_per_program, tl.minimum((program + 1) * rows_per_program, rows)):
        index = row * width + columns
        dy = tl.load(norm_gradient + index, valid, 0)
        x = tl.load(inputs + index, valid, 0).to(tl.float32)
        rms = tl.load(reciprocal_rms + row)
        scaled = (dy * scale).to(tl.float32)
        dx = rms * scaled + rms * (-(1 / width) * rms * rms * tl.sum(scaled * x, 0) * x)
        # The separate RMSNorm backward stores BF16 before PyTorch adds the residual branch.
        skip = tl.load(residual_gradient + index, valid, 0).to(tl.float32)
        merged = dx.to(dy.dtype).to(tl.float32) + skip
        tl.store(input_gradient + index, merged, valid)
        partial += dy * (x * rms).to(dy.dtype)
    tl.store(weight_partials + program * width + columns, partial, valid)


class _ResidualRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, activation, weights, eps):
        merged = residual + activation
        normalized, flat, reciprocal_rms, block, warps, _ = rms_norm_forward(merged, weights, eps, 0.0, "llama", None)
        ctx.save_for_backward(flat, weights, reciprocal_rms)
        ctx.block = block
        ctx.warps = warps
        return merged, normalized

    @staticmethod
    def backward(ctx, skip_gradient, norm_gradient):
        flat, weights, reciprocal_rms = ctx.saved_tensors
        rows, width = flat.shape
        programs = torch.cuda.get_device_properties(flat.device).multi_processor_count
        partials = torch.empty((programs, width), dtype=torch.float32, device=flat.device)
        input_gradient = torch.empty_like(flat)
        _residual_rms_backward[(programs,)](
            norm_gradient.contiguous(), skip_gradient.contiguous(), flat, weights, reciprocal_rms, input_gradient,
            partials, rows, width, triton.cdiv(rows, programs), ctx.block, num_warps=ctx.warps,
        )
        merged = input_gradient.view_as(norm_gradient)
        return merged, merged, partials.sum(0).to(weights.dtype), None


def _decoder_forward(
    self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
    use_cache=False, position_embeddings=None, **kwargs,
):
    attended, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states), attention_mask=attention_mask, position_ids=position_ids,
        past_key_values=past_key_values, use_cache=use_cache, position_embeddings=position_embeddings, **kwargs,
    )
    norm = self.post_attention_layernorm
    residual, normalized = _ResidualRMSNorm.apply(hidden_states, attended, norm.weight, norm.variance_epsilon)
    return residual + self.mlp(normalized)


def fuse_residual_backward(model):
    for layer in model.model.layers:
        norm = layer.post_attention_layernorm
        if norm.casting_mode != "llama" or norm.offset != 0.0 or norm.weight.dtype != torch.bfloat16:
            raise ValueError("Expected Qwen's BF16 post-attention RMSNorm")
        layer.forward = MethodType(_decoder_forward, layer)


def verify_residual_backward():
    rng = torch.Generator(device="cuda").manual_seed(63)

    def random(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    shape = (1, 512, 1536)
    residual, activation = random(shape).requires_grad_(), random(shape).requires_grad_()
    weights = random((shape[-1],)).requires_grad_()
    upstream = random(shape), random(shape)
    merged = residual + activation
    reference = merged, LigerRMSNormFunction.apply(merged, weights, 1e-6, 0.0, "llama", False, None)
    fused = _ResidualRMSNorm.apply(residual, activation, weights, 1e-6)
    exact_outputs = [torch.equal(a, b) for a, b in zip(reference, fused, strict=True)]
    expected = torch.autograd.grad(reference, (residual, activation, weights), upstream)
    measured = torch.autograd.grad(fused, (residual, activation, weights), upstream)
    max_difference = [float((a.float() - b.float()).abs().max()) for a, b in zip(expected, measured, strict=True)]
    if not all(exact_outputs) or any(max_difference):
        raise AssertionError(f"Residual RMSNorm numerical check failed: {exact_outputs}, {max_difference}")
    return {"input_shape": list(shape), "bitwise_equal_output": exact_outputs, "gradient_max_difference": max_difference}
