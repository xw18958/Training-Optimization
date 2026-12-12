"""Pack Qwen2 projections that consume the same input into larger GEMMs."""

from types import MethodType

import torch
import triton
import triton.language as tl
from torch import nn
from transformers.models.qwen2 import modeling_qwen2 as qwen


def pack_linear(*projections):
    weight = torch.cat([projection.weight.detach() for projection in projections])
    with torch.device("meta"):
        packed = nn.Linear(weight.shape[1], weight.shape[0], bias=projections[0].bias is not None)
    packed.weight = nn.Parameter(weight)
    if packed.bias is not None:
        packed.bias = nn.Parameter(torch.cat([projection.bias.detach() for projection in projections]))
    return packed


def attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    shape = hidden_states.shape[:-1]
    projected = self.qkv_proj(hidden_states).split(self.qkv_widths, dim=-1)
    query, key, value = (tensor.view(*shape, -1, self.head_dim).transpose(1, 2) for tensor in projected)
    query, key = qwen.apply_rotary_pos_emb(query, key, *position_embeddings)
    if self._benchmark_causal_flash:
        if past_key_values is not None or self.sliding_window is not None:
            raise ValueError("This FlashAttention path expects full, unpadded causal self-attention")
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=True, scale=self.scaling,
            dropout_p=self.attention_dropout if self.training else 0.0,
            enable_gqa=self.num_key_value_groups > 1,
        )
        return self.o_proj(output.transpose(1, 2).reshape(*shape, -1).contiguous()), None
    if past_key_values is not None:
        key, value = past_key_values.update(key, value, self.layer_idx)

    attention = qwen.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, qwen.eager_attention_forward,
    )
    output, weights = attention(
        self, query, key, value, attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling, sliding_window=self.sliding_window, **kwargs,
    )
    return self.o_proj(output.reshape(*shape, -1).contiguous()), weights


@triton.jit
def _packed_swiglu(packed, output, grad_output, width: tl.constexpr, tile: tl.constexpr, backward: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * tile + tl.arange(0, tile)
    mask = columns < width
    gate_offsets = row * (2 * width) + columns
    output_offsets = row * width + columns
    gate = tl.load(packed + gate_offsets, mask, 0).to(tl.float32)
    up = tl.load(packed + gate_offsets + width, mask, 0)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    if backward:
        gradient = tl.load(grad_output + output_offsets, mask, 0)
        tl.store(output + gate_offsets, gradient * (silu * (1 - sigmoid) + sigmoid) * up, mask)
        tl.store(output + gate_offsets + width, gradient * silu, mask)
    else:
        tl.store(output + output_offsets, silu.to(up.dtype) * up, mask)


class _PackedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed):
        ctx.save_for_backward(packed)
        if not packed.is_contiguous():
            raise ValueError("Packed SwiGLU expects contiguous projected activations")
        width = packed.shape[-1] // 2
        output = packed.new_empty((*packed.shape[:-1], width))
        _packed_swiglu[(output.numel() // width, triton.cdiv(width, 1024))](
            packed, output, output, width, 1024, False,
        )
        return output

    @staticmethod
    def backward(ctx, gradient):
        (packed,) = ctx.saved_tensors
        width = gradient.shape[-1]
        result = torch.empty_like(packed)
        _packed_swiglu[(gradient.numel() // width, triton.cdiv(width, 1024))](
            packed, result, gradient.contiguous(), width, 1024, True,
        )
        return result


def mlp_forward(self, hidden_states):
    return self.down_proj(_PackedSwiGLU.apply(self.gate_up_proj(hidden_states)))


def pack_qwen_projections(model, causal_flash=False):
    for layer in model.model.layers:
        attention = layer.self_attn
        attention._benchmark_causal_flash = causal_flash
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        attention.qkv_widths = tuple(projection.out_features for projection in projections)
        attention.qkv_proj = pack_linear(*projections)
        del attention.q_proj, attention.k_proj, attention.v_proj
        attention.forward = MethodType(attention_forward, attention)

        mlp = layer.mlp
        mlp.gate_up_proj = pack_linear(mlp.gate_proj, mlp.up_proj)
        del mlp.gate_proj, mlp.up_proj
        mlp.forward = MethodType(mlp_forward, mlp)


def unpacked_parameters(model):
    parameters = dict(model.named_parameters())
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        prefix = f"model.layers.{index}.self_attn"
        for attribute in ("weight", "bias"):
            packed = getattr(attention.qkv_proj, attribute)
            for name, value in zip(("q_proj", "k_proj", "v_proj"), packed.split(attention.qkv_widths), strict=True):
                parameters[f"{prefix}.{name}.{attribute}"] = value
        gate, up = layer.mlp.gate_up_proj.weight.chunk(2, dim=0)
        parameters[f"model.layers.{index}.mlp.gate_proj.weight"] = gate
        parameters[f"model.layers.{index}.mlp.up_proj.weight"] = up
    return parameters


class _LMHeadWithDeferredWeightGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, overlap):
        ctx.save_for_backward(hidden, weight)
        ctx.overlap = overlap
        return torch.nn.functional.linear(hidden, weight)

    @staticmethod
    def backward(ctx, gradient):
        hidden, weight = ctx.saved_tensors
        ctx.overlap.enqueue(gradient, hidden)
        return gradient.mm(weight), None, None


class TiedLMHeadGradient:
    """Overlap dense head weight gradients, then add the embedding contribution."""

    def __init__(self, head, stream):
        if head.bias is not None:
            raise ValueError("Expected a bias-free output head")
        self.weight = head.weight
        self.stream = stream
        self.pending = None

    def __call__(self, hidden):
        return _LMHeadWithDeferredWeightGradient.apply(hidden, self.weight, self)

    def enqueue(self, gradient, hidden):
        if self.pending is not None:
            raise RuntimeError("The previous tied output-head gradient has not been consumed")
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.pending = gradient.t().mm(hidden)
        gradient.record_stream(self.stream)
        hidden.record_stream(self.stream)

    def merge_into_embedding_gradient(self):
        if self.pending is None:
            raise RuntimeError("The tied embedding update is missing the dense output-head gradient")
        self.weight.grad.add_(self.pending)
        self.pending = None


@triton.jit
def _merge_embedding_rows(
    head_gradient, embedding_gradient, sorted_ids, order,
    count: tl.constexpr, hidden: tl.constexpr, padding: tl.constexpr, tile: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.load(sorted_ids + row)
    previous = tl.load(sorted_ids + row - 1, row > 0, -1)
    if token != previous and token != padding:
        columns = tl.program_id(1) * tile + tl.arange(0, tile)
        accumulator = tl.full((tile,), 0.0, tl.float32)
        position = row
        current = token
        while position < count and current == token:
            source = tl.load(order + position).to(tl.int32)
            gradient = tl.load(embedding_gradient + source * hidden + columns, columns < hidden, 0.0)
            accumulator += gradient.to(tl.float32)
            position += 1
            current = tl.load(sorted_ids + position, position < count, -1)
        destination = token.to(tl.int32) * hidden + columns
        dense_gradient = tl.load(head_gradient + destination, columns < hidden, 0.0)
        embedding = accumulator.to(dense_gradient.dtype).to(tl.float32)
        tl.store(head_gradient + destination, dense_gradient.to(tl.float32) + embedding, columns < hidden)


class _EmbeddingWithDeferredGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, weight, update):
        ctx.save_for_backward(tokens)
        ctx.update = update
        return torch.nn.functional.embedding(tokens, weight)

    @staticmethod
    def backward(ctx, gradient):
        (tokens,) = ctx.saved_tensors
        ctx.update(tokens, gradient.contiguous())
        return None, None, None


def overlap_tied_embedding_gradient(embedding, head, optimizer):
    """Merge only the looked-up embedding rows before the tied AdamW update."""
    if embedding.weight is not head.weight or embedding.max_norm is not None or embedding.scale_grad_by_freq:
        raise ValueError("Unexpected tied-embedding configuration")
    group = optimizer.param_groups[0]
    weight = embedding.weight
    padding = embedding.padding_idx if embedding.padding_idx is not None else -1

    def update(tokens, gradient):
        if head.pending is None:
            raise RuntimeError("The tied embedding update is missing the dense output-head gradient")
        head.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(head.stream):
            sorted_ids, order = torch.sort(tokens.reshape(-1), stable=True)
            hidden = gradient.shape[-1]
            _merge_embedding_rows[(order.numel(), triton.cdiv(hidden, 256))](
                head.pending, gradient, sorted_ids, order, order.numel(), hidden, padding, 256,
            )
            weight.grad = head.pending
            optimizer.step_param(weight, group)
            weight.grad = None
            head.pending = None
        tokens.record_stream(head.stream)
        gradient.record_stream(head.stream)

    def embedding_forward(self, tokens):
        return _EmbeddingWithDeferredGradient.apply(tokens, self.weight, update)

    embedding.forward = MethodType(embedding_forward, embedding)
