"""FP32 cross-entropy math on BF16 logits with no host synchronization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _local_statistics(logits, targets, maxima, sums, target_logits, vocab: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    columns = part * tile + tl.arange(0, tile)
    values = tl.load(logits + row * vocab + columns, columns < vocab, -float("inf")).to(tl.float32)
    maximum = tl.max(values, axis=0)
    exponent_sum = tl.sum(tl.exp(values - maximum), axis=0)
    index = row * tl.num_programs(1) + part
    tl.store(maxima + index, maximum)
    tl.store(sums + index, exponent_sum)
    if part == 0:
        label = tl.load(targets + row).to(tl.int32)
        tl.store(target_logits + row, tl.load(logits + row * vocab + label).to(tl.float32))


@triton.jit
def _loss_and_gradient(
    logits, targets, maxima, sums, target_logits, loss,
    vocab: tl.constexpr, tile: tl.constexpr, partial_tile: tl.constexpr, token_count: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    count = tl.num_programs(1)
    offsets = tl.arange(0, partial_tile)
    part_maxima = tl.load(maxima + row * count + offsets, offsets < count, -float("inf"))
    part_sums = tl.load(sums + row * count + offsets, offsets < count, 0.0)
    maximum = tl.max(part_maxima, axis=0)
    exponent_sum = tl.sum(part_sums * tl.exp(part_maxima - maximum), axis=0)
    columns = part * tile + tl.arange(0, tile)
    index = row * vocab + columns
    values = tl.load(logits + index, columns < vocab, -float("inf")).to(tl.float32)
    label = tl.load(targets + row).to(tl.int32)
    gradient = (tl.exp(values - maximum) / exponent_sum - (columns == label).to(tl.float32)) / token_count
    tl.store(logits + index, gradient, columns < vocab)
    if part == 0:
        tl.store(loss + row, (maximum - tl.load(target_logits + row)) + tl.log(exponent_sum))


@triton.jit
def _scale_gradient(values, multiplier, count: tl.constexpr, tile: tl.constexpr):
    scale = tl.load(multiplier).to(tl.float32)
    if scale != 1.0:
        offsets = tl.program_id(0) * tile + tl.arange(0, tile)
        gradient = tl.load(values + offsets, offsets < count, 0.0).to(tl.float32)
        tl.store(values + offsets, gradient * scale, offsets < count)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        rows, vocab = logits.shape
        if not logits.is_contiguous() or not targets.is_contiguous() or targets.numel() != rows:
            raise ValueError("Expected contiguous logits and one valid vocabulary index per row")
        tile = 8192
        parts = triton.cdiv(vocab, tile)
        partials = torch.empty((2, rows, parts), device=logits.device, dtype=torch.float32)
        target_logits = torch.empty(rows, device=logits.device, dtype=torch.float32)
        loss = torch.empty_like(target_logits)
        _local_statistics[(rows, parts)](logits, targets, partials[0], partials[1], target_logits, vocab, tile, num_warps=8)
        _loss_and_gradient[(rows, parts)](
            logits, targets, partials[0], partials[1], target_logits, loss,
            vocab, tile, triton.next_power_of_2(parts), rows, num_warps=8,
        )
        ctx.save_for_backward(logits)
        return loss.mean()

    @staticmethod
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        # Standard training has upstream=1; use a GPU branch to avoid a host sync.
        tile = 4096
        _scale_gradient[(triton.cdiv(gradient.numel(), tile),)](gradient, upstream, gradient.numel(), tile)
        return gradient, None


def graph_cross_entropy(logits, targets):
    """Consume fresh logits and return their mean loss for unmasked targets."""
    return _CrossEntropy.apply(logits, targets)
