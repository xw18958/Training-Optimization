"""BF16 FFN weight-gradient GEMM with an 8-bit AdamW epilogue."""

from types import MethodType

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from fp8_cvt import fp8_rn, opaque


@triton.jit
def _wga_tile(row_tile, col_tile, dy, x, weight, momentum, momentum_scales, variance, variance_scales, step,
    outputs: tl.constexpr, inputs: tl.constexpr, tokens: tl.constexpr,
    lr: tl.constexpr, beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    rows_per_tile: tl.constexpr, cols_per_tile: tl.constexpr, reduction_tile: tl.constexpr,
    row_index, row_values, check_gradient, runtime_beta1, runtime_beta2,
    runtime_lr, runtime_eps, runtime_decay,
    input_scale, grad_scale, cache, cache_t, cache_scale, maxima,
    dy_t: tl.constexpr, x_t: tl.constexpr, token_stride: tl.constexpr, cache_scale_out,
    pre_m=None, pre_v=None, pre_ms=None, pre_vs=None, pre_w=None):
    # One 64x64 output tile: weight-gradient GEMM, then the 8-bit AdamW update (and optional FP8 cache refresh).
    rows = row_tile * rows_per_tile + tl.arange(0, rows_per_tile)
    cols = col_tile * cols_per_tile + tl.arange(0, cols_per_tile)
    reduction = tl.arange(0, reduction_tile)
    accumulator = tl.full((rows_per_tile, cols_per_tile), 0, tl.float32)
    for tile in range(tl.cdiv(tokens, reduction_tile)):
        k = tile * reduction_tile + reduction
        if input_scale is None:
            left = tl.load(dy + k[None, :] * outputs + rows[:, None], k[None, :] < tokens, 0)
            right = tl.load(x + k[:, None] * inputs + cols[None, :], k[:, None] < tokens, 0)
            accumulator = tl.dot(left, right, accumulator)
        else:
            if dy_t:
                left = tl.load(dy + rows[:, None] * token_stride + k[None, :], k[None, :] < tokens, 0.0)
            else:
                left = tl.load(dy + k[None, :] * outputs + rows[:, None], k[None, :] < tokens, 0.0)
            if x_t:
                right = tl.load(x + cols[None, :] * token_stride + k[:, None], k[:, None] < tokens, 0.0)
            else:
                right = tl.load(x + k[:, None] * inputs + cols[None, :], k[:, None] < tokens, 0.0)
            accumulator += opaque(tl.dot(left, right))  # FP32 promotion per K-chunk (see fp8_cvt)
    if input_scale is not None:
        accumulator = accumulator * (tl.load(input_scale) * tl.load(grad_scale))

    # The eager path rounds the GEMM gradient to BF16 before Adam reads it.
    groups_per_tile: tl.constexpr = cols_per_tile // 32
    offsets = rows[:, None] * inputs + cols[None, :]
    rounded = accumulator.to(tl.bfloat16)
    if row_index is not None:
        indices = tl.load(row_index + rows)
        sparse = tl.load(row_values + indices[:, None] * inputs + cols[None, :], indices[:, None] >= 0, 0)
        rounded = (rounded.to(tl.float32) + sparse.to(tl.float32)).to(tl.bfloat16)
    if check_gradient is not None:
        tl.store(check_gradient + offsets, rounded)
    gradient = rounded.to(tl.float32).reshape((rows_per_tile, groups_per_tile, 32))
    scale_cols = col_tile * groups_per_tile + tl.arange(0, groups_per_tile)
    scale_offsets = rows[:, None] * (inputs // 32) + scale_cols[None, :]

    if pre_m is None:
        m = tl.load(momentum + offsets).to(tl.float32).reshape((rows_per_tile, groups_per_tile, 32)) / 127.0
        v = tl.load(variance + offsets).to(tl.float32).reshape((rows_per_tile, groups_per_tile, 32)) / 255.0
        m = (m / (2.0 - tl.abs(m))) * tl.load(momentum_scales + scale_offsets).to(tl.float32)[:, :, None]
        v = v * tl.load(variance_scales + scale_offsets).to(tl.float32)[:, :, None]
    else:  # state prefetched by the persistent loop while the previous tile was computed
        m = pre_m.to(tl.float32).reshape((rows_per_tile, groups_per_tile, 32)) / 127.0
        v = pre_v.to(tl.float32).reshape((rows_per_tile, groups_per_tile, 32)) / 255.0
        m = (m / (2.0 - tl.abs(m))) * pre_ms.to(tl.float32)[:, :, None]
        v = v * pre_vs.to(tl.float32)[:, :, None]
    count = tl.load(step).to(tl.int32)
    if runtime_beta1 is None:
        m = m * beta1 + gradient * (1.0 - beta1)
        v = v * v * beta2 + gradient * gradient * (1.0 - beta2)
        corrected_m = m / (1.0 - libdevice.pow(beta1, count))
        corrected_v = v / (1.0 - libdevice.pow(beta2, count))
    else:
        # Preserve FlashAdamW's float32 subtraction for the two unfused projections.
        m = tl.fma(gradient, tl.full(gradient.shape, 1.0 - runtime_beta1, tl.float32), m * runtime_beta1)
        v = tl.fma(gradient * gradient, tl.full(gradient.shape, 1.0 - runtime_beta2, tl.float32), v * v * runtime_beta2)
        corrected_m = m / (1.0 - libdevice.pow(runtime_beta1, count))
        corrected_v = v / (1.0 - libdevice.pow(runtime_beta2, count))
    if pre_w is None:
        old_weight = tl.load(weight + offsets).to(tl.float32)
    else:
        old_weight = pre_w.to(tl.float32)
    if runtime_lr is None:
        delta = (lr * corrected_m / (tl.sqrt(corrected_v) + eps)).reshape((rows_per_tile, cols_per_tile))
    else:
        old_weight = old_weight * (1.0 - runtime_decay)
        delta = (runtime_lr * corrected_m / (tl.sqrt(corrected_v) + runtime_eps)).reshape((rows_per_tile, cols_per_tile))
    new_weight = (old_weight - delta).to(tl.bfloat16)
    tl.store(weight + offsets, new_weight)
    if cache is not None:
        wf = new_weight.to(tl.float32)
        q = fp8_rn(wf / tl.load(cache_scale), cache.dtype.element_ty)
        tl.store(cache + offsets, q)
        if cache_t is not None:
            tl.store(cache_t + cols[:,None] * outputs + rows[None,:], tl.trans(q))
        if maxima is not None:
            tl.atomic_max(maxima, tl.max(tl.max(tl.abs(wf), axis=1), axis=0))
        if cache_scale_out is not None:
            # Every program writes the same value: the scale the refreshed cache was quantized with.
            tl.store(cache_scale_out, tl.load(cache_scale))

    v = tl.sqrt(v)
    m_scale = tl.maximum(tl.max(tl.abs(m), axis=2), 1.0e-12)
    v_scale = tl.maximum(tl.max(v, axis=2), 1.0e-12)
    m = m / m_scale[:, :, None]
    v = v / v_scale[:, :, None]
    m = tl.floor((2.0 * m / (1.0 + tl.abs(m))) * 127.0 + 0.5)
    v = tl.floor(v * 255.0 + 0.5)
    tl.store(momentum + offsets, m.reshape((rows_per_tile, cols_per_tile)).to(tl.int8))
    tl.store(variance + offsets, v.reshape((rows_per_tile, cols_per_tile)).to(tl.uint8))
    tl.store(momentum_scales + scale_offsets, m_scale.to(tl.float16))
    tl.store(variance_scales + scale_offsets, v_scale.to(tl.float16))


@triton.jit
def _wga_states(row_tile, col_tile, weight, momentum, momentum_scales, variance, variance_scales,
                inputs: tl.constexpr, rows_per_tile: tl.constexpr, cols_per_tile: tl.constexpr):
    rows = row_tile * rows_per_tile + tl.arange(0, rows_per_tile)
    cols = col_tile * cols_per_tile + tl.arange(0, cols_per_tile)
    groups: tl.constexpr = cols_per_tile // 32
    offsets = rows[:, None] * inputs + cols[None, :]
    scale_offsets = rows[:, None] * (inputs // 32) + (col_tile * groups + tl.arange(0, groups))[None, :]
    return (tl.load(momentum + offsets), tl.load(variance + offsets), tl.load(momentum_scales + scale_offsets),
            tl.load(variance_scales + scale_offsets), tl.load(weight + offsets))


@triton.jit
def _tile_index(t, outputs: tl.constexpr, inputs: tl.constexpr, rows_per_tile: tl.constexpr,
                cols_per_tile: tl.constexpr, tile_group_rows: tl.constexpr):
    row_tiles: tl.constexpr = outputs // rows_per_tile
    col_tiles: tl.constexpr = inputs // cols_per_tile
    if tile_group_rows:
        tiles_per_group: tl.constexpr = tile_group_rows * col_tiles
        first_row = (t // tiles_per_group) * tile_group_rows
        actual_rows = tl.minimum(row_tiles - first_row, tile_group_rows)
        offset = t % tiles_per_group
        row_tile = first_row + offset % actual_rows
        col_tile = offset // actual_rows
    else:  # same order as the 2-D grid's dispatch (row tile fastest)
        row_tile = t % row_tiles
        col_tile = t // row_tiles
    return row_tile, col_tile


@triton.jit
def _weight_gradient_adam(
    dy, x, weight, momentum, momentum_scales, variance, variance_scales, step,
    outputs: tl.constexpr, inputs: tl.constexpr, tokens: tl.constexpr,
    lr: tl.constexpr, beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    rows_per_tile: tl.constexpr, cols_per_tile: tl.constexpr, reduction_tile: tl.constexpr,
    tile_group_rows: tl.constexpr = 0,
    row_index=None, row_values=None, check_gradient=None, runtime_beta1=None, runtime_beta2=None,
    runtime_lr=None, runtime_eps=None, runtime_decay=None,
    input_scale=None, grad_scale=None, cache=None, cache_t=None, cache_scale=None, maxima=None,
    dy_t: tl.constexpr = False, x_t: tl.constexpr = False, token_stride: tl.constexpr = 0, cache_scale_out=None,
    persist: tl.constexpr = 0, prefetch: tl.constexpr = 0,
):
    # FP8 path: input_scale/grad_scale are per-tensor dequantization scales. dy_t/x_t select token-contiguous
    # (transposed, row stride token_stride) storage; otherwise dy is [tokens, outputs] and x is [tokens, inputs].
    # cache/cache_t receive the updated weight in FP8 (row-major and transposed) quantized with cache_scale;
    # maxima, if given, is a single float32 that receives atomic max |new weight| for the next scale.
    # persist > 0: launched with grid (persist,); each program loops over tiles with that stride, so the update
    # occupies at most `persist` CTAs and leaves the other SMs to kernels on other streams. Same per-tile math.
    if persist:
        total: tl.constexpr = (outputs // rows_per_tile) * (inputs // cols_per_tile)
        if prefetch:
            # Software pipelining across tiles: load the next tile's optimizer state and weights (owned by this
            # program only) before computing the current tile, so their DRAM latency hides behind the GEMM.
            rt, ct = _tile_index(tl.program_id(0), outputs, inputs, rows_per_tile, cols_per_tile, tile_group_rows)
            pm, pv, pms, pvs, pw = _wga_states(rt, ct, weight, momentum, momentum_scales, variance,
                                               variance_scales, inputs, rows_per_tile, cols_per_tile)
            for t in range(tl.program_id(0), total, persist):
                rn, cn = _tile_index(tl.minimum(t + persist, total - 1), outputs, inputs, rows_per_tile,
                                     cols_per_tile, tile_group_rows)
                nm, nv, nms, nvs, nw = _wga_states(rn, cn, weight, momentum, momentum_scales, variance,
                                                   variance_scales, inputs, rows_per_tile, cols_per_tile)
                row_tile, col_tile = _tile_index(t, outputs, inputs, rows_per_tile, cols_per_tile, tile_group_rows)
                _wga_tile(row_tile, col_tile, dy, x, weight, momentum, momentum_scales, variance, variance_scales, step, outputs, inputs, tokens, lr,
                  beta1, beta2, eps, rows_per_tile, cols_per_tile, reduction_tile, row_index, row_values,
                  check_gradient, runtime_beta1, runtime_beta2, runtime_lr, runtime_eps, runtime_decay, input_scale,
                  grad_scale, cache, cache_t, cache_scale, maxima, dy_t, x_t, token_stride, cache_scale_out, pm, pv, pms, pvs, pw)
                pm, pv, pms, pvs, pw = nm, nv, nms, nvs, nw
        else:
            for t in range(tl.program_id(0), total, persist):
                row_tile, col_tile = _tile_index(t, outputs, inputs, rows_per_tile, cols_per_tile, tile_group_rows)
                _wga_tile(row_tile, col_tile, dy, x, weight, momentum, momentum_scales, variance, variance_scales, step, outputs, inputs, tokens, lr,
                  beta1, beta2, eps, rows_per_tile, cols_per_tile, reduction_tile, row_index, row_values,
                  check_gradient, runtime_beta1, runtime_beta2, runtime_lr, runtime_eps, runtime_decay, input_scale,
                  grad_scale, cache, cache_t, cache_scale, maxima, dy_t, x_t, token_stride, cache_scale_out)
    else:
        if tile_group_rows:
            row_tile, col_tile = _tile_index(tl.program_id(0), outputs, inputs, rows_per_tile, cols_per_tile,
                                             tile_group_rows)
        else:
            row_tile = tl.program_id(0)
            col_tile = tl.program_id(1)
        _wga_tile(row_tile, col_tile, dy, x, weight, momentum, momentum_scales, variance, variance_scales, step, outputs, inputs, tokens, lr,
                  beta1, beta2, eps, rows_per_tile, cols_per_tile, reduction_tile, row_index, row_values,
                  check_gradient, runtime_beta1, runtime_beta2, runtime_lr, runtime_eps, runtime_decay, input_scale,
                  grad_scale, cache, cache_t, cache_scale, maxima, dy_t, x_t, token_stride, cache_scale_out)


class _LinearWithAdam(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias, updater):
        ctx.save_for_backward(inputs, weight)
        ctx.has_bias = bias is not None
        ctx.updater = updater
        return torch.nn.functional.linear(inputs, weight, bias)

    @staticmethod
    def backward(ctx, gradient):
        inputs, weight = ctx.saved_tensors
        gradient = gradient.reshape(-1, gradient.shape[-1]).contiguous()
        activation = inputs.reshape(-1, inputs.shape[-1]).contiguous()
        input_gradient = gradient.mm(weight).view_as(inputs)
        ctx.updater(activation, gradient, weight)
        bias_gradient = gradient.sum(dim=0) if ctx.has_bias else None
        return input_gradient, None, bias_gradient, None


def _linear_forward(self, inputs):
    return _LinearWithAdam.apply(inputs, self.weight, self.bias, self._update_weight)


def fuse_linear_adam(projections, optimizer, update_stream, tile_group_rows=0, tune_gate=False):
    group = optimizer.param_groups[0]
    if len(optimizer.param_groups) != 1 or group["weight_decay"] != 0 or group["master_bytewidth"]:
        raise ValueError("This benchmark kernel expects one Adam group with no decay or master correction")
    managed = {id(weight) for weight in group["params"]}

    def launch(activation, gradient, weight):
        optimizer._ensure_state_initialized(weight, group)
        state = optimizer.state[weight]
        state["step"].add_(1)
        momentum, variance = state["exp_avg"], state["exp_avg_sq"]
        rows, cols = weight.shape
        beta1, beta2 = group["betas"]
        # Measured on RTX 4090 for Qwen2.5-1.5B with 512 positions.
        reduction_tile, stages = (64, 4) if rows > cols else (32, 3)
        grouping = tile_group_rows
        if tune_gate and (rows, cols, activation.shape[0]) == (17920, 1536, 512):
            stages, grouping = 3, 1
        grid = (rows // 64 * (cols // 64),) if grouping else (rows // 64, cols // 64)
        _weight_gradient_adam[grid](
            gradient, activation, weight, momentum.kernel_tensor, momentum.kernel_scales_or_self,
            variance.kernel_tensor, variance.kernel_scales_or_self, state["step"],
            rows, cols, activation.shape[0], group["lr"], beta1, beta2, group["eps"],
            64, 64, reduction_tile, grouping, num_stages=stages,
        )

    def update(activation, gradient, weight):
        if update_stream is None:
            launch(activation, gradient, weight)
            return
        update_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(update_stream):
            launch(activation, gradient, weight)
        activation.record_stream(update_stream)
        gradient.record_stream(update_stream)

    for linear in projections:
        rows, cols = linear.weight.shape
        if id(linear.weight) not in managed or rows % 64 or cols % 64 or linear.weight.dtype != torch.bfloat16:
            raise ValueError("Incompatible linear projection for the fused gradient kernel")
        linear._update_weight = update
        linear.forward = MethodType(_linear_forward, linear)


def fuse_ffn_adam(model, optimizer, update_stream, tile_group_rows=0, tune_gate=False):
    projections = [
        linear for layer in model.model.layers for linear in (layer.mlp.gate_up_proj, layer.mlp.down_proj)
    ]
    fuse_linear_adam(projections, optimizer, update_stream, tile_group_rows, tune_gate)
