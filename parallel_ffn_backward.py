"""Schedule both full FFN linear gradients before applying the existing AdamW update."""

from types import MethodType

import torch
import torch.nn.functional as F


def linear_backward(activation, upstream, weight, weight_stream=None):
    if weight_stream is None:
        return upstream.mm(weight), upstream.T.mm(activation)

    producer = torch.cuda.current_stream()
    weight_stream.wait_stream(producer)
    with torch.cuda.stream(weight_stream):
        weight_gradient = upstream.T.mm(activation)
    upstream.record_stream(weight_stream)
    activation.record_stream(weight_stream)
    return upstream.mm(weight), weight_gradient


class _LinearWithScheduledGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, activation, weight, schedule):
        ctx.save_for_backward(activation, weight)
        ctx.schedule = schedule
        return F.linear(activation, weight)

    @staticmethod
    def backward(ctx, gradient):
        activation, weight = ctx.saved_tensors
        upstream = gradient.reshape(-1, gradient.shape[-1]).contiguous()
        flattened = activation.reshape(-1, activation.shape[-1]).contiguous()
        return ctx.schedule(flattened, upstream, weight).view_as(activation), None, None


def _linear_forward(self, activation):
    return _LinearWithScheduledGradients.apply(activation, self.weight, self._schedule_gradients)


def schedule_ffn_gradients(model, optimizer, update_stream, parallel):
    group, = optimizer.param_groups
    managed = {id(weight) for weight in group["params"]}
    weight_stream = torch.cuda.Stream() if parallel else None

    def schedule(activation, upstream, weight):
        input_gradient, weight_gradient = linear_backward(activation, upstream, weight, weight_stream)
        producer = torch.cuda.current_stream()
        update_stream.wait_stream(producer)
        if weight_stream is not None:
            update_stream.wait_stream(weight_stream)
        with torch.cuda.stream(update_stream):
            weight.grad = weight_gradient
            optimizer.step_param(weight, group)
            weight.grad = None
        weight_gradient.record_stream(update_stream)
        return input_gradient

    for layer in model.model.layers:
        for linear in (layer.mlp.gate_up_proj, layer.mlp.down_proj):
            if linear.bias is not None or id(linear.weight) not in managed:
                raise ValueError("Expected a bias-free FFN projection handled by the existing AdamW optimizer")
            linear._schedule_gradients = schedule
            linear.forward = MethodType(_linear_forward, linear)


def verify_gradients():
    rng = torch.Generator(device="cuda").manual_seed(63)
    weight_stream = torch.cuda.Stream()
    checks = []
    for outputs, inputs in ((17_920, 1_536), (1_536, 8_960)):
        activation = torch.randn((512, inputs), device="cuda", dtype=torch.bfloat16, generator=rng).requires_grad_()
        weight = torch.randn((outputs, inputs), device="cuda", dtype=torch.bfloat16, generator=rng).requires_grad_()
        upstream = torch.randn((512, outputs), device="cuda", dtype=torch.bfloat16, generator=rng)
        reference = torch.autograd.grad(F.linear(activation, weight), (activation, weight), upstream)
        for name, stream in (("serial", None), ("parallel", weight_stream)):
            with torch.no_grad():
                result = linear_backward(activation, upstream, weight, stream)
            torch.cuda.synchronize()
            exact = [torch.equal(expected, actual) for expected, actual in zip(reference, result, strict=True)]
            if not all(exact):
                raise AssertionError(f"{name}: input or weight gradient differs from native PyTorch at {(outputs, inputs)}")
            checks.append({"weight_shape": [outputs, inputs], "schedule": name, "bitwise_equal": exact})
    return checks
