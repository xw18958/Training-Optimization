"""Keep BF16 layer weights on the GPU between MegaTrain forward/backward passes."""

import torch
from infinity import CPUMasterModel


class CachedLayerWeightsModel(CPUMasterModel):
    """Single-GPU SFT engine with CPU gradient accumulation and optimizer states."""

    def __init__(self, hf_model, config):
        if config.world_size != 1:
            raise ValueError("Cached layer weights require one GPU")
        super().__init__(hf_model, config)
        self._allocate_cache()

    def _allocate_cache(self):
        self.layer_weight_cache = [
            torch.empty_like(layer, device=self.device) for layer in self.layer_pinned_flats
        ]
        ctx = self.gpu_contexts[0]
        ctx.weight_stream.wait_stream(torch.cuda.current_stream(self.device))
        self.cache_ready = torch.cuda.Event()
        self._refresh_cache()

    def _refresh_cache(self):
        ctx = self.gpu_contexts[0]
        with torch.cuda.stream(ctx.weight_stream):
            ctx.weight_stream.wait_event(ctx.param_sync_event)
            for gpu_weights, cpu_weights in zip(
                self.layer_weight_cache, self.layer_pinned_flats, strict=True
            ):
                gpu_weights.copy_(cpu_weights, non_blocking=True)
            self.cache_ready.record(ctx.weight_stream)

    def _sync_params_to_gpu(self):
        self.cache_ready.synchronize()
        super()._sync_params_to_gpu()
        self._refresh_cache()

    def _load_layer_to_buffer_async(self, layer_idx, buffer_idx, ctx):
        cached_weights = self.layer_weight_cache[layer_idx]
        with torch.cuda.stream(ctx.weight_stream):
            ctx.weight_stream.wait_event(ctx.buffer_free_events[buffer_idx])
            ctx.gpu_flat_buffers[buffer_idx][:cached_weights.numel()].copy_(cached_weights)
            ctx.weight_ready_events[buffer_idx].record(ctx.weight_stream)
            ctx.h2d_done_events[buffer_idx].record(ctx.weight_stream)

    def release_gpu_buffers(self):
        super().release_gpu_buffers()
        self.layer_weight_cache.clear()
        torch.cuda.empty_cache()

    def rebuild_gpu_buffers(self):
        was_released = getattr(self, "_gpu_released", False)
        super().rebuild_gpu_buffers()
        if was_released:
            self._allocate_cache()
