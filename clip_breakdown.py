"""Kernel-time breakdown of BiomedCLIP CUDA-Graph replays from clip_study.py chrome traces (3 replays each)."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CATS = [
    ("fused_dw_adam", r"_weight_gradient_adam"),
    ("flash_8bit_adam", r"flashoptim|_adam_step|adamw_8bit|quantized_adam|_flash_adam|step_kernel"),
    ("native_adamw", r"multi_tensor_apply|fused_adam|FusedAdam|_fused_adamw"),
    ("attention", r"flash|fmha|attention|softmax|Softmax"),
    ("gemm", r"gemm|cutlass|xmma|sm80_|sm89_|sm90_|ampere|cublas|Kernel2|s16816|s1688|_tn_|_nt_|_nn_"),
    ("layernorm", r"layer_norm|LayerNorm|layernorm"),
    ("gelu", r"gelu|Gelu|GELU"),
    ("reduce", r"reduce|Reduce"),
    ("elementwise_copy", r"elementwise|copy|Copy|fill|cat_|index|gather|scatter|embedding|Embedding"),
]


def category(name):
    for cat, pattern in CATS:
        if re.search(pattern, name):
            return cat
    return "other"


def analyse(path):
    events = json.loads(Path(path).read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and "dur" in e]
    kernels.sort(key=lambda e: e["ts"])
    by_cat, by_stream, names = defaultdict(float), defaultdict(float), defaultdict(float)
    for e in kernels:
        by_cat[category(e["name"])] += e["dur"]
        by_stream[str(e.get("args", {}).get("stream"))] += e["dur"]
        names[e["name"][:90]] += e["dur"]
    # wall = union of kernel intervals
    union, end = 0.0, -1.0
    for e in kernels:
        s, t = e["ts"], e["ts"] + e["dur"]
        if s > end:
            union += t - s
            end = t
        elif t > end:
            union += t - end
            end = t
    span = kernels[-1]["ts"] + kernels[-1]["dur"] - kernels[0]["ts"]
    n = 3
    return dict(
        kernels_per_replay=len(kernels) / n,
        kernel_sum_ms=sum(by_cat.values()) / n / 1000, busy_union_ms=union / n / 1000, span_ms=span / n / 1000,
        by_category_ms={k: round(v / n / 1000, 3) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        by_stream_ms={k: round(v / n / 1000, 3) for k, v in by_stream.items()},
        top_kernels_ms={k: round(v / n / 1000, 3) for k, v in sorted(names.items(), key=lambda kv: -kv[1])[:25]},
    )


if __name__ == "__main__":
    out = {Path(p).stem: analyse(p) for p in sys.argv[1:]}
    print(json.dumps(out, indent=1))
