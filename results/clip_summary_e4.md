## Cumulative ladder (2 rounds, 30 timed steps, batch 8, 256 held-out pairs)

| Config | 30-step total (ms) | ms/step | vs A | vs previous row | Peak memory (round 0, GiB) | Train loss | Held-out loss | Held-out change vs A | I→T R@1 / R@5 | T→I R@1 / R@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| A+…+F (+fused FFN dW+AdamW) | 518.5 | 17.28 | +0.0% | +0.0% | 1.84 | 0.3135 | 1.4538 | +0.00% | 0.570 / 0.906 | 0.590 / 0.910 |
| A+…+G (+main-stream priority) | 515.2 | 17.17 | +0.6% | +0.6% | 1.91 | 0.3135 | 1.4538 | +0.00% | 0.570 / 0.906 | 0.590 / 0.910 |
| A+…+H (+FP8 linears, AdamW-fused FP8 weight copy) | 416.0 | 13.86 | +24.7% | +23.9% | 2.53 | 0.3171 | 1.4590 | +0.35% | 0.562 / 0.906 | 0.590 / 0.918 |
| int8_fused_prio_fp8e4_graph | 414.0 | 13.80 | +25.2% | +0.4% | 2.59 | 0.3200 | 1.4514 | -0.16% | 0.562 / 0.914 | 0.590 / 0.914 |
