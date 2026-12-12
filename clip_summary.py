"""Markdown tables for the BiomedCLIP speed study (clip_study.py rounds + clip_training.py 1000-step check).

  python clip_summary.py --study results/clip_formal.json --long results/clip_1000_fp8.json --out results/clip_summary
"""

import argparse
import json
import statistics
from pathlib import Path

LABEL = {
    "native": "A (native PyTorch)", "native_graph": "A+B (+CUDA Graph)", "int8_deferred_graph": "A+…+C (+8-bit AdamW)",
    "int8_release_graph": "A+…+D (+gradient release)", "int8_graph": "A+…+E (+separate update stream)",
    "int8_fused_graph": "A+…+F (+fused FFN dW+AdamW)", "int8_fused_prio_graph": "A+…+G (+main-stream priority)",
    "int8_fused_prio_fp8_graph": "A+…+H (+FP8 linears, AdamW-fused FP8 weight copy)",
    "int8_fused_prio_fp8_tuned_graph": "A+…+I (+autotuned FP8 dW+AdamW)",
}


def pct(new, old):
    return 100 * (old / new - 1)


def study_table(d):
    rows = d["rows"]
    modes = d["mode_order"]
    by = {m: [r for r in rows if r["mode"] == m] for m in modes}
    ms = {m: statistics.mean(r["median_step_ms"] for r in rs) for m, rs in by.items()}
    a = modes[0]
    ha = statistics.mean(r["heldout"]["contrastive_loss"] for r in by[a])
    out = ["| Config | 30-step total (ms) | ms/step | vs A | vs previous row | Peak memory (round 0, GiB) | "
           "Train loss | Held-out loss | Held-out change vs A | I→T R@1 / R@5 | T→I R@1 / R@5 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    prev = None
    table = []
    for m in modes:
        rs = by[m]
        h = {k: statistics.mean(r["heldout"][k] for r in rs) for k in rs[0]["heldout"]}
        total = statistics.mean(r["timed_total_ms"] for r in rs)
        peak = [r for r in rs if r["trial"] == 0][0]["peak_allocated_gib"]
        train = statistics.mean(r["train_loss"] for r in rs)
        row = dict(mode=m, ms=ms[m], per_round=[r["median_step_ms"] for r in rs], vs_a=pct(ms[m], ms[a]),
                   vs_prev=pct(ms[m], ms[prev]) if prev else 0.0, peak_gib=peak, train_loss=train, heldout=h,
                   heldout_change_vs_a=100 * (h["contrastive_loss"] / ha - 1),
                   fp8=[r.get("fp8_stats") for r in rs])
        table.append(row)
        out.append(f"| {LABEL.get(m, m)} | {total:.1f} | {ms[m]:.2f} | {row['vs_a']:+.1f}% | {row['vs_prev']:+.1f}% | "
                   f"{peak:.2f} | {train:.4f} | {h['contrastive_loss']:.4f} | {row['heldout_change_vs_a']:+.2f}% | "
                   f"{h['image_to_text_r1']:.3f} / {h['image_to_text_r5']:.3f} | "
                   f"{h['text_to_image_r1']:.3f} / {h['text_to_image_r5']:.3f} |")
        prev = m
    return "\n".join(out), table


def long_table(d):
    res = d["results"]
    a = res["native"]
    out = ["| Config | ms/step (median) | vs A | Final 100-step train loss | Held-out loss (256 pairs) | Change vs A | "
           "I→T R@1 / R@5 | T→I R@1 / R@5 |", "|---|---|---|---|---|---|---|---|"]
    table = []
    for m, r in res.items():
        h = r["heldout"]
        ch = 100 * (h["contrastive_loss"] / a["heldout"]["contrastive_loss"] - 1)
        table.append(dict(mode=m, ms=r["median_step_ms"], heldout=h, change_vs_a=ch,
                          final_100=r["final_100_step_mean_loss"], curve=r.get("heldout_curve")))
        out.append(f"| {LABEL.get(m, m)} | {r['median_step_ms']:.2f} | {pct(r['median_step_ms'], a['median_step_ms']):+.1f}% "
                   f"| {r['final_100_step_mean_loss']:.4f} | {h['contrastive_loss']:.4f} | {ch:+.2f}% | "
                   f"{h['image_to_text_r1']:.3f} / {h['image_to_text_r5']:.3f} | "
                   f"{h['text_to_image_r1']:.3f} / {h['text_to_image_r5']:.3f} |")
    return "\n".join(out), table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path)
    p.add_argument("--long", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    md, js = [], {}
    if a.study:
        d = json.loads(a.study.read_text())
        t, js["study"] = study_table(d)
        md += [f"## Cumulative ladder ({d['rounds']} rounds, {d['timed_steps']} timed steps, batch {d['batch_size']}, "
               f"{d['heldout_pairs']} held-out pairs)", "", t, ""]
    if a.long:
        text = a.long.read_text()
        d = json.loads(text[text.index("{"):])
        t, js["long"] = long_table(d)
        md += [f"## {d['timed_steps'] + d['warmup_steps']}-step quality check ({d['heldout_pairs']} held-out pairs)",
               "", t, ""]
    a.out.with_suffix(".md").write_text("\n".join(md))
    a.out.with_suffix(".json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
