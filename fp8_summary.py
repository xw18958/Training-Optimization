"""Build the FP8 study tables (Markdown, English labels) and a summary JSON from the raw run files.

Every percentage compares rows from the same round (paired); values are means over rounds.
Usage: fp8_summary.py --study results/fp8_cumulative.json [--confirm results/fp8_confirm_seed*.json]
                      [--breakdown results/fp8_kernel_breakdown.json] --out results/fp8_summary
"""
import argparse
import json
import statistics
from pathlib import Path

LADDER = ["A", "B", "C", "D", "E", "F", "G", "H"]
LABEL = {"A": "A (BF16 baseline)", "B": "A+B (FFN forward FP8)", "C": "A+B+C (+FFN dX FP8)",
         "D": "A+…+D (+FFN dW FP8 fused into AdamW)", "E": "A+…+E (+weight cache / delayed scaling / fused quantization)",
         "F": "A+…+F (+attention projections FP8)", "G": "A+…+G (+LM head FP8)", "H": "A+…+H (+autotuning)"}
SIDE = {"C4": ("C", "C with E4M3 gradients (instead of E5M2)"),
        "E1post": ("D", "D + weight cache (separate quantization after AdamW)"),
        "E1": ("D", "D + weight cache (written inside the AdamW kernel)"),
        "E2": ("E1", "E1 + delayed scaling (16-step history, 2x/8x margin)"),
        "E3row": ("E", "E with row-major cache only (all dX in Triton)"),
        "E3norm": ("E", "E + fused RMSNorm + quantization")}
TARGET_MS = 29.51


def pct(new, old):
    return 100.0 * (new / old - 1.0)


def speedup(new_ms, old_ms):
    return 100.0 * (old_ms / new_ms - 1.0)


def load(path):
    d = json.loads(Path(path).read_text())
    by = {}
    for r in d["rows"]:
        by.setdefault(r["mode"], {})[r["trial"]] = r
    return d, by


def mean_over(by, mode, key):
    return statistics.mean(r[key] for r in by[mode].values())


def paired(by, mode, ref, fn):
    trials = sorted(set(by[mode]) & set(by[ref]))
    return statistics.mean(fn(by[mode][t], by[ref][t]) for t in trials)


def row_stats(by, mode, prev):
    ms = mean_over(by, mode, "mean_step_ms")
    return dict(
        mode=mode, rounds=len(by[mode]), total_20_steps_s=mean_over(by, mode, "timed_s"), ms_per_step=ms,
        ms_per_step_by_round=[round(by[mode][t]["mean_step_ms"], 3) for t in sorted(by[mode])],
        speedup_vs_A_pct=paired(by, mode, "A", lambda a, b: speedup(a["mean_step_ms"], b["mean_step_ms"])),
        speedup_vs_prev_pct=paired(by, mode, prev, lambda a, b: speedup(a["mean_step_ms"], b["mean_step_ms"]))
        if prev else 0.0,
        peak_gib=mean_over(by, mode, "peak_gib"),
        memory_change_vs_A_pct=paired(by, mode, "A", lambda a, b: pct(a["peak_gib"], b["peak_gib"])),
        train_loss=mean_over(by, mode, "train_loss"),
        val_loss=mean_over(by, mode, "validation_loss_after"),
        val_change_vs_A_pct=paired(by, mode, "A", lambda a, b: pct(a["validation_loss_after"],
                                                                    b["validation_loss_after"])),
        forward_loss_ms=statistics.mean(r["median_phase_ms"]["forward_loss"] for r in by[mode].values()),
        backward_update_ms=statistics.mean(r["median_phase_ms"]["backward_with_gradient_release"]
                                           + r["median_phase_ms"]["optimizer_after_backward"]
                                           for r in by[mode].values()),
        saturated=[(r.get("fp8_stats") or {}).get("saturated_elements") for r in by[mode].values()],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", required=True)
    p.add_argument("--confirm", nargs="*", default=[])
    p.add_argument("--breakdown")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    meta, by = load(a.study)
    rows, prev = [], None
    for m in LADDER:
        if m in by:
            rows.append(row_stats(by, m, prev))
            prev = m
    side = [dict(row_stats(by, m, ref), compared_with=ref, description=desc)
            for m, (ref, desc) in SIDE.items() if m in by and ref in by]
    brk = json.loads(Path(a.breakdown).read_text()) if a.breakdown else {}
    confirm = []
    for path in a.confirm:
        d, cb = load(path)
        best = [m for m in cb if m != "A"][0]
        x, y = cb["A"][0], cb[best][0]
        confirm.append(dict(seed=d["train_seed"], mode=best, a_ms=x["mean_step_ms"], best_ms=y["mean_step_ms"],
                            speedup_pct=speedup(y["mean_step_ms"], x["mean_step_ms"]),
                            a_val=x["validation_loss_after"], best_val=y["validation_loss_after"],
                            val_change_pct=pct(y["validation_loss_after"], x["validation_loss_after"]),
                            a_train=x["train_loss"], best_train=y["train_loss"], val_batches=d["workload"].get(
                                "validation_count", 32) if isinstance(d.get("workload"), dict) else 32))
    L = []
    w = L.append
    w("## Main table: cumulative ablation (paired with A in the same round, mean of 2 rounds; 20 timed steps after 3 warm-up steps)\n")
    w("| Config | 20-step total (s) | ms/step | Speed-up vs A | vs previous row | Peak memory (GiB) | Memory vs A | Train loss | Val loss | Val loss change |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {LABEL[r['mode']]} | {r['total_20_steps_s']:.3f} | {r['ms_per_step']:.2f} | "
          f"{r['speedup_vs_A_pct']:+.1f}% | {r['speedup_vs_prev_pct']:+.1f}% | {r['peak_gib']:.2f} | "
          f"{r['memory_change_vs_A_pct']:+.1f}% | {r['train_loss']:.4f} | {r['val_loss']:.5f} | "
          f"{r['val_change_vs_A_pct']:+.3f}% |")
    w("\n## Phase times (CUDA events inside the graph, median)\n")
    w("| Config | Forward+loss (ms) | Backward+update (ms) | FP8 conversion overhead (ms, profiler) | Saturated elements (per round) |")
    w("|---|---|---|---|---|")
    for r in rows:
        conv = brk.get(r["mode"], {}).get("fp8_conversion_overhead_ms")
        w(f"| {r['mode']} | {r['forward_loss_ms']:.2f} | {r['backward_update_ms']:.2f} | "
          f"{'—' if conv is None else f'{conv:.2f}'} | {r['saturated']} |")
    if side:
        w("\n## Side experiments (paired with the reference in brackets, same round)\n")
        w("| Experiment | Description | ms/step | vs reference | Peak memory (GiB) | Train loss | Val loss | Val loss change vs A |")
        w("|---|---|---|---|---|---|---|---|")
        for r in side:
            w(f"| {r['mode']} (vs {r['compared_with']}) | {r['description']} | {r['ms_per_step']:.2f} | "
              f"{r['speedup_vs_prev_pct']:+.1f}% | {r['peak_gib']:.2f} | {r['train_loss']:.4f} | "
              f"{r['val_loss']:.5f} | {r['val_change_vs_A_pct']:+.3f}% |")
    if confirm:
        w("\n## Confirmation: other training orders (seeds) + 32 other validation batches, paired with A of the same seed\n")
        w("| Seed | A ms/step | Best ms/step | Speed-up | A val loss | Best val loss | Val loss change |")
        w("|---|---|---|---|---|---|---|")
        for c in confirm:
            w(f"| {c['seed']} | {c['a_ms']:.2f} | {c['best_ms']:.2f} | {c['speedup_pct']:+.1f}% | {c['a_val']:.5f} | "
              f"{c['best_val']:.5f} | {c['val_change_pct']:+.3f}% |")
    if brk:
        w("\n## GPU kernel time breakdown (one CUDA Graph replay, ms; kernel times of both streams are added, so the total can exceed wall time)\n")
        cats = sorted({k for v in brk.values() for k in v["ms"]})
        w("| Config | " + " | ".join(cats) + " | Total |")
        w("|---" * (len(cats) + 2) + "|")
        for m in [x for x in LADDER if x in brk]:
            w(f"| {m} | " + " | ".join(f"{brk[m]['ms'].get(k, 0):.2f}" for k in cats) + f" | {brk[m]['total_ms']:.2f} |")
    best = min(rows, key=lambda r: r["ms_per_step"])
    verdict = dict(best_mode=best["mode"], best_ms=best["ms_per_step"], target_ms=TARGET_MS,
                   speed_target_met=best["ms_per_step"] <= TARGET_MS, val_change_pct=best["val_change_vs_A_pct"],
                   quality_target_met=best["val_change_vs_A_pct"] <= 0.1)
    w(f"\n**Targets**: fastest config {best['mode']} = {best['ms_per_step']:.2f} ms/step (target <= {TARGET_MS} ms): "
      f"speed {'met' if verdict['speed_target_met'] else 'not met'}; val loss change {best['val_change_vs_A_pct']:+.3f}%"
      f" (limit +0.1%): quality {'met' if verdict['quality_target_met'] else 'not met'}.")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    Path(a.out + ".json").write_text(json.dumps(dict(ladder=rows, side=side, confirm=confirm, breakdown=brk,
                                                     verdict=verdict, study_meta={k: meta[k] for k in (
                                                         "gpu", "warmup", "timed", "mode_order", "lr", "betas",
                                                         "eps", "train_seed", "command") if k in meta}),
                                                indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
