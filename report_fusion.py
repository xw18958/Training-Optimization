"""Aggregate paired short runs, keeping timed training separate from warmup and validation."""
import json
from pathlib import Path
from statistics import mean

def read(name):
    return json.loads(Path(name).read_text())

def paired(name):
    data = read(name)
    rows = data["rows"]
    assert len({r["initial_weight_sample_sha256"] for r in rows}) == 1
    assert len({r["validation_loss_before"] for r in rows}) == 1
    assert all(r["updated_parameter_tensors"] == 198 for r in rows)
    assert all(len(r["losses"]) == data["warmup"] + data["timed"] for r in rows)
    output = {}
    for method in dict.fromkeys(r["ffn_backward_schedule"] for r in rows):
        group = [r for r in rows if r["ffn_backward_schedule"] == method]
        stats = {k: mean(r[k] for r in group) for k in
                 ("timed_s", "peak_gib", "train_loss", "validation_loss_after", "bw_ms")}
        stats["mean_step_ms"] = stats["timed_s"] * 1000 / data["timed"]
        stats["steps_per_second"] = data["timed"] / stats["timed_s"]
        stats["peak_gib_max"] = max(r["peak_gib"] for r in group)
        output[method] = dict(mean=stats, trials_s=[r["timed_s"] for r in group])
        for k,ref in [("vs_A_percent",output["current"]["mean"]),
                      ("vs_previous_percent",prev if method != "current" else stats)]:
            output[method][k] = {s: 100*(v/ref[s]-1) for s,v in stats.items()}
        prev = stats
    return output

if __name__ == "__main__":
    checks = read("fusion_checks.json")
    assert all(not any(row["mismatches"].values()) for row in checks)
    timed = paired("gate_trials.json")
    exact = read("gate_exact.json")["rows"]
    assert len(exact)==2
    identical = {k:exact[0][k]==exact[1][k] for k in
                 ("losses","validation_batch_losses_after","full_final_weight_sha256")}
    assert all(r["full_final_weight_sha256"] for r in exact)
    diagnostic = read("linear_cost.json")
    goal = timed["current"]["mean"]["mean_step_ms"]/1.5
    report = dict(timed=timed, deterministic=paired("gate_exact.json"),identical=identical,
                  target_ms=goal, target_linear_tflops=diagnostic["flops"]/goal/1e9,
                  linear_only_ms=diagnostic["avg_ms"])
    Path("short_training_report.json").write_text(json.dumps(report,indent=2))
    for k,v in timed.items():
        print(k,v["mean"],v["vs_A_percent"],v["vs_previous_percent"]["steps_per_second"],v["trials_s"])
    print(identical, goal, report["target_linear_tflops"], report["linear_only_ms"])
    print([r["full_final_weight_sha256"] for r in exact])
