#!/usr/bin/env python3
"""Summarize paired FP8 training trials.

The report only compares a candidate with an A row from the same trial.  This
keeps an incomplete trailing ablation from changing the baseline used for the
other rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any


HISTORICAL_BASELINE_MS = 47.37
TARGET_STEP_MS = 29.51
TARGET_SPEEDUP_PCT = 50.0
LOSS_LIMIT_PCT = 0.1

REQUIRED_FIELDS = (
    "mode",
    "trial",
    "timed_step_seconds",
    "losses",
    "updated_parameter_tensors",
    "initial_weight_sample_sha256",
)


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric, got {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _mode(row: dict[str, Any], index: int) -> str:
    # New FP8 runners write mode explicitly.  The fallbacks make the reporter
    # useful with older ablation JSON without changing the training runner.
    for key in ("mode", "ablation", "method", "name", "ffn_backward_schedule"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise ValueError(f"row {index} has no mode")


def _load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads(path.read_text())
    if isinstance(raw, list):
        metadata: dict[str, Any] = {}
        rows = raw
    elif isinstance(raw, dict):
        metadata = raw
        rows = raw.get("rows")
        if not isinstance(rows, list):
            # A partial-results file may contain one result object per line,
            # but the normal reporter input is an object with ``rows``.
            rows = raw.get("results")
        if not isinstance(rows, list):
            raise ValueError(f"{path} has no list-valued rows field")
    else:
        raise ValueError(f"{path} must contain a JSON object or list")
    if not rows:
        raise ValueError(f"{path} contains no rows")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} contains a non-object row")
    return metadata, rows


def _validate_rows(metadata: dict[str, Any], rows: list[dict[str, Any]], source: Path) -> list[dict[str, Any]]:
    expected_timed = metadata.get("timed", metadata.get("timed_steps"))
    expected_total = None
    if expected_timed is not None:
        expected_timed = int(expected_timed)
        if expected_timed <= 0:
            raise ValueError(f"{source} has invalid timed step count {expected_timed}")
        expected_total = expected_timed + int(metadata.get("warmup", 0))

    seen: set[tuple[str, int]] = set()
    clean: list[dict[str, Any]] = []
    for index, original in enumerate(rows):
        row = dict(original)
        row["mode"] = _mode(row, index)
        try:
            trial = int(row["trial"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{source} row {index} has invalid trial") from error
        row["trial"] = trial
        key = (row["mode"], trial)
        if key in seen:
            raise ValueError(f"{source} contains duplicate {row['mode']} trial {trial}")
        seen.add(key)

        steps = row.get("timed_step_seconds")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"{source} row {index} has no timed_step_seconds")
        row["timed_step_seconds"] = [_finite(value, "timed_step_seconds") for value in steps]
        if expected_timed is not None and len(steps) != expected_timed:
            raise ValueError(
                f"{source} row {index} has {len(steps)} timed steps, expected {expected_timed}"
            )
        losses = row.get("losses")
        if not isinstance(losses, list) or not losses:
            raise ValueError(f"{source} row {index} has no losses")
        row["losses"] = [_finite(value, "losses") for value in losses]
        if expected_total is not None and len(losses) != expected_total:
            raise ValueError(
                f"{source} row {index} has {len(losses)} losses, expected {expected_total}"
            )

        try:
            updated = int(row["updated_parameter_tensors"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{source} row {index} has invalid updated_parameter_tensors") from error
        if updated <= 0:
            raise ValueError(f"{source} row {index} updates no parameters")
        row["updated_parameter_tensors"] = updated
        digest = row.get("initial_weight_sample_sha256")
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"{source} row {index} has no initial weight digest")

        timed_s = row.get("timed_s")
        row["timed_s"] = (
            _finite(timed_s, "timed_s")
            if timed_s is not None
            else sum(row["timed_step_seconds"])
        )
        peak = row.get("peak_gib")
        if peak is None and row.get("peak_allocated_mib") is not None:
            peak = _finite(row["peak_allocated_mib"], "peak_allocated_mib") / 1024.0
        row["peak_gib"] = _finite(peak, "peak_gib")
        if row.get("train_loss") is None:
            row["train_loss"] = fmean(row["losses"][-len(row["timed_step_seconds"]):])
        else:
            row["train_loss"] = _finite(row["train_loss"], "train_loss")
        validation = row.get("validation_loss_after")
        if validation is None:
            curve = row.get("validation_curve")
            if isinstance(curve, list) and curve and isinstance(curve[-1], dict):
                validation = curve[-1].get("mean_loss")
        row["validation_loss_after"] = _finite(validation, "validation_loss_after")
        clean.append(row)
    return clean


def _mode_order(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> list[str]:
    declared = metadata.get("mode_order")
    if isinstance(declared, list):
        known = {row["mode"] for row in rows}
        result = [str(mode) for mode in declared if str(mode) in known]
        result.extend(mode for mode in dict.fromkeys(row["mode"] for row in rows) if mode not in result)
        return result
    first = list(dict.fromkeys(row["mode"] for row in rows))

    def key(mode: str) -> tuple[int, int]:
        if len(mode) == 1 and "A" <= mode <= "Z":
            return (0, ord(mode))
        if mode and mode[0] in "ABCDEFGH" and mode[1:].startswith("+"):
            return (1, mode.count("+") * 100 + ord(mode[0]))
        return (2, first.index(mode))

    return sorted(first, key=key)


def _mean_row(rows: list[dict[str, Any]]) -> dict[str, float]:
    steps = [len(row["timed_step_seconds"]) for row in rows]
    return {
        "timed_s": fmean(row["timed_s"] for row in rows),
        "timed_steps": fmean(steps),
        "mean_step_ms": fmean(1000.0 * row["timed_s"] / len(row["timed_step_seconds"]) for row in rows),
        "peak_gib": fmean(row["peak_gib"] for row in rows),
        "train_loss": fmean(row["train_loss"] for row in rows),
        "validation_loss": fmean(row["validation_loss_after"] for row in rows),
        "updated_parameter_tensors": fmean(row["updated_parameter_tensors"] for row in rows),
    }


def _pct(value: float, reference: float) -> float:
    if reference == 0:
        return 0.0 if value == 0 else math.inf
    return 100.0 * (value / reference - 1.0)


def _paired_study(metadata: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(row["mode"], {})[row["trial"]] = row
    if "A" not in by_mode:
        raise ValueError("study needs at least one A baseline row")
    baseline = by_mode["A"]
    modes = _mode_order(rows, metadata)
    if "A" in modes:
        modes.remove("A")
    modes.insert(0, "A")
    output: dict[str, Any] = {}
    previous: dict[str, Any] | None = None
    for mode in modes:
        candidates = list(by_mode.get(mode, {}).values())
        if mode == "A":
            pairs = [(trial, row, row) for trial, row in baseline.items()]
        else:
            pairs = [
                (trial, baseline[trial], row)
                for trial, row in by_mode.get(mode, {}).items()
                if trial in baseline
            ]
        if not pairs:
            continue
        for trial, base, candidate in pairs:
            if base["initial_weight_sample_sha256"] != candidate["initial_weight_sample_sha256"]:
                raise ValueError(f"{mode} trial {trial} does not share A's initial weight digest")
            if base["updated_parameter_tensors"] != candidate["updated_parameter_tensors"]:
                raise ValueError(f"{mode} trial {trial} updates a different number of parameter tensors")
        candidate_metrics = _mean_row([candidate for _, _, candidate in pairs])
        baseline_metrics = _mean_row([base for _, base, _ in pairs])
        reference = baseline_metrics
        speedup = _pct(reference["mean_step_ms"], candidate_metrics["mean_step_ms"])
        # ``speedup`` above is the usual positive-is-faster convention.
        speedup = 100.0 * (reference["mean_step_ms"] / candidate_metrics["mean_step_ms"] - 1.0)
        val_delta = _pct(candidate_metrics["validation_loss"], reference["validation_loss"])
        memory_saving = 100.0 * (1.0 - candidate_metrics["peak_gib"] / reference["peak_gib"])
        row = {
            "mode": mode,
            "paired_trials": [trial for trial, _, _ in pairs],
            "trial_count": len(pairs),
            "metrics": candidate_metrics,
            "paired_A_metrics": reference,
            "speedup_vs_A_pct": speedup,
            "speedup_vs_historical_47_37_pct": 100.0 * (HISTORICAL_BASELINE_MS / candidate_metrics["mean_step_ms"] - 1.0),
            "speedup_vs_previous_pct": None,
            "previous_mode": None,
            "memory_saving_vs_A_pct": memory_saving,
            "validation_loss_delta_vs_A_pct": val_delta,
            "quality_pass": val_delta <= LOSS_LIMIT_PCT,
            "speed_pass": speedup >= TARGET_SPEEDUP_PCT,
            "absolute_time_pass": candidate_metrics["mean_step_ms"] <= TARGET_STEP_MS,
            "target_pass": (
                val_delta <= LOSS_LIMIT_PCT
                and speedup >= TARGET_SPEEDUP_PCT
                and candidate_metrics["mean_step_ms"] <= TARGET_STEP_MS
            ),
        }
        if previous is not None:
            row["previous_mode"] = previous["mode"]
            row["speedup_vs_previous_pct"] = 100.0 * (
                previous["metrics"]["mean_step_ms"] / candidate_metrics["mean_step_ms"] - 1.0
            )
        output[mode] = row
        previous = row
    return output


def _confirm_report(metadata: dict[str, Any], rows: list[dict[str, Any]], study: dict[str, Any] | None) -> dict[str, Any]:
    by_mode: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(row["mode"], {})[row["trial"]] = row
    baseline = by_mode.get("A")
    baseline_source = "confirm A rows"
    if baseline is None and study and "A" in study:
        baseline_source = "study A fallback"
    result: dict[str, Any] = {
        "baseline_source": baseline_source,
        "expected_trial_count": 3,
        "methods": {},
    }
    for mode in _mode_order(rows, metadata):
        if mode == "A":
            continue
        candidates = by_mode[mode]
        if baseline is not None:
            trial_ids = sorted(set(candidates) & set(baseline))
            pairs = [(trial, baseline[trial], candidates[trial]) for trial in trial_ids]
            for trial, base, candidate in pairs:
                if base["initial_weight_sample_sha256"] != candidate["initial_weight_sample_sha256"]:
                    raise ValueError(f"confirm {mode} trial {trial} does not share A's initial weight digest")
            base_metrics = _mean_row([base for _, base, _ in pairs]) if pairs else None
        else:
            trial_ids = sorted(candidates)
            pairs = [(trial, None, candidates[trial]) for trial in trial_ids]
            base_metrics = study["A"]["paired_A_metrics"] if study and "A" in study else None
        if not pairs:
            continue
        metrics = _mean_row([candidate for _, _, candidate in pairs])
        delta = _pct(metrics["validation_loss"], base_metrics["validation_loss"]) if base_metrics else None
        result["methods"][mode] = {
            "trial_count": len(pairs),
            "trials": trial_ids,
            "three_trials_complete": len(pairs) == 3,
            "metrics": metrics,
            "baseline_metrics": base_metrics,
            "validation_loss_delta_pct": delta,
            "quality_pass": bool(delta is not None and delta <= LOSS_LIMIT_PCT),
        }
    result["all_three_trials_pass"] = bool(result["methods"]) and all(
        row["three_trials_complete"] and row["quality_pass"] for row in result["methods"].values()
    )
    return result


def _print_table(study: dict[str, Any]) -> None:
    print("mode  trials  total_s  ms/step  vs_A_speed  prev_speed  peak_GiB  mem_save  train_loss  val_loss  val_delta  pass")
    for mode, row in study.items():
        metrics = row["metrics"]
        print(
            f"{mode:<5} {row['trial_count']:>6} {metrics['timed_s']:>8.4f} "
            f"{metrics['mean_step_ms']:>8.3f} {row['speedup_vs_A_pct']:>10.2f}% "
            f"{(row['speedup_vs_previous_pct'] if row['speedup_vs_previous_pct'] is not None else 0.0):>10.2f}% "
            f"{metrics['peak_gib']:>9.3f} {row['memory_saving_vs_A_pct']:>8.2f}% "
            f"{metrics['train_loss']:>10.6f} {metrics['validation_loss']:>9.6f} "
            f"{row['validation_loss_delta_vs_A_pct']:>8.3f}% {str(row['target_pass']):>5}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    study_metadata, study_rows_raw = _load(args.study)
    study_rows = _validate_rows(study_metadata, study_rows_raw, args.study)
    study = _paired_study(study_metadata, study_rows)
    report: dict[str, Any] = {
        "config": {
            "historical_baseline_ms": HISTORICAL_BASELINE_MS,
            "target_step_ms": TARGET_STEP_MS,
            "target_speedup_pct": TARGET_SPEEDUP_PCT,
            "loss_limit_pct": LOSS_LIMIT_PCT,
        },
        "study_source": str(args.study),
        "study_row_count": len(study_rows),
        "study": study,
    }
    if args.confirm is not None:
        confirm_metadata, confirm_rows_raw = _load(args.confirm)
        confirm_rows = _validate_rows(confirm_metadata, confirm_rows_raw, args.confirm)
        report["confirm_source"] = str(args.confirm)
        report["confirm_row_count"] = len(confirm_rows)
        report["confirm"] = _confirm_report(confirm_metadata, confirm_rows, study)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _print_table(study)
    if "confirm" in report:
        print("confirm_all_three_trials_pass:", report["confirm"]["all_three_trials_pass"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
