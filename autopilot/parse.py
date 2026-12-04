"""Deterministic parsers for training logs and the repo's experiment tables."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path


_LOSS_LINE = re.compile(
    r"epoch\s+(\d+)\s+loss\s+(\S+)\s+accuracy\s+(\S+)\s+val_mse\s+(\S+)",
    re.IGNORECASE,
)
_TRAIN_LINE = re.compile(
    r"train MSE=(\S+);\s*val MSE=(\S+),\s*MAE=(\S+)",
    re.IGNORECASE,
)
_OOM = re.compile(r"out of memory|CUDA OOM|显存", re.IGNORECASE)


def finite_float(token: str):
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def parse_training_log(text: str) -> dict:
    losses, accuracies, val_mses = [], [], []
    for match in _LOSS_LINE.finditer(text):
        losses.append(finite_float(match.group(2)))
        accuracies.append(finite_float(match.group(3)))
        val_mses.append(finite_float(match.group(4)))
    if not val_mses:
        for match in _TRAIN_LINE.finditer(text):
            losses.append(finite_float(match.group(1)))
            accuracies.append(None)
            val_mses.append(finite_float(match.group(2)))
    accuracy_known = any(value is not None for value in accuracies)
    return {
        "train_loss_curve": losses,
        "accuracy_curve": accuracies,
        "val_mse_curve": val_mses,
        "train_loss": losses[-1] if losses else None,
        "accuracy": accuracies[-1] if accuracy_known else None,
        "val_mse": val_mses[-1] if val_mses else None,
        "early_stop_line": "Early stopping" in text,
        "oom": bool(_OOM.search(text)),
        "nan_token": bool(re.search(r"\bnan\b", text, re.IGNORECASE)),
    }


def parse_gpu_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"samples": 0, "judgment": "unknown", "gpu_util_pct": None, "memory_ratio": None}
    utils, ratios, temps = [], [], []
    for row in rows:
        util = _first_float(row, "gpu_util_pct", "gpu_util")
        used = _first_float(row, "memory_used_mib", "memory_used")
        total = _first_float(row, "memory_total_mib", "memory_total")
        temp = _first_float(row, "temperature_c", "temperature")
        if util is not None:
            utils.append(util)
        if used is not None and total not in (None, 0):
            ratios.append(used / total)
        if temp is not None:
            temps.append(temp)
    util_mean = sum(utils) / len(utils) if utils else None
    mem_mean = sum(ratios) / len(ratios) if ratios else None
    if mem_mean is not None and mem_mean >= 0.90:
        judgment = "memory"
    elif util_mean is not None and util_mean < 40:
        judgment = "data"
    elif util_mean is None and mem_mean is None:
        judgment = "unknown"
    else:
        judgment = "compute"
    return {
        "samples": len(rows),
        "judgment": judgment,
        "gpu_util_pct": util_mean,
        "memory_ratio": mem_mean,
        "temperature_c": (sum(temps) / len(temps)) if temps else None,
    }


def load_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_conv_benchmark(rows: list[dict]) -> dict:
    grouped: dict[str, list[float]] = {}
    errors: dict[str, list[float]] = {}
    for row in rows:
        backend = row.get("backend") or ""
        latency = finite_float(row.get("mean_ms", ""))
        error = finite_float(row.get("max_abs_error", ""))
        if not backend or latency is None:
            continue
        grouped.setdefault(backend, []).append(latency)
        if error is not None:
            errors.setdefault(backend, []).append(error)
    summary = []
    for backend, samples in grouped.items():
        err_samples = errors.get(backend, [])
        summary.append({
            "backend": backend,
            "mean_ms": sum(samples) / len(samples),
            "max_abs_error": max(err_samples) if err_samples else None,
            "n": len(samples),
        })
    summary.sort(key=lambda item: item["mean_ms"])
    return {"implementations": summary, "fastest": summary[0]["backend"] if summary else None}


def parse_ps_curve(rows: list[dict]) -> dict:
    by_epoch: dict[int, list[dict]] = {}
    for row in rows:
        epoch = finite_float(row.get("epoch", ""))
        if epoch is None:
            continue
        by_epoch.setdefault(int(epoch), []).append(row)
    curve = []
    for epoch in sorted(by_epoch):
        group = by_epoch[epoch]
        curve.append({
            "epoch": epoch,
            "accuracy": _mean(group, "accuracy"),
            "compute_ms": _mean(group, "compute_ms"),
            "communication_ms": _mean(group, "communication_ms"),
        })
    return {"curve": curve}


def parse_benchmark_table(rows: list[dict]) -> dict:
    parsed = []
    for row in rows:
        parsed.append({
            "configuration": row.get("configuration", ""),
            "speedup_vs_single": finite_float(row.get("speedup_vs_single", "")),
            "accuracy": finite_float(row.get("last_epoch_threshold_accuracy", "")),
            "epoch_seconds": finite_float(row.get("mean_epoch_total_seconds", "")),
        })
    baseline = next((row for row in parsed if row["speedup_vs_single"] == 1.0), None)
    return {"rows": parsed, "baseline": baseline}


def _first_float(row: dict, *names: str):
    for name in names:
        if name in row and row[name] not in ("", None):
            value = finite_float(str(row[name]))
            if value is not None:
                return value
    return None


def _mean(rows: list[dict], column: str):
    values = [finite_float(str(row.get(column, ""))) for row in rows]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)
