"""Shared-store schema for the AutoPilot serial loop.

Field names are English. Nested values hold configs, metrics, and conclusions.
"""
from __future__ import annotations

import json
from typing import Iterable, Mapping


LR_VALUES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
BATCH_SIZES = (4, 8, 16, 32)
GEMM_BACKENDS = ("cupy", "naive", "tiled16", "shared16", "tiled32")
PATIENCE_VALUES = (0, 2, 3, 5)

# 6 x 4 x 5 x 4, the four-dimensional grid from the lecture.
SEARCH_AXES = (
    ("lr", LR_VALUES),
    ("batch_size", BATCH_SIZES),
    ("gemm_backend", GEMM_BACKENDS),
    ("patience", PATIENCE_VALUES),
)

IRREVERSIBLE = {
    "delete_data": "删除数据",
    "delete_checkpoint": "删除检查点",
    "change_quota": "调整配额或占用他人卡",
    "change_metric": "修改评测口径或目标指标",
    "change_split": "修改数据划分或动测试集",
}


def config_key(config: Mapping) -> str:
    payload = {key: config[key] for key in sorted(config)}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def grid_configs() -> list[dict]:
    configs = [{}]
    for name, values in SEARCH_AXES:
        configs = [{**cfg, name: value} for cfg in configs for value in values]
    return configs


def new_store(
    *,
    strategy: str = "random",
    budget_trials: int = 6,
    seed: int = 0,
    epochs_per_trial: int = 2,
    target: float = 0.08,
    candidates: Iterable[Mapping] | None = None,
    mode: str = "simulate",
    eval_split: str = "temporal_gap20",
    metric: str = "val_mse",
) -> dict:
    if candidates is None:
        from autopilot.search import build_candidates

        items = build_candidates(strategy, seed)
    else:
        items = [{"config": dict(item["config"]), "source": item.get("source", strategy)} for item in candidates]
    return {
        "goal": {
            "metric": metric,
            "direction": "min",
            "target": target,
            "budget_trials": budget_trials,
            "epochs_per_trial": epochs_per_trial,
            "eval_split": eval_split,
            "seed": seed,
            "strategy": strategy,
            "mode": mode,
            "constraints": {
                "deny": [],
                "metric_tol": 1e-6,
            },
        },
        "candidates": items,
        "current": None,
        "history": [],
        "gpu_metrics": {},
        "checkpoint": None,
        "conclusions": [],
        "excluded": [],
        "excluded_keys": [],
        "seen": [],
        "events": [],
        "pending_confirmations": [],
        "applied_changes": [],
        "decision": None,
        "best": None,
        "rollback_target": None,
        "report": None,
        "unknowns": [],
        "trials_done": 0,
        "workdir": None,
    }


def emit(shared: dict, source: str, kind: str, obj: str, summary: str, artifacts: dict | None = None) -> None:
    shared["events"].append({
        "from": source,
        "type": kind,
        "object": obj,
        "summary": summary,
        "artifacts": artifacts or {},
        "seq": len(shared["events"]),
    })
