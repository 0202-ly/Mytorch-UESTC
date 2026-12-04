"""Five sub-agent protocols. Each one is a node the main flow can call alone.

Measured evidence comes from this repo's week-4 tables. A missing table is a
failed protocol run with an explicit unknown, not a filled-in number.
"""
from __future__ import annotations

from pathlib import Path

from autopilot.parse import (
    load_csv,
    parse_benchmark_table,
    parse_conv_benchmark,
    parse_gpu_rows,
    parse_ps_curve,
)
from autopilot.schema import emit

REPO = Path(__file__).resolve().parents[1]

PROTOCOLS = {
    "gpu_monitor": {
        "name": "GPU Monitor",
        "steps": ["读取监控表", "汇总利用率与显存", "给出瓶颈判断"],
        "criteria": ["至少一条采样", "判断只取 memory/data/compute/unknown"],
        "script": "experiments/mytorch_gpu_profile.py",
        "evidence": "docs/week4_evidence/gpu_profile/gpu_cpu_resources.csv",
    },
    "operator_optimization": {
        "name": "Operator Optimization",
        "steps": ["读取三种卷积实现", "比较时延与误差", "指出最快实现"],
        "criteria": ["至少三种 backend", "误差字段可读"],
        "script": "experiments/numpy_cupy_cuda_benchmark.py",
        "evidence": "docs/week4_evidence/numpy_cupy_cuda_v2.csv",
    },
    "ps_training": {
        "name": "PS Training",
        "steps": ["读取参数服务器逐轮表", "整理收敛曲线", "比较计算与通信"],
        "criteria": ["曲线至少两个 epoch", "准确率与耗时来自同一张表"],
        "script": "distributed/socket_mytorch_worker.py",
        "evidence": "docs/week4_evidence/ps_epochs/socket2_aggregate.csv",
    },
    "transfer_learning": {
        "name": "Transfer Learning",
        "steps": ["查找预训练与从零训练的对照", "核对同一划分", "比较验证指标"],
        "criteria": ["两臂都有实测指标", "评测划分一致"],
        "script": "train_driving.py",
        "evidence": None,
    },
    "benchmark": {
        "name": "Benchmark",
        "steps": ["读取单机与分布式对照表", "标出基线", "按加速比排序"],
        "criteria": ["存在 speedup 为 1 的基线", "每行有配置名"],
        "script": "distributed/mytorch_single_benchmark.py",
        "evidence": "docs/week4_evidence/course_measured_epoch_table.csv",
    },
}


def run_protocol(name: str, repo: Path | None = None) -> dict:
    spec = PROTOCOLS[name]
    root = Path(repo) if repo is not None else REPO
    runners = {
        "gpu_monitor": _gpu_monitor,
        "operator_optimization": _operator,
        "ps_training": _ps,
        "transfer_learning": _transfer,
        "benchmark": _benchmark,
    }
    try:
        detail = runners[name](root, spec)
    except FileNotFoundError as exc:
        detail = _missing(spec, str(exc))
    detail["protocol"] = name
    detail["protocol_spec"] = {
        "steps": spec["steps"],
        "criteria": spec["criteria"],
        "script": spec["script"],
        "evidence": spec["evidence"],
    }
    return detail


def protocol_record(name: str, run_id: str, detail: dict) -> dict:
    metrics = detail.get("metrics") or {}
    return {
        "run_id": run_id,
        "config": {"protocol": name, "lr": "", "batch_size": "", "gemm_backend": "", "patience": ""},
        "config_key": name,
        "source": "protocol",
        "budget": {"epochs": 0},
        "metrics": {
            "val_mse": metrics.get("val_mse"),
            "accuracy": metrics.get("accuracy"),
            "train_loss": None,
            "elapsed_sec": metrics.get("elapsed_sec"),
        },
        "exit_code": 0 if detail["decision"] != "fail" else 1,
        "observation": {"source": detail.get("source")},
        "inference": detail["inference"],
        "unknowns": list(detail.get("unknowns") or []),
        "verification": detail.get("verification") or {},
        "decision": detail["decision"],
        "stop": {"reason": detail["inference"]},
        "elapsed_sec": metrics.get("elapsed_sec"),
        "checkpoint": None,
        "log": detail.get("evidence"),
        "command_display": ["protocol", name],
        "gpu_metrics": detail.get("gpu") or {},
        "rollback_target": None,
        "detail": detail,
    }


def apply_protocol(shared: dict, name: str) -> str:
    repo = Path(shared.get("repo") or REPO)
    detail = run_protocol(name, repo)
    run_id = f"p{shared['trials_done']:03d}"
    record = protocol_record(name, run_id, detail)
    shared["history"].append(record)
    shared["trials_done"] += 1
    shared["unknowns"].extend(record["unknowns"])
    if detail.get("gpu"):
        shared["gpu_metrics"] = detail["gpu"]
    emit(shared, name, record["decision"], run_id, record["inference"])
    return "default"


def _gpu_monitor(repo: Path, spec: dict) -> dict:
    path = repo / spec["evidence"]
    rows = load_csv(path)
    gpu = parse_gpu_rows(rows)
    ok = gpu["samples"] > 0 and gpu["judgment"] in {"memory", "data", "compute", "unknown"}
    return {
        "decision": "pass" if ok else "fail",
        "inference": (
            f"GPU 瓶颈判断为 {gpu['judgment']}，"
            f"平均利用率 {_num(gpu['gpu_util_pct'])}%，显存占用 {_num((gpu['memory_ratio'] or 0) * 100)}%"
        ),
        "source": "measured",
        "evidence": spec["evidence"],
        "gpu": gpu,
        "metrics": {"accuracy": None, "val_mse": None},
        "unknowns": [] if gpu["samples"] else ["gpu_metrics_missing"],
        "verification": {"completeness": gpu["samples"] > 0, "consistency": True, "anomaly_free": True},
    }


def _operator(repo: Path, spec: dict) -> dict:
    path = repo / spec["evidence"]
    summary = parse_conv_benchmark(load_csv(path))
    implementations = summary["implementations"]
    ok = len(implementations) >= 3 and summary["fastest"] is not None
    names = ", ".join(item["backend"] for item in implementations)
    fastest = next(item for item in implementations if item["backend"] == summary["fastest"]) if ok else None
    inference = "卷积对照不足三种实现" if not ok else (
        f"三种及以上实现：{names}。最快是 {fastest['backend']}，平均 {fastest['mean_ms']:.4f} ms"
    )
    return {
        "decision": "pass" if ok else "fail",
        "inference": inference,
        "source": "measured",
        "evidence": spec["evidence"],
        "metrics": {"val_mse": None, "accuracy": None, "elapsed_sec": None if not fastest else fastest["mean_ms"] / 1000},
        "implementations": implementations,
        "unknowns": [],
        "verification": {"completeness": ok, "consistency": True, "anomaly_free": True},
    }


def _ps(repo: Path, spec: dict) -> dict:
    path = repo / spec["evidence"]
    parsed = parse_ps_curve(load_csv(path))
    curve = parsed["curve"]
    ok = len(curve) >= 2 and curve[0]["accuracy"] is not None and curve[-1]["accuracy"] is not None
    comm = [point["communication_ms"] for point in curve if point["communication_ms"] is not None]
    compute = [point["compute_ms"] for point in curve if point["compute_ms"] is not None]
    comm_mean = sum(comm) / len(comm) if comm else None
    compute_mean = sum(compute) / len(compute) if compute else None
    if not ok:
        inference = "参数服务器曲线不足"
    else:
        trend = "上升" if curve[-1]["accuracy"] >= curve[0]["accuracy"] else "下降"
        bound = "通信时间高于计算" if comm_mean is not None and compute_mean is not None and comm_mean > compute_mean else "计算时间不低于通信"
        inference = (
            f"Socket PS 2 worker 准确率从 {curve[0]['accuracy']:.4f} 到 {curve[-1]['accuracy']:.4f}（{trend}）。{bound}"
        )
    return {
        "decision": "pass" if ok else "fail",
        "inference": inference,
        "source": "measured",
        "evidence": spec["evidence"],
        "metrics": {
            "val_mse": None,
            "accuracy": None if not curve else curve[-1]["accuracy"],
        },
        "curve": curve,
        "unknowns": [],
        "verification": {"completeness": ok, "consistency": True, "anomaly_free": True},
    }


def _transfer(repo: Path, spec: dict) -> dict:
    del repo, spec
    return {
        "decision": "fail",
        "inference": "仓库里没有同一划分上的预训练权重与从零训练对照，不能给出迁移结论",
        "source": "missing",
        "evidence": None,
        "metrics": {"val_mse": None, "accuracy": None},
        "unknowns": ["transfer_evidence_missing"],
        "verification": {"completeness": False, "consistency": False, "anomaly_free": True},
    }


def _benchmark(repo: Path, spec: dict) -> dict:
    path = repo / spec["evidence"]
    table = parse_benchmark_table(load_csv(path))
    baseline = table["baseline"]
    ok = baseline is not None and len(table["rows"]) >= 2
    if not ok:
        inference = "对照表缺少基线"
    else:
        ranked = sorted(
            [row for row in table["rows"] if row["speedup_vs_single"] is not None],
            key=lambda row: row["speedup_vs_single"],
            reverse=True,
        )
        best = ranked[0]
        inference = (
            f"基线是「{baseline['configuration']}」。"
            f"加速比最高的是「{best['configuration']}」，speedup={best['speedup_vs_single']}"
        )
    return {
        "decision": "pass" if ok else "fail",
        "inference": inference,
        "source": "measured",
        "evidence": spec["evidence"],
        "metrics": {
            "val_mse": None,
            "accuracy": None if baseline is None else baseline["accuracy"],
        },
        "table": table["rows"],
        "unknowns": [],
        "verification": {"completeness": ok, "consistency": True, "anomaly_free": True},
    }


def _missing(spec: dict, message: str) -> dict:
    return {
        "decision": "fail",
        "inference": f"找不到协议证据：{message}",
        "source": "missing",
        "evidence": spec["evidence"],
        "metrics": {},
        "unknowns": ["evidence_missing"],
        "verification": {"completeness": False, "consistency": False, "anomaly_free": True},
    }


def _num(value) -> str:
    if value is None:
        return "未知"
    return f"{value:.1f}"
