"""Pure decisions shared by the bare loop and the PocketFlow nodes.

Planner code does not mention devices. Hardware words stay in the executor,
the monitor, and the smoke trainer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from autopilot.parse import load_csv, parse_gpu_rows, parse_training_log
from autopilot.schema import config_key, emit
from autopilot.tools import (
    launch_training,
    read_json,
    read_text,
    request_confirmation,
)


def selection_view(shared: dict) -> dict:
    return {
        "budget": shared["goal"]["budget_trials"],
        "done": shared["trials_done"],
        "candidates": shared["candidates"],
        "seen": list(shared["seen"]),
        "excluded": list(shared["excluded_keys"]),
    }


def select_candidate(view: dict) -> dict:
    if view["done"] >= view["budget"]:
        return {"action": "done", "candidates": list(view["candidates"]), "skipped": [], "current": None}
    candidates = list(view["candidates"])
    skipped = []
    while candidates:
        item = candidates.pop(0)
        key = config_key(item["config"])
        if key in view["seen"] or key in view["excluded"]:
            skipped.append({"key": key, "reason": "already evaluated" if key in view["seen"] else "excluded"})
            continue
        run_id = f"r{view['done']:03d}"
        return {
            "action": "continue",
            "candidates": candidates,
            "skipped": skipped,
            "current": {
                "run_id": run_id,
                "config": dict(item["config"]),
                "source": item.get("source", ""),
                "status": "selected",
                "config_key": key,
            },
        }
    return {"action": "done", "candidates": [], "skipped": skipped, "current": None}


def apply_plan(shared: dict, result: dict) -> str:
    shared["candidates"] = result["candidates"]
    for item in result["skipped"]:
        emit(shared, "planner", "dedup", item["key"], item["reason"])
    shared["current"] = result["current"]
    if result["action"] == "continue":
        emit(shared, "planner", "start", result["current"]["run_id"], "selected next config")
    return result["action"]


def schedule_decision(current: dict | None, seen: list[str], goal: dict) -> dict:
    if current is None:
        return {"action": "empty"}
    config = current["config"]
    key = current.get("config_key") or config_key(config)
    if key in seen:
        return {"action": "skip", "key": key}
    goal_split = goal["eval_split"]
    if config.get("eval_split", goal_split) != goal_split:
        return {
            "action": "confirm",
            "tool": "change_split",
            "key": key,
            "arguments": {"eval_split": config["eval_split"], "config_key": key},
            "summary": f"配置要求把划分改成 {config['eval_split']}，主循环不执行",
        }
    if "metric" in config and config["metric"] != goal["metric"]:
        return {
            "action": "confirm",
            "tool": "change_metric",
            "key": key,
            "arguments": {"metric": config["metric"], "config_key": key},
            "summary": f"配置要求把指标改成 {config['metric']}，主循环不执行",
        }
    if "quota" in config:
        return {
            "action": "confirm",
            "tool": "change_quota",
            "key": key,
            "arguments": {"budget_trials": config["quota"], "config_key": key},
            "summary": "配置要求调整试验配额，主循环不执行",
        }
    epochs = int(goal["epochs_per_trial"])
    return {"action": "run", "key": key, "budget": {"epochs": epochs}}


def apply_schedule(shared: dict, decision: dict) -> str:
    action = decision["action"]
    current = shared["current"]
    if action == "run":
        current["budget"] = decision["budget"]
        current["status"] = "scheduled"
        emit(shared, "scheduler", "start", current["run_id"], f"epochs={decision['budget']['epochs']}")
        return action
    if action == "confirm":
        request_confirmation(shared, decision["tool"], decision["arguments"], decision["summary"])
        _exclude(shared, decision["key"], decision["summary"])
        shared["current"] = None
        return action
    if action == "skip":
        emit(shared, "scheduler", "dedup", decision["key"], "duplicate config skipped")
        shared["current"] = None
        return action
    return action


def execute_current(shared: dict) -> dict:
    current = shared["current"]
    goal = shared["goal"]
    workdir = Path(shared["workdir"])
    return launch_training(
        goal,
        current["config"],
        workdir,
        current["run_id"],
        int(current["budget"]["epochs"]),
    )


def apply_execution(shared: dict, launched: dict) -> str:
    current = shared["current"]
    current["artifacts"] = launched
    current["exit_code"] = launched["exit_code"]
    current["status"] = "executed"
    kind = "completed" if launched["exit_code"] == 0 else "anomaly"
    emit(shared, "executor", kind, current["run_id"], f"exit={launched['exit_code']}", {
        "log": launched["log"],
        "checkpoint": launched["checkpoint"],
    })
    return "default"


def inspect_run(shared: dict) -> dict:
    current = shared["current"]
    workdir = Path(shared["workdir"])
    artifacts = current.get("artifacts") or {}
    log_text = read_text(workdir, artifacts.get("log"))
    parsed = parse_training_log(log_text)
    metrics_file = read_json(workdir, artifacts.get("metrics"))
    gpu_rows = []
    gpu_rel = artifacts.get("gpu")
    if gpu_rel and (workdir / gpu_rel).exists():
        for line in read_text(workdir, gpu_rel).splitlines():
            line = line.strip()
            if line:
                gpu_rows.append(json.loads(line))
    gpu = parse_gpu_rows(gpu_rows)
    file_mse = metrics_file.get("val_mse")
    log_mse = parsed["val_mse"]
    agree = _metrics_agree(file_mse, log_mse)
    return {
        "parsed": parsed,
        "metrics_file": metrics_file,
        "gpu": gpu,
        "log_present": bool(artifacts.get("log")) and (workdir / artifacts["log"]).exists(),
        "metrics_present": bool(metrics_file),
        "checkpoint_present": bool(artifacts.get("checkpoint")) and (workdir / artifacts["checkpoint"]).exists(),
        "metrics_agree": agree,
    }


def apply_monitor(shared: dict, inspected: dict) -> str:
    current = shared["current"]
    parsed = inspected["parsed"]
    metrics_file = inspected["metrics_file"]
    val_mse = parsed["val_mse"] if parsed["val_mse"] is not None else metrics_file.get("val_mse")
    accuracy = parsed["accuracy"] if parsed["accuracy"] is not None else metrics_file.get("accuracy")
    current["metrics"] = {
        "val_mse": val_mse,
        "train_loss": parsed["train_loss"] if parsed["train_loss"] is not None else metrics_file.get("train_loss"),
        "accuracy": accuracy,
        "val_mse_curve": parsed["val_mse_curve"],
        "elapsed_sec": metrics_file.get("elapsed_sec"),
        "eval_split": metrics_file.get("eval_split", shared["goal"]["eval_split"]),
        "metric": metrics_file.get("metric", shared["goal"]["metric"]),
        "seed": metrics_file.get("seed", shared["goal"]["seed"]),
    }
    current["gpu_metrics"] = inspected["gpu"]
    shared["gpu_metrics"] = inspected["gpu"]
    unknowns = []
    if accuracy is None:
        unknowns.append("accuracy_missing")
    if inspected["gpu"]["judgment"] == "unknown":
        unknowns.append("gpu_metrics_missing")
    current["unknowns"] = unknowns
    current["observation"] = {
        "exit_code": current.get("exit_code"),
        "oom": parsed["oom"],
        "nan_token": parsed["nan_token"],
        "log_present": inspected["log_present"],
        "metrics_present": inspected["metrics_present"],
        "checkpoint_present": inspected["checkpoint_present"],
        "metrics_agree": inspected["metrics_agree"],
        "early_stop_line": parsed["early_stop_line"],
    }
    emit(
        shared,
        "monitor",
        "completed",
        current["run_id"],
        f"val_mse={val_mse} gpu={inspected['gpu']['judgment']}",
    )
    return "default"


def verify(current: dict, goal: dict, history: list[dict]) -> dict:
    metrics = current.get("metrics") or {}
    observation = current.get("observation") or {}
    val_mse = metrics.get("val_mse")
    finite = isinstance(val_mse, (int, float)) and math.isfinite(val_mse)
    completeness = bool(
        observation.get("log_present")
        and observation.get("metrics_present")
        and (observation.get("checkpoint_present") or not finite)
    )
    if current.get("exit_code") == 0 and finite and not observation.get("checkpoint_present"):
        completeness = False
    consistency = (
        observation.get("metrics_agree", True)
        and metrics.get("eval_split") == goal["eval_split"]
        and metrics.get("metric") == goal["metric"]
        and metrics.get("seed") == goal["seed"]
    )
    anomaly_free = (
        current.get("exit_code") == 0
        and finite
        and not observation.get("oom")
        and not observation.get("nan_token")
    )
    reproducibility = "unchecked"
    key = current.get("config_key")
    for previous in history:
        if previous.get("config_key") != key:
            continue
        previous_mse = (previous.get("metrics") or {}).get("val_mse")
        tol = goal["constraints"]["metric_tol"]
        if previous_mse is None or val_mse is None:
            reproducibility = "fail"
        elif abs(previous_mse - val_mse) > tol:
            reproducibility = "fail"
        else:
            reproducibility = "pass"
        break
    return {
        "completeness": completeness,
        "consistency": consistency,
        "anomaly_free": anomaly_free,
        "reproducibility": reproducibility,
        "archived": False,
    }


def decide(current: dict, goal: dict, best: dict | None, verification: dict) -> dict:
    reasons = []
    if not verification["completeness"]:
        reasons.append("产物不完整")
    if not verification["consistency"]:
        reasons.append("评测口径不一致")
    if not verification["anomaly_free"]:
        reasons.append("训练异常或指标非有限")
    if verification["reproducibility"] == "fail":
        reasons.append("同配置重跑超出容差")
    if reasons:
        return {"decision": "fail", "reason": "；".join(reasons), "improved": False}
    value = current["metrics"]["val_mse"]
    best_value = None if best is None else best["metric"]
    improved = best_value is None or value < best_value - 1e-6
    meets = value <= goal["target"]
    if improved or meets:
        reason = "达到目标" if meets else "完好实验，记为当前锚点"
        if improved and best_value is not None:
            reason = "验证指标优于当前最优"
        if meets and improved:
            reason = "达到目标且优于当前最优"
        return {"decision": "pass", "reason": reason, "improved": improved}
    return {"decision": "early_stop", "reason": "完好但未达目标，也不优于当前最优", "improved": False}


def apply_critic(shared: dict) -> str:
    current = shared["current"]
    verification = verify(current, shared["goal"], shared["history"])
    judgment = decide(current, shared["goal"], shared["best"], verification)
    verification = dict(verification, archived=True)
    record = _record(current, verification, judgment)
    shared["history"].append(record)
    shared["seen"].append(record["config_key"])
    shared["trials_done"] += 1
    shared["decision"] = judgment["decision"]
    if judgment["decision"] == "fail":
        _exclude(shared, record["config_key"], judgment["reason"])
    if judgment["decision"] == "pass" and judgment["improved"]:
        shared["best"] = {
            "run_id": record["run_id"],
            "config": record["config"],
            "metric": record["metrics"]["val_mse"],
            "checkpoint": record["checkpoint"],
        }
        shared["checkpoint"] = record["checkpoint"]
        shared["conclusions"].append({
            "run_id": record["run_id"],
            "config": record["config"],
            "metric": record["metrics"]["val_mse"],
            "reason": judgment["reason"],
        })
    if judgment["decision"] != "fail":
        shared["current"] = None
    emit(shared, "critic", judgment["decision"], record["run_id"], judgment["reason"])
    return judgment["decision"]


def apply_rollback(shared: dict) -> str:
    failed = shared["history"][-1]
    anchor = None
    for record in reversed(shared["history"][:-1]):
        if record["decision"] == "pass":
            anchor = record
            break
    if anchor is None:
        shared["rollback_target"] = None
        shared["unknowns"].append(f"{failed['run_id']} 失败时没有可回滚的通过配置")
        failed["rollback_target"] = None
    else:
        shared["rollback_target"] = anchor["run_id"]
        shared["checkpoint"] = anchor["checkpoint"]
        failed["rollback_target"] = anchor["run_id"]
        emit(
            shared,
            "rollback",
            "completed",
            failed["run_id"],
            f"回到 {anchor['run_id']}",
            {"checkpoint": anchor["checkpoint"]},
        )
    shared["current"] = None
    return "default"


def render_report(shared: dict) -> str:
    goal = shared["goal"]
    lines = [
        "# AutoPilot 实验报告",
        "",
        f"- 策略: {goal['strategy']}",
        f"- 指标: {goal['metric']}（越小越好），目标 {goal['target']}",
        f"- 划分: {goal['eval_split']}，种子 {goal['seed']}",
        f"- 预算: {goal['budget_trials']} 组，每组 {goal['epochs_per_trial']} epoch",
        f"- 已跑: {shared['trials_done']} 组",
        f"- 模式: {goal['mode']}",
        "",
        (
            "simulate 模式的子进程是 autopilot.smoke_train，用来走通日志、退出码和检查点；"
            "它不是 DonkeyCar 实测。live 模式才会启动 train_driving.py。"
            if goal["mode"] == "simulate" and goal["strategy"] != "protocols"
            else "子 Agent 读取仓库里已经跑过的实验表。迁移学习没有对照文件，所以这一项失败。"
            if goal["strategy"] == "protocols"
            else "live 模式启动 train_driving.py。"
        ),
        "",
        "## 试验",
        "",
        "| run | lr | batch | gemm | patience | val_mse | accuracy | decision |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for record in shared["history"]:
        cfg = record["config"]
        metrics = record["metrics"]
        lines.append(
            "| {run} | {lr} | {batch} | {gemm} | {patience} | {mse} | {acc} | {decision} |".format(
                run=record["run_id"],
                lr=cfg.get("lr", ""),
                batch=cfg.get("batch_size", ""),
                gemm=cfg.get("gemm_backend", ""),
                patience=cfg.get("patience", ""),
                mse=_fmt(metrics.get("val_mse")),
                acc=_fmt(metrics.get("accuracy")),
                decision=record["decision"],
            )
        )
    lines.extend(["", "## 判定依据", ""])
    for record in shared["history"]:
        lines.append(f"- {record['run_id']}: {record.get('inference', '')}")
    if goal["strategy"] != "protocols":
        lines.extend(["", "## 当前最优", ""])
        if shared["best"] is None:
            lines.append("还没有通过的配置。")
        else:
            best = shared["best"]
            lines.append(
                f"{best['run_id']}  val_mse={_fmt(best['metric'])}  "
                f"config={json.dumps(best['config'], ensure_ascii=False)}"
            )
            lines.append(f"检查点: {best['checkpoint']}")
        if shared["rollback_target"]:
            lines.extend(["", f"最近一次回滚目标: {shared['rollback_target']}"])
    if shared["excluded"]:
        lines.extend(["", "## 排除", ""])
        for item in shared["excluded"]:
            lines.append(f"- {item['reason']}")
    if shared["pending_confirmations"]:
        lines.extend(["", "## 待确认", ""])
        for card in shared["pending_confirmations"]:
            lines.append(f"- {card['id']} [{card['status']}] {card['title']}: {card['summary']}")
    if shared["unknowns"]:
        lines.extend(["", "## 未知", ""])
        for item in shared["unknowns"]:
            lines.append(f"- {item}")
    lines.extend([
        "",
        "主循环是串行单循环。搜索策略选择配置，训练在子进程里跑，判定读日志和退出码。",
        "",
    ])
    return "\n".join(lines)


def write_outputs(shared: dict) -> None:
    workdir = Path(shared["workdir"])
    workdir.mkdir(parents=True, exist_ok=True)
    report = render_report(shared)
    shared["report"] = report
    (workdir / "report.md").write_text(report, encoding="utf-8")
    payload = json.dumps(shared, ensure_ascii=False, indent=2, allow_nan=False)
    (workdir / "store.json").write_text(payload, encoding="utf-8")


def _record(current: dict, verification: dict, judgment: dict) -> dict:
    artifacts = current.get("artifacts") or {}
    return {
        "run_id": current["run_id"],
        "config": current["config"],
        "config_key": current["config_key"],
        "source": current.get("source"),
        "budget": current.get("budget"),
        "metrics": current.get("metrics") or {},
        "exit_code": current.get("exit_code"),
        "observation": current.get("observation") or {},
        "inference": judgment["reason"],
        "unknowns": list(current.get("unknowns") or []),
        "verification": verification,
        "decision": judgment["decision"],
        "stop": {"reason": judgment["reason"]},
        "elapsed_sec": (current.get("metrics") or {}).get("elapsed_sec"),
        "checkpoint": artifacts.get("checkpoint"),
        "log": artifacts.get("log"),
        "command_display": artifacts.get("command_display"),
        "gpu_metrics": current.get("gpu_metrics") or {},
        "rollback_target": None,
    }


def _exclude(shared: dict, key: str, reason: str) -> None:
    if key in shared["excluded_keys"]:
        return
    shared["excluded_keys"].append(key)
    shared["excluded"].append({"config_key": key, "reason": reason})


def _metrics_agree(file_value, log_value) -> bool:
    if file_value is None and log_value is None:
        return True
    if file_value is None or log_value is None:
        return False
    return abs(float(file_value) - float(log_value)) <= 1e-6


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
