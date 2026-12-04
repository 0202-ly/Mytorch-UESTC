"""Tool registry. Irreversible tools file a confirmation card and do not run."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from autopilot.schema import IRREVERSIBLE, emit

REPO = Path(__file__).resolve().parents[1]


def training_command(goal: dict, config: dict, run_dir: Path, epochs: int) -> list[str]:
    if goal.get("mode") == "live":
        command = [
            sys.executable,
            str(REPO / "train_driving.py"),
            "--device", "cpu",
            "--backend", "cupy",
            "--gemm-backend", str(config["gemm_backend"]),
            "--epochs", str(epochs),
            "--batch-size", str(config["batch_size"]),
            "--lr", str(config["lr"]),
            "--patience", str(config.get("patience", 0)),
            "--seed", str(goal["seed"]),
            "--output", str(run_dir),
            "--max-train-steps", "1",
            "--max-val-steps", "1",
            "--no-augment",
        ]
        return command
    return [
        sys.executable, "-m", "autopilot.smoke_train",
        "--lr", str(config["lr"]),
        "--batch-size", str(config["batch_size"]),
        "--gemm-backend", str(config.get("gemm_backend", "cupy")),
        "--patience", str(config.get("patience", 0)),
        "--epochs", str(epochs),
        "--seed", str(goal["seed"]),
        "--eval-split", str(config.get("eval_split", goal["eval_split"])),
        "--output", str(run_dir),
        "--fault", str(config.get("fault", "")),
    ]


def launch_training(goal: dict, config: dict, workdir: Path, run_id: str, epochs: int) -> dict:
    run_dir = workdir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    command = training_command(goal, config, run_dir, epochs)
    completed = subprocess.run(
        command,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    log_path = run_dir / "train.log"
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "checkpoint.json"
    gpu_path = run_dir / "gpu.jsonl"
    if not log_path.exists():
        log_path.write_text((completed.stdout or "") + (completed.stderr or ""), encoding="utf-8")
    return {
        "exit_code": completed.returncode,
        "command_display": _display_command(goal, config, run_id, epochs),
        "log": f"{run_id}/train.log",
        "metrics": f"{run_id}/metrics.json" if metrics_path.exists() else None,
        "checkpoint": f"{run_id}/checkpoint.json" if checkpoint_path.exists() else None,
        "gpu": f"{run_id}/gpu.jsonl" if gpu_path.exists() else None,
        "stderr_tail": (completed.stderr or "")[-500:],
    }


def _display_command(goal: dict, config: dict, run_id: str, epochs: int) -> list[str]:
    if goal.get("mode") == "live":
        script = "train_driving.py"
    else:
        script = "-m autopilot.smoke_train"
    return [
        "python", script,
        "--lr", str(config["lr"]),
        "--batch-size", str(config["batch_size"]),
        "--gemm-backend", str(config.get("gemm_backend", "cupy")),
        "--epochs", str(epochs),
        "--output", run_id,
    ]


def read_text(workdir: Path, relative: str | None) -> str:
    if not relative:
        return ""
    path = workdir / relative
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def read_json(workdir: Path, relative: str | None) -> dict:
    if not relative:
        return {}
    path = workdir / relative
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def request_confirmation(shared: dict, tool: str, arguments: dict, summary: str) -> dict:
    if tool not in IRREVERSIBLE:
        raise KeyError(f"{tool} is not an irreversible tool")
    card_id = f"c{len(shared['pending_confirmations']):03d}"
    card = {
        "id": card_id,
        "tool": tool,
        "title": IRREVERSIBLE[tool],
        "arguments": arguments,
        "summary": summary,
        "status": "pending",
    }
    shared["pending_confirmations"].append(card)
    emit(shared, "reporter", "confirm", card_id, summary, {"tool": tool})
    return card


def approve_confirmation(shared: dict, card_id: str, workdir: Path) -> dict:
    card = next((item for item in shared["pending_confirmations"] if item["id"] == card_id), None)
    if card is None:
        raise KeyError(card_id)
    if card["status"] != "pending":
        return card
    tool = card["tool"]
    arguments = card["arguments"]
    if tool in ("delete_checkpoint", "delete_data"):
        _delete_under(workdir, arguments["path"])
    elif tool == "change_split":
        shared["goal"]["eval_split"] = arguments["eval_split"]
    elif tool == "change_metric":
        shared["goal"]["metric"] = arguments["metric"]
        if "target" in arguments:
            shared["goal"]["target"] = arguments["target"]
    elif tool == "change_quota":
        shared["goal"]["budget_trials"] = arguments["budget_trials"]
    card["status"] = "approved"
    shared["applied_changes"].append({"id": card_id, "tool": tool})
    emit(shared, "reporter", "approved", card_id, card["title"])
    return card


def _delete_under(workdir: Path, relative: str) -> None:
    root = workdir.resolve()
    target = (workdir / relative).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"Refuse to delete outside the run directory: {relative}")
    if target.exists():
        target.unlink()
