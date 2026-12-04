"""The nine-line loop, before it is moved onto PocketFlow nodes.

Behavior matches ``build_search_flow``. A difference here is a refactor bug.
"""
from __future__ import annotations

from autopilot.engine import (
    apply_critic,
    apply_execution,
    apply_monitor,
    apply_plan,
    apply_rollback,
    apply_schedule,
    execute_current,
    inspect_run,
    schedule_decision,
    select_candidate,
    selection_view,
    write_outputs,
)


def run_bare(shared: dict) -> dict:
    while True:
        action = apply_plan(shared, select_candidate(selection_view(shared)))
        if action == "done":
            break
        action = apply_schedule(
            shared,
            schedule_decision(shared["current"], list(shared["seen"]), shared["goal"]),
        )
        if action in ("skip", "confirm"):
            continue
        if action == "empty":
            break
        try:
            launched = execute_current(shared)
        except Exception as exc:
            launched = {"failed": True, "error": str(exc)}
        if isinstance(launched, dict) and launched.get("failed"):
            shared["current"]["artifacts"] = {
                "exit_code": 1,
                "command_display": [],
                "log": None,
                "metrics": None,
                "checkpoint": None,
                "gpu": None,
                "stderr_tail": launched["error"],
            }
            shared["current"]["exit_code"] = 1
            shared["current"]["status"] = "executed"
        else:
            apply_execution(shared, launched)
        apply_monitor(shared, inspect_run(shared))
        if apply_critic(shared) == "fail":
            apply_rollback(shared)
    write_outputs(shared)
    return shared
