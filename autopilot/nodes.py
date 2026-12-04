"""PocketFlow nodes. Each node reads in prep, computes in exec, writes in post."""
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
from autopilot.pocketflow import Node
from autopilot.protocols import PROTOCOLS, apply_protocol


class Planner(Node):
    def prep(self, shared):
        return selection_view(shared)

    def exec(self, prep_res):
        return select_candidate(prep_res)

    def post(self, shared, prep_res, exec_res):
        return apply_plan(shared, exec_res)


class Scheduler(Node):
    def prep(self, shared):
        return {
            "current": shared["current"],
            "seen": list(shared["seen"]),
            "goal": shared["goal"],
        }

    def exec(self, prep_res):
        return schedule_decision(prep_res["current"], prep_res["seen"], prep_res["goal"])

    def post(self, shared, prep_res, exec_res):
        return apply_schedule(shared, exec_res)


class Executor(Node):
    """Launch training outside the agent process. A launch exception becomes a failed run."""

    def prep(self, shared):
        return shared["current"]["run_id"]

    def exec_fallback(self, prep_res, exc):
        return {"failed": True, "run_id": prep_res, "error": str(exc)}

    def post(self, shared, prep_res, exec_res):
        del prep_res
        if isinstance(exec_res, dict) and exec_res.get("failed"):
            shared["current"]["artifacts"] = {
                "exit_code": 1,
                "command_display": [],
                "log": None,
                "metrics": None,
                "checkpoint": None,
                "gpu": None,
                "stderr_tail": exec_res["error"],
            }
            shared["current"]["exit_code"] = 1
            shared["current"]["status"] = "executed"
            return "default"
        return apply_execution(shared, exec_res)

    def _run(self, shared):
        prep_res = self.prep(shared)
        try:
            launched = execute_current(shared)
        except Exception as exc:
            launched = self.exec_fallback(prep_res, exc)
        return self.post(shared, prep_res, launched)


class Monitor(Node):
    def prep(self, shared):
        return shared["current"]["run_id"]

    def exec(self, prep_res):
        return prep_res

    def post(self, shared, prep_res, exec_res):
        del prep_res, exec_res
        return apply_monitor(shared, inspect_run(shared))


class Critic(Node):
    def prep(self, shared):
        return shared["current"]["config_key"]

    def exec(self, prep_res):
        return prep_res

    def post(self, shared, prep_res, exec_res):
        del prep_res, exec_res
        return apply_critic(shared)


class Rollback(Node):
    def post(self, shared, prep_res, exec_res):
        del prep_res, exec_res
        return apply_rollback(shared)


class Reporter(Node):
    def post(self, shared, prep_res, exec_res):
        del prep_res, exec_res
        write_outputs(shared)
        return "default"


class ProtocolNode(Node):
    def __init__(self, name: str):
        super().__init__()
        if name not in PROTOCOLS:
            raise KeyError(name)
        self.name = name

    def prep(self, shared):
        return self.name

    def exec(self, prep_res):
        return prep_res

    def post(self, shared, prep_res, exec_res):
        del exec_res
        return apply_protocol(shared, prep_res)
