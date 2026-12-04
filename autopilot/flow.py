"""Serial search loop and the five-protocol chain."""
from __future__ import annotations

from pathlib import Path

from autopilot.bare import run_bare
from autopilot.engine import write_outputs
from autopilot.nodes import (
    Critic,
    Executor,
    Monitor,
    Planner,
    ProtocolNode,
    Reporter,
    Rollback,
    Scheduler,
)
from autopilot.pocketflow import Flow
from autopilot.protocols import PROTOCOLS
from autopilot.schema import new_store


def build_search_flow() -> Flow:
    planner, scheduler, executor = Planner(), Scheduler(), Executor()
    monitor, critic, rollback, reporter = Monitor(), Critic(), Rollback(), Reporter()
    planner - "continue" >> scheduler
    planner - "done" >> reporter
    scheduler - "run" >> executor
    scheduler - "skip" >> planner
    scheduler - "confirm" >> planner
    scheduler - "empty" >> reporter
    executor >> monitor >> critic
    critic - "pass" >> planner
    critic - "early_stop" >> planner
    critic - "fail" >> rollback
    rollback >> planner
    return Flow(start=planner)


def build_protocol_flow() -> Flow:
    nodes = [ProtocolNode(name) for name in PROTOCOLS]
    reporter = Reporter()
    for left, right in zip(nodes, nodes[1:]):
        left >> right
    nodes[-1] >> reporter
    return Flow(start=nodes[0])


def run_search(shared: dict, workdir, runner: str = "flow") -> dict:
    path = Path(workdir)
    path.mkdir(parents=True, exist_ok=True)
    shared["workdir"] = str(path)
    if runner == "bare":
        run_bare(shared)
    elif runner == "flow":
        build_search_flow().run(shared)
    else:
        raise ValueError(runner)
    if shared.get("report") is None:
        write_outputs(shared)
    return shared


def run_subagents(workdir, repo=None) -> dict:
    path = Path(workdir)
    path.mkdir(parents=True, exist_ok=True)
    shared = new_store(strategy="grid", budget_trials=len(PROTOCOLS), candidates=[])
    shared["goal"]["strategy"] = "protocols"
    shared["workdir"] = str(path)
    if repo is not None:
        shared["repo"] = str(repo)
    build_protocol_flow().run(shared)
    return shared
