"""Minimal PocketFlow: Node, Flow, shared store, and string actions.

State that must survive a round lives in the shared dict. Flow shallow-copies
each node before running it, so attributes written on ``self`` die with the copy.
"""
from __future__ import annotations

import copy
import time
import warnings


class BaseNode:
    def __init__(self):
        self.params = {}
        self.successors = {}

    def set_params(self, params):
        self.params = params

    def next(self, node, action="default"):
        if action in self.successors:
            warnings.warn(f"Overwriting successor for action {action!r}")
        self.successors[action] = node
        return node

    def prep(self, shared):
        return None

    def exec(self, prep_res):
        return None

    def post(self, shared, prep_res, exec_res):
        return "default"

    def _exec(self, prep_res):
        return self.exec(prep_res)

    def _run(self, shared):
        prep_res = self.prep(shared)
        exec_res = self._exec(prep_res)
        return self.post(shared, prep_res, exec_res)

    def run(self, shared):
        if self.successors:
            warnings.warn("Node.run ignores successors. Use Flow.")
        return self._run(shared)

    def __rshift__(self, other):
        return self.next(other)

    def __sub__(self, action):
        if not isinstance(action, str):
            raise TypeError("Action must be a string")
        return _Transition(self, action)


class _Transition:
    def __init__(self, node, action):
        self.node = node
        self.action = action

    def __rshift__(self, other):
        return self.node.next(other, self.action)


class Node(BaseNode):
    def __init__(self, max_retries=1, wait=0):
        super().__init__()
        self.max_retries = max_retries
        self.wait = wait
        self.cur_retry = 0

    def exec_fallback(self, prep_res, exc):
        raise exc

    def _exec(self, prep_res):
        last_exc = None
        for self.cur_retry in range(self.max_retries):
            try:
                return self.exec(prep_res)
            except Exception as exc:
                last_exc = exc
                if self.cur_retry == self.max_retries - 1:
                    return self.exec_fallback(prep_res, exc)
                if self.wait:
                    time.sleep(self.wait)
        raise last_exc


class Flow(BaseNode):
    def __init__(self, start=None):
        super().__init__()
        self.start_node = start

    def _orch(self, shared, max_steps=10000):
        if self.start_node is None:
            raise ValueError("Flow has no start node")
        current = copy.copy(self.start_node)
        last_action = None
        for _ in range(max_steps):
            last_action = current._run(shared)
            action = last_action or "default"
            nxt = current.successors.get(action)
            if nxt is None:
                if current.successors:
                    warnings.warn(
                        f"Flow ends: action {action!r} not in {list(current.successors)}"
                    )
                return last_action
            current = copy.copy(nxt)
        raise RuntimeError(f"Flow exceeded {max_steps} steps")

    def _run(self, shared):
        return self._orch(shared)

    def run(self, shared):
        return self._orch(shared)
