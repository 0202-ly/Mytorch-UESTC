"""AutoPilot: a serial experiment agent for this MyTorch repo.

There is no language model in the loop. Search chooses the next config, a
training subprocess produces logs, and Critic judges those logs.
"""
from autopilot.flow import run_search, run_subagents
from autopilot.schema import new_store

__all__ = ["new_store", "run_search", "run_subagents"]
