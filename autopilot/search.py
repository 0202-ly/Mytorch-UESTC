"""Candidate generation. Swapping this file does not change the flow topology."""
from __future__ import annotations

import random

from autopilot.schema import grid_configs


def build_candidates(strategy: str, seed: int) -> list[dict]:
    configs = grid_configs()
    if strategy == "grid":
        ordered = configs
    elif strategy == "random":
        ordered = list(configs)
        random.Random(seed).shuffle(ordered)
    else:
        raise ValueError(f"Unknown strategy {strategy!r}. Use 'grid' or 'random'.")
    return [{"config": dict(cfg), "source": strategy} for cfg in ordered]
