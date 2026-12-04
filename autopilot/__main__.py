"""Run a short AutoPilot campaign against this repo."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from autopilot.flow import run_search, run_subagents
from autopilot.schema import new_store

REPO = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="AutoPilot serial experiment agent")
    parser.add_argument("command", choices=("search", "subagents", "demo"))
    parser.add_argument("--strategy", choices=("random", "grid"), default="random")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--target", type=float, default=0.08)
    parser.add_argument("--runner", choices=("flow", "bare"), default="flow")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--live", action="store_true", help="Launch train_driving.py instead of the smoke trainer")
    args = parser.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or (REPO / "results" / "autopilot" / stamp)
    if args.command in ("search", "demo"):
        shared = new_store(
            strategy=args.strategy,
            budget_trials=args.budget,
            seed=args.seed,
            epochs_per_trial=args.epochs,
            target=args.target,
            mode="live" if args.live else "simulate",
        )
        run_search(shared, out / "search" if args.command == "demo" else out, runner=args.runner)
        print(shared["report"])
        print(f"Wrote {out}")
    if args.command in ("subagents", "demo"):
        destination = out / "subagents" if args.command == "demo" else out
        shared = run_subagents(destination)
        print(shared["report"])
        print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
