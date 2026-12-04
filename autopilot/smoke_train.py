"""Subprocess stand-in for train_driving.py.

The agent never imports this module. Executor launches it, then reads the files
it writes. The surface (log lines, exit code, checkpoint) matches the contract
Monitor and Critic already use for a real training run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


LATENCY_MS = {
    "cupy": 8.0,
    "naive": 40.0,
    "tiled16": 18.0,
    "shared16": 14.0,
    "tiled32": 11.0,
    "shared32": 9.0,
}


def quality_floor(lr: float, batch_size: int) -> float:
    lr_term = (math.log10(lr) + 3.0) ** 2
    bs_term = abs(math.log2(batch_size) - 4.0) * 0.01
    return 0.05 + 0.2 * lr_term + bs_term


def val_mse_curve(lr: float, batch_size: int, epochs: int) -> list[float]:
    floor = quality_floor(lr, batch_size)
    return [floor + 0.05 * math.exp(-epoch) for epoch in range(1, epochs + 1)]


def final_val_mse(lr: float, batch_size: int, epochs: int) -> float:
    return val_mse_curve(lr, batch_size, epochs)[-1]


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_lines = [
        f"Data: smoke train lr={args.lr} batch={args.batch_size} gemm={args.gemm_backend}",
    ]
    if args.fault == "crash":
        log_lines.append("RuntimeError: worker crashed before the first epoch")
        _write(output / "train.log", "\n".join(log_lines) + "\n")
        return 1
    if args.fault == "oom":
        log_lines.append("RuntimeError: CUDA out of memory")
        _write(output / "train.log", "\n".join(log_lines) + "\n")
        return 1

    diverged = args.lr >= 1e-2 or args.fault == "diverge"
    epochs = args.epochs
    if diverged:
        curve = [1.0] + [None] * (epochs - 1)
    else:
        curve = val_mse_curve(args.lr, args.batch_size, epochs)
    latency = LATENCY_MS.get(args.gemm_backend, 20.0)
    util = 35.0 if args.batch_size <= 4 else 80.0
    mem_used = 4000.0 if args.batch_size < 32 else 12000.0

    for index, val_mse in enumerate(curve, start=1):
        if val_mse is None:
            log_lines.append(f"Epoch {index}/{epochs}")
            log_lines.append(
                "  train MSE=nan; val MSE=nan, MAE=nan, zero-MSE=0.250000; "
                "train=0.01s, 0.0 samples/s; full_epoch=False"
            )
            log_lines.append(f"epoch {index} loss nan accuracy nan val_mse nan")
            continue
        train_loss = val_mse + 0.01
        accuracy = max(0.0, min(1.0, 1.0 - val_mse))
        log_lines.append(f"Epoch {index}/{epochs}")
        log_lines.append(
            f"  train MSE={train_loss:.6f}; val MSE={val_mse:.6f}, MAE={math.sqrt(val_mse):.6f}, "
            f"zero-MSE=0.250000; train={latency / 1000:.2f}s, {args.batch_size / (latency / 1000):.1f} samples/s; "
            "full_epoch=True"
        )
        log_lines.append(
            f"epoch {index} loss {train_loss:.6f} accuracy {accuracy:.6f} val_mse {val_mse:.6f}"
        )
    if args.patience and not diverged and args.patience < epochs:
        log_lines.append(f"Early stopping after {args.patience} epochs without validation improvement.")
    _write(output / "train.log", "\n".join(log_lines) + "\n")

    last = curve[-1]
    metrics = {
        "eval_split": args.eval_split,
        "metric": "val_mse",
        "seed": args.seed,
        "val_mse": last,
        "train_loss": None if last is None else last + 0.01,
        "accuracy": None if last is None else max(0.0, min(1.0, 1.0 - last)),
        "elapsed_sec": latency / 1000.0 * epochs,
        "gemm_backend": args.gemm_backend,
        "exit_code": 0,
    }
    _write(output / "metrics.json", json.dumps(metrics, indent=2))
    gpu_rows = []
    for _ in range(3):
        gpu_rows.append(json.dumps({
            "gpu_util_pct": util,
            "memory_used_mib": mem_used,
            "memory_total_mib": 24564.0,
            "temperature_c": 42,
        }))
    _write(output / "gpu.jsonl", "\n".join(gpu_rows) + "\n")
    if last is not None:
        _write(output / "checkpoint.json", json.dumps({
            "epoch": epochs,
            "val_mse": last,
            "config": {
                "lr": args.lr,
                "batch_size": args.batch_size,
                "gemm_backend": args.gemm_backend,
                "patience": args.patience,
            },
        }, indent=2))
    print(f"Done. output={output}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic smoke trainer for AutoPilot")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--gemm-backend", default="cupy")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-split", default="temporal_gap20")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fault", default="", choices=("", "oom", "crash", "diverge"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
