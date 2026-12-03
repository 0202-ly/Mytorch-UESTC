import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


DEFAULT_RUN_A = Path(
    "results/donkeycar_resnet18_jit_vs_pytorch/20260701_134249/epoch_history.csv"
)
DEFAULT_RUN_B = Path(
    "results/resnet18_mytorch_jit_retrain/20260627_232957/epoch_history.csv"
)

REQUIRED_COLUMNS = {
    "backend",
    "epoch",
    "train_time_sec",
    "train_samples_per_sec",
    "train_mse_sampled",
    "val_time_sec",
    "val_mse",
    "val_rmse",
    "val_mae",
}

NUMERIC_COLUMNS = REQUIRED_COLUMNS - {"backend"}

TABLE_FIELDS = [
    ("tag", "run"),
    ("backend", "backend"),
    ("best_epoch", "best_ep"),
    ("best_val_mse", "best_mse"),
    ("final_val_mse", "final_mse"),
    ("avg_epoch_time_sec", "epoch_time(s)"),
    ("avg_samples_per_sec", "samples/s"),
    ("train_flops_per_sample_g", "train_GF/sample"),
    ("achieved_tflops", "achieved_TFLOPS"),
    ("avg_gpu_used_mb", "avg_gpu(MB)"),
    ("max_gpu_used_mb", "max_gpu(MB)"),
    ("max_process_rss_mb", "max_rss(MB)"),
]


@dataclass
class RunReport:
    tag: str
    label: str
    csv_path: Path
    output_dir: Path
    rows: list
    backend: str
    best: dict
    final: dict
    summary: dict
    flops: dict
    resources: dict
    result_meta: dict
    avg_epoch_time_sec: float
    avg_val_time_sec: float
    total_train_time_sec: float
    avg_samples_per_sec: float
    median_samples_per_sec: float
    min_train_mse: float
    val_mse_std: float


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Replay and compare two DonkeyCar ResNet18 epoch_history.csv files "
            "with FLOPs and resource metrics."
        )
    )
    parser.add_argument("--run-a", type=Path, default=DEFAULT_RUN_A)
    parser.add_argument("--run-b", type=Path, default=DEFAULT_RUN_B)
    parser.add_argument(
        "--label-a",
        default="donkeycar_resnet18_jit_vs_pytorch / 20260701_134249",
    )
    parser.add_argument(
        "--label-b",
        default="resnet18_mytorch_jit_retrain / 20260627_232957",
    )
    parser.add_argument(
        "--show-epochs",
        action="store_true",
        help="Print compact per-epoch lines before the result table.",
    )
    return parser.parse_args()


def resolve_path(path):
    if path.is_absolute():
        return path
    return Path.cwd() / path


def display_path(path):
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def read_json(path, default=None):
    actual_path = resolve_path(path)
    if not actual_path.exists():
        return {} if default is None else default
    with actual_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_epoch_history(path):
    actual_path = resolve_path(path)
    if not actual_path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    with actual_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"{path} is missing required columns: {missing_cols}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    for row in rows:
        for key in NUMERIC_COLUMNS:
            row[key] = float(row[key])
        row["epoch"] = int(row["epoch"])
    return sorted(rows, key=lambda row: row["epoch"])


def first_backend(rows):
    backends = sorted({row["backend"] for row in rows})
    if len(backends) != 1:
        return ",".join(backends)
    return backends[0]


def load_flops(output_dir, summary):
    if summary.get("flops_estimate"):
        return summary["flops_estimate"]
    return read_json(output_dir / "flops_estimate.json")


def load_result_meta(backend, summary):
    results = summary.get("results") or {}
    if backend in results:
        return results[backend] or {}
    if len(results) == 1:
        return next(iter(results.values())) or {}
    return {}


def build_report(tag, label, csv_path):
    actual_csv = resolve_path(csv_path)
    output_dir = actual_csv.parent
    rows = read_epoch_history(csv_path)
    backend = first_backend(rows)
    summary = read_json(output_dir / "summary.json")
    flops = load_flops(output_dir, summary)
    result_meta = load_result_meta(backend, summary)
    resources = result_meta.get("resources") or {}

    best = min(rows, key=lambda row: row["val_mse"])
    final = max(rows, key=lambda row: row["epoch"])
    train_times = [row["train_time_sec"] for row in rows]
    val_times = [row["val_time_sec"] for row in rows]
    throughputs = [row["train_samples_per_sec"] for row in rows]
    train_mses = [row["train_mse_sampled"] for row in rows]
    val_mses = [row["val_mse"] for row in rows]

    return RunReport(
        tag=tag,
        label=label,
        csv_path=csv_path,
        output_dir=output_dir,
        rows=rows,
        backend=backend,
        best=best,
        final=final,
        summary=summary,
        flops=flops,
        resources=resources,
        result_meta=result_meta,
        avg_epoch_time_sec=statistics.mean(train_times),
        avg_val_time_sec=statistics.mean(val_times),
        total_train_time_sec=sum(train_times),
        avg_samples_per_sec=statistics.mean(throughputs),
        median_samples_per_sec=statistics.median(throughputs),
        min_train_mse=min(train_mses),
        val_mse_std=statistics.pstdev(val_mses) if len(val_mses) > 1 else 0.0,
    )


def pct_change(new, base):
    if base == 0:
        return math.nan
    return (new - base) / base * 100.0


def ratio(num, den):
    if den == 0:
        return math.nan
    return num / den


def value_or_none(mapping, key):
    value = mapping.get(key)
    if value is None:
        return None
    return float(value)


def train_flops_per_sample(run):
    return value_or_none(run.flops, "train_flops_per_sample_est")


def forward_flops_per_sample(run):
    return value_or_none(run.flops, "forward_flops_per_sample")


def forward_macs_per_sample(run):
    return value_or_none(run.flops, "forward_macs_per_sample")


def estimated_total_train_flops(run):
    value = value_or_none(run.result_meta, "estimated_total_train_flops")
    if value is not None:
        return value
    per_sample = train_flops_per_sample(run)
    train_size = value_or_none(run.result_meta, "train_size")
    if per_sample is None or train_size is None:
        return None
    return per_sample * train_size * len(run.rows)


def achieved_tflops(run):
    value = value_or_none(run.result_meta, "estimated_achieved_tflops")
    if value is not None:
        return value
    total_flops = estimated_total_train_flops(run)
    if total_flops is None or run.total_train_time_sec == 0:
        return None
    return total_flops / run.total_train_time_sec / 1e12


def resource_value(run, key):
    return value_or_none(run.resources, key)


def table_row(run):
    train_gflops = train_flops_per_sample(run)
    if train_gflops is not None:
        train_gflops /= 1e9
    return {
        "tag": run.tag,
        "backend": run.backend,
        "best_epoch": run.best["epoch"],
        "best_val_mse": run.best["val_mse"],
        "final_val_mse": run.final["val_mse"],
        "avg_epoch_time_sec": run.avg_epoch_time_sec,
        "avg_samples_per_sec": run.avg_samples_per_sec,
        "train_flops_per_sample_g": train_gflops,
        "achieved_tflops": achieved_tflops(run),
        "avg_gpu_used_mb": resource_value(run, "avg_gpu_used_mb"),
        "max_gpu_used_mb": resource_value(run, "max_gpu_used_mb"),
        "max_process_rss_mb": resource_value(run, "max_process_rss_mb"),
    }


def format_float(value, digits):
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def format_mb(value):
    formatted = format_float(value, 1)
    if formatted == "n/a":
        return formatted
    return f"{formatted}MB"


def format_value(row, key):
    value = row[key]
    if key in {"tag", "backend"}:
        return str(value)
    if key == "best_epoch":
        return str(value)
    if key in {"best_val_mse", "final_val_mse"}:
        return format_float(value, 6)
    if key in {"avg_epoch_time_sec", "avg_samples_per_sec"}:
        return format_float(value, 2)
    if key in {"train_flops_per_sample_g", "achieved_tflops"}:
        return format_float(value, 3)
    return format_float(value, 1)


def print_table(runs):
    rows = [table_row(run) for run in runs]
    table = [[label for _, label in TABLE_FIELDS]]
    for row in rows:
        table.append([format_value(row, key) for key, _ in TABLE_FIELDS])

    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    sep = " | "
    rule = "-+-".join("-" * width for width in widths)

    print(sep.join(table[0][i].ljust(widths[i]) for i in range(len(widths))))
    print(rule)
    for line in table[1:]:
        print(sep.join(line[i].ljust(widths[i]) for i in range(len(widths))))


def print_completed(run):
    total_flops = estimated_total_train_flops(run)
    forward_gflops = forward_flops_per_sample(run)
    train_gflops = train_flops_per_sample(run)
    forward_gmacs = forward_macs_per_sample(run)
    if forward_gflops is not None:
        forward_gflops /= 1e9
    if train_gflops is not None:
        train_gflops /= 1e9
    if forward_gmacs is not None:
        forward_gmacs /= 1e9

    print(f"\nCompleted run={run.tag} backend={run.backend} ...")
    print(
        "best_epoch={best_epoch:02d} best_val_mse={best_mse:.6f} "
        "final_val_mse={final_mse:.6f} avg_epoch_time={epoch_time:.3f}s "
        "avg_throughput={throughput:.2f} samples/s".format(
            best_epoch=run.best["epoch"],
            best_mse=run.best["val_mse"],
            final_mse=run.final["val_mse"],
            epoch_time=run.avg_epoch_time_sec,
            throughput=run.avg_samples_per_sec,
        )
    )
    print(
        "flops forward_macs={macs}G forward_flops={forward}G "
        "train_flops={train}G/sample total_train={total}TFLOPs achieved={achieved}TFLOPS".format(
            macs=format_float(forward_gmacs, 3),
            forward=format_float(forward_gflops, 3),
            train=format_float(train_gflops, 3),
            total=format_float(None if total_flops is None else total_flops / 1e12, 3),
            achieved=format_float(achieved_tflops(run), 3),
        )
    )
    print(
        "resources avg_gpu={avg_gpu} max_gpu={max_gpu} avg_rss={avg_rss} "
        "max_rss={max_rss} torch_peak_alloc={torch_peak} cupy_pool_max={cupy_pool}".format(
            avg_gpu=format_mb(resource_value(run, "avg_gpu_used_mb")),
            max_gpu=format_mb(resource_value(run, "max_gpu_used_mb")),
            avg_rss=format_mb(resource_value(run, "avg_process_rss_mb")),
            max_rss=format_mb(resource_value(run, "max_process_rss_mb")),
            torch_peak=format_mb(resource_value(run, "torch_peak_allocated_mb")),
            cupy_pool=format_mb(resource_value(run, "max_cupy_pool_used_mb")),
        )
    )


def print_epoch_replay(run):
    print(f"\nEpoch replay run={run.tag} backend={run.backend}")
    for row in run.rows:
        print(
            "epoch={epoch:02d} train_time={train_time_sec:.3f}s "
            "throughput={train_samples_per_sec:.2f}/s train_mse={train_mse_sampled:.6f} "
            "val_mse={val_mse:.6f} val_rmse={val_rmse:.6f} val_mae={val_mae:.6f}".format(
                **row
            )
        )


def print_summary(run_a, run_b):
    speedup = pct_change(run_a.avg_samples_per_sec, run_b.avg_samples_per_sec)
    epoch_time_delta = pct_change(run_b.avg_epoch_time_sec, run_a.avg_epoch_time_sec)
    best_delta = pct_change(run_b.best["val_mse"], run_a.best["val_mse"])
    final_delta = pct_change(run_b.final["val_mse"], run_a.final["val_mse"])
    train_mse_delta = pct_change(run_b.final["train_mse_sampled"], run_a.final["train_mse_sampled"])
    gpu_delta = pct_change(resource_value(run_b, "max_gpu_used_mb"), resource_value(run_a, "max_gpu_used_mb"))
    rss_delta = pct_change(
        resource_value(run_b, "max_process_rss_mb"),
        resource_value(run_a, "max_process_rss_mb"),
    )
    achieved_delta = pct_change(achieved_tflops(run_b), achieved_tflops(run_a))

    print("\nSummary")
    print(
        "run=A backend={backend:<11} best_val_mse={best:.6f} final_val_mse={final:.6f} "
        "avg_throughput={throughput:.2f}/s max_gpu={gpu}".format(
            backend=run_a.backend,
            best=run_a.best["val_mse"],
            final=run_a.final["val_mse"],
            throughput=run_a.avg_samples_per_sec,
            gpu=format_mb(resource_value(run_a, "max_gpu_used_mb")),
        )
    )
    print(
        "run=B backend={backend:<11} best_val_mse={best:.6f} final_val_mse={final:.6f} "
        "avg_throughput={throughput:.2f}/s max_gpu={gpu}".format(
            backend=run_b.backend,
            best=run_b.best["val_mse"],
            final=run_b.final["val_mse"],
            throughput=run_b.avg_samples_per_sec,
            gpu=format_mb(resource_value(run_b, "max_gpu_used_mb")),
        )
    )
    print(f"B_vs_A best_val_mse_delta={best_delta:+.2f}% final_val_mse_delta={final_delta:+.2f}%")
    print(f"B_vs_A final_train_mse_delta={train_mse_delta:+.2f}%")
    print(f"A_vs_B throughput_speedup={speedup:+.2f}% ({ratio(run_a.avg_samples_per_sec, run_b.avg_samples_per_sec):.2f}x)")
    print(f"B_vs_A avg_epoch_time_delta={epoch_time_delta:+.2f}%")
    print(f"B_vs_A max_gpu_delta={gpu_delta:+.2f}% max_rss_delta={rss_delta:+.2f}%")
    print(f"B_vs_A achieved_tflops_delta={achieved_delta:+.2f}%")


def main():
    args = parse_args()
    run_a = build_report("A", args.label_a, args.run_a)
    run_b = build_report("B", args.label_b, args.run_b)
    runs = [run_a, run_b]

    print("DonkeyCar ResNet18 epoch-history comparison")
    print("Mode: replay completed experiment from CSV + summary resources")
    print(f"Run A CSV : {display_path(resolve_path(args.run_a))}")
    print(f"Run B CSV : {display_path(resolve_path(args.run_b))}")
    print("Resource source: summary.json results.<backend>.resources")
    print("FLOPs source   : summary.json/flops_estimate.json")

    for run in runs:
        print_completed(run)

    if args.show_epochs:
        for run in runs:
            print_epoch_replay(run)

    print("\nResult table")
    print_table(runs)
    print_summary(run_a, run_b)


if __name__ == "__main__":
    main()
