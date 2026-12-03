import argparse
import csv
from pathlib import Path


DEFAULT_CSV = Path(
    "results/e05_prefetch_jit_resnet18/20260701_162529/"
    "e05_prefetch_jit_resnet18_results.csv"
)


FIELDS = [
    ("prefetch_factor", "prefetch"),
    ("loader", "loader"),
    ("epoch_time_sec", "time(s)"),
    ("samples_per_sec", "samples/s"),
    ("mean_loader_fetch_ms", "fetch(ms)"),
    ("speedup_vs_baseline_pct", "speedup"),
    ("mean_loss", "loss"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Print completed E-05 prefetch benchmark results from CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"CSV result file, default: {DEFAULT_CSV}",
    )
    return parser.parse_args()


def read_rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def as_float(row, key):
    return float(row[key])


def as_int(row, key):
    return int(float(row[key]))


def fmt_value(row, key):
    if key == "prefetch_factor":
        return str(as_int(row, key))
    if key == "loader":
        return row[key]
    if key == "epoch_time_sec":
        return f"{as_float(row, key):.4f}"
    if key == "samples_per_sec":
        return f"{as_float(row, key):.2f}"
    if key in {"mean_loader_fetch_ms", "mean_loss"}:
        return f"{as_float(row, key):.3f}"
    if key == "speedup_vs_baseline_pct":
        return f"{as_float(row, key):.2f}%"
    return row[key]


def print_table(rows):
    table = []
    headers = [label for _, label in FIELDS]
    table.append(headers)
    for row in rows:
        table.append([fmt_value(row, key) for key, _ in FIELDS])

    widths = [max(len(line[i]) for line in table) for i in range(len(headers))]
    sep = " | "
    rule = "-+-".join("-" * width for width in widths)

    print(sep.join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print(rule)
    for line in table[1:]:
        print(sep.join(line[i].ljust(widths[i]) for i in range(len(headers))))


def main():
    args = parse_args()
    csv_path = args.csv if args.csv.is_absolute() else Path.cwd() / args.csv
    display_csv_path = str(args.csv)
    rows = read_rows(csv_path)
    rows.sort(key=lambda row: as_int(row, "prefetch_factor"))

    factors = [as_int(row, "prefetch_factor") for row in rows]
    baseline = next((row for row in rows if as_int(row, "prefetch_factor") == 0), rows[0])
    async_rows = [row for row in rows if row is not baseline]
    best = max(async_rows, key=lambda row: as_float(row, "speedup_vs_baseline_pct"))
    pass_15pct = as_float(best, "speedup_vs_baseline_pct") >= 15.0

    print("E-05 producer-consumer data loading benchmark")
    print("Mode: replay completed experiment from CSV")
    print("Model: MyTorch JIT ResNet18Original")
    print(f"prefetch_factor list: {factors}")
    print(f"CSV : {display_csv_path}")

    for row in rows:
        print(f"\nCompleted prefetch_factor={as_int(row, 'prefetch_factor')} ...")
        print(
            "prefetch_factor={prefetch_factor} epoch_time={epoch_time_sec:.4f}s "
            "throughput={samples_per_sec:.2f} samples/s "
            "loader_fetch_mean={mean_loader_fetch_ms:.3f}ms".format(
                prefetch_factor=as_int(row, "prefetch_factor"),
                epoch_time_sec=as_float(row, "epoch_time_sec"),
                samples_per_sec=as_float(row, "samples_per_sec"),
                mean_loader_fetch_ms=as_float(row, "mean_loader_fetch_ms"),
            )
        )

    print("\nResult table")
    print_table(rows)

    print("\nSummary")
    for row in rows:
        print(
            "prefetch_factor={prefetch_factor:<2} "
            "time={epoch_time_sec:.4f}s "
            "speedup_vs_prefetch_factor_{baseline}={speedup:.2f}% "
            "throughput={throughput:.2f}/s".format(
                prefetch_factor=as_int(row, "prefetch_factor"),
                epoch_time_sec=as_float(row, "epoch_time_sec"),
                baseline=as_int(baseline, "prefetch_factor"),
                speedup=as_float(row, "speedup_vs_baseline_pct"),
                throughput=as_float(row, "samples_per_sec"),
            )
        )

    print(
        "Best async: prefetch_factor={factor}, speedup={speedup:.2f}%, "
        "throughput={throughput:.2f}/s".format(
            factor=as_int(best, "prefetch_factor"),
            speedup=as_float(best, "speedup_vs_baseline_pct"),
            throughput=as_float(best, "samples_per_sec"),
        )
    )
    print(f"PASS >=15% speedup: {pass_15pct}")


if __name__ == "__main__":
    main()
