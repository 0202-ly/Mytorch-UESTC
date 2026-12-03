"""Benchmark ORIGINAL MyTorch CUDA GEMM (matmul_bench.dll) vs CuPy.

Run from project root:
    python -m tests.test_original_gemm_scaling --mode square
    python -m tests.test_original_gemm_scaling --mode both --impl shared32
    python -m tests.test_original_gemm_scaling --mode square --impl naive,shared16,shared32 --sizes 64,128,256,512

Does NOT import or benchmark gemm_regblock_g1. No production code changes.
GPU-event batch time includes GPU idle gaps between Python launches; this is a
wrapper-level stream timeline, NOT an isolated CUDA-kernel-only measurement.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# Explicit import so a missing CuPy installation gives a useful error.
try:
    import cupy as cp
except ImportError as e:
    raise SystemExit("CuPy is required: run from your CUDA-enabled donkey-env environment") from e

try:
    # ORIGINAL DLL backend: mytorch/cuda/matmul_bench.dll (NOT the newer G1).
    from mytorch.cuda_matmul import matmul_forward
except ImportError as e:
    raise SystemExit(
        "Cannot import mytorch.cuda_matmul.matmul_forward. Run this as "
        "`python -m tests.test_original_gemm_scaling` from your project root."
    ) from e

ORIGINAL_IMPLS = ("naive", "tiled16", "shared16", "tiled32", "shared32")
RESNET_SHAPES = [
    (1600, 64, 576), (64, 576, 1600), (1600, 576, 64),
    (30, 512, 4608), (512, 4608, 30), (30, 4608, 512),
    (400, 128, 1152), (128, 1152, 400),
    (100, 256, 2304), (256, 2304, 100),
]


def make_shapes(args):
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    if not sizes or any(s <= 0 for s in sizes):
        raise ValueError("--sizes must contain positive integers")
    shapes = []
    if args.mode in ("square", "both"):
        shapes.extend(("square", s, s, s) for s in dict.fromkeys(sizes))
    if args.mode in ("resnet", "both"):
        shapes.extend(("resnet", m, n, k) for m, n, k in RESNET_SHAPES)
    if args.mode == "custom":
        if not args.shape:
            raise ValueError("--mode custom requires --shape M,N,K")
        m, n, k = (int(s.strip()) for s in args.shape.split(","))
        if min(m, n, k) <= 0:
            raise ValueError("M,N,K must be positive")
        shapes = [("custom", m, n, k)]
    return shapes


def original_gemm(a, b, name):
    # Fail loudly on missing DLL/exports; never silently substitute CuPy.
    return matmul_forward(a, b, cp, backend=name)


def check_numerical(a, b, original, ref, rtol, atol):
    # These are not part of the measured region.
    diff = original.astype(cp.float64) - ref.astype(cp.float64)
    max_abs = float(cp.max(cp.abs(diff)).get())
    norm_ref = float(cp.linalg.norm(ref.astype(cp.float64)).get())
    norm_diff = float(cp.linalg.norm(diff).get())
    rel_l2 = norm_diff / max(norm_ref, 1e-30)
    bad = int(cp.count_nonzero(~cp.isclose(original, ref, rtol=rtol, atol=atol)).get())
    return {"max_abs_error": max_abs, "rel_l2_error": rel_l2,
            "bad_elements": bad, "elements": int(original.size)}


def bench_once(func, iterations):
    """Measure whole wrapper + allocation with synchronized wall and GPU events.

    GPU-event value is batch GPU-stream elapsed time; Python scheduling gaps may
    be included. Do not describe this as isolated kernel duration.
    """
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    ev0 = cp.cuda.Event()
    ev1 = cp.cuda.Event()
    t0 = time.perf_counter()
    ev0.record(stream)
    for _ in range(iterations):
        output = func()
    ev1.record(stream)
    ev1.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / iterations
    stream_ms = float(cp.cuda.get_elapsed_time(ev0, ev1)) / iterations
    # Keep output alive until the last event completes.
    del output
    return {"wall_ms": wall_ms, "gpu_event_batch_ms": stream_ms}


def warmup(func, steps):
    for _ in range(steps):
        output = func()
    cp.cuda.get_current_stream().synchronize()
    if steps:
        del output


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=4):
    return f"{value:.{digits}f}"


def build_table(rows, out_dir):
    headers = ["Group", "M", "N", "K", "Original", "CuPy ms", "Original ms",
               "Speedup x", "Max abs error", "Rel L2"]
    table = [headers]
    for x in rows:
        table.append([
            x["group"], str(x["M"]), str(x["N"]), str(x["K"]), x["implementation"],
            fmt(x["cupy_wall_ms"]), fmt(x["custom_wall_ms"]),
            fmt(x["speedup_wall"]), f'{x["max_abs_error"]:.3e}',
            f'{x["rel_l2_error"]:.3e}',
        ])
    widths = [max(len(str(row[i])) for row in table) for i in range(len(headers))]
    for i, row in enumerate(table):
        print("  " + "  ".join(str(t).ljust(widths[j]) for j, t in enumerate(row)))
        if i == 0:
            print("  " + "  ".join("-" * widths[j] for j in range(len(headers))))
    md = ["# 原始 MyTorch CUDA GEMM 与 CuPy 性能比较", "",
          "约定：Speedup = CuPy 耗时 / 自研 GEMM 耗时。大于 1 为自研更快；小于 1 为自研更慢。",
          "计时包含 Python 调用和输出缓冲区分配；GPU Event 为批量调用区间，非纯 Kernel 时间。", "",
          "| " + " | ".join(headers) + " |",
          "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in table[1:]:
        md.append("| " + " | ".join(row) + " |")
    md.extend(["", "所有数据由本机运行脚本后生成，未使用人工估计值。", ""])
    (out_dir / "gemm_comparison_table.md").write_text("\n".join(md), encoding="utf-8")


def generate_plots(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print("[WARNING] CSV/Markdown saved but PNG generation needs matplotlib. "
              "Install: python -m pip install matplotlib")
        return

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)

    for group, group_rows in groups.items():
        impls = list(dict.fromkeys(r["implementation"] for r in group_rows))
        dims = list(dict.fromkeys((r["M"], r["N"], r["K"]) for r in group_rows))
        dims = sorted(dims) if group == "square" else dims
        xs = list(range(len(dims))) if group != "square" else [d[0] for d in dims]
        xlabel = "Matrix size (M=N=K)" if group == "square" else "GEMM shape (M,N,K)"
        labels = [str(d[0]) for d in dims] if group == "square" else [f"{m},{n},{k}" for m,n,k in dims]
        index = {(r["M"],r["N"],r["K"],r["implementation"]):r for r in group_rows}
        # Figure 1 - latency. 1 plot / figure; don't combine as subplots.
        fig, ax = plt.subplots(figsize=(max(9, len(dims) * .95), 5.8))
        baseline = []
        for dims_ in dims:
            chosen = next(r for r in group_rows if (r["M"],r["N"],r["K"]) == dims_)
            baseline.append(chosen["cupy_wall_ms"])
        ax.plot(xs, baseline, marker="o", linewidth=2, label="CuPy matmul")
        for impl in impls:
            y = [index[(m,n,k,impl)]["custom_wall_ms"] for m,n,k in dims]
            ax.plot(xs, y, marker="o", linewidth=1.8, label=f"Original CUDA {impl}")
        if group == "square":
            ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=48 if group != "square" else 0, ha="right" if group != "square" else "center")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Synchronized wall time (ms/call, log scale)")
        ax.set_title(f"Original GEMM vs CuPy - {group} latency")
        ax.grid(alpha=.3, which="both")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"gemm_{group}_latency.png", dpi=190)
        plt.close(fig)

        # Figure 2 - speedup, >1 means original is faster.
        fig, ax = plt.subplots(figsize=(max(9, len(dims) * .95), 5.8))
        for impl in impls:
            y = [index[(m,n,k,impl)]["speedup_wall"] for m,n,k in dims]
            ax.plot(xs, y, marker="o", linewidth=1.8, label=f"Original CUDA {impl} / CuPy")
        ax.axhline(1.0, linewidth=1.5, linestyle="--", label="Break even (1x)")
        if group == "square":
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=48 if group != "square" else 0, ha="right" if group != "square" else "center")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Speedup = CuPy ms / Original GEMM ms")
        ax.set_title(f"Original GEMM vs CuPy - {group} relative performance")
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"gemm_{group}_speedup.png", dpi=190)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare ORIGINAL MyTorch matmul_bench.dll with CuPy; export tables and PNG plots")
    parser.add_argument("--mode", choices=("square","resnet","both","custom"), default="square")
    parser.add_argument("--sizes", default="64,128,256,512,1024,2048,4096", help="Square matrix sizes")
    parser.add_argument("--shape", help="For --mode custom: M,N,K (A is MxK; B is KxN)")
    parser.add_argument("--impl", default="shared32", help="Original implementations comma-separated: naive,tiled16,shared16,tiled32,shared32")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outdir", default="profile_reports/gemm_original_vs_cupy")
    args = parser.parse_args()
    if args.repeats <= 0 or args.iters <= 0 or args.warmup < 0:
        parser.error("Require --repeats > 0, --iters > 0, --warmup >= 0")
    if args.rtol < 0 or args.atol < 0:
        parser.error("Error tolerances must be nonnegative")
    impls = list(dict.fromkeys(s.strip().lower() for s in args.impl.split(",") if s.strip()))
    if not impls or any(impl not in ORIGINAL_IMPLS for impl in impls):
        parser.error(f"--impl must be comma-separated from {ORIGINAL_IMPLS}")
    shapes = make_shapes(args)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    name = props.get("name", b"GPU")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    print(f"GPU={name}; CuPy={cp.__version__}")
    print("Comparing mytorch.cuda_matmul (ORIGINAL matmul_bench.dll), NOT gemm_regblock_g1")
    print(f"Implementations={impls}; mode={args.mode}; {len(shapes)} shapes; warmup={args.warmup}, iters={args.iters}, repeats={args.repeats}")
    print("Wall timing includes wrapper + output allocation; event timing is batch GPU-stream timeline.")

    # Additional small-size numerical verification against high-precision NumPy.
    rng = cp.random.RandomState(args.seed)
    small_a = rng.standard_normal((8, 8)).astype(cp.float32)
    small_b = rng.standard_normal((8, 8)).astype(cp.float32)
    np_ref = cp.asnumpy(small_a).astype(np.float64) @ cp.asnumpy(small_b).astype(np.float64)
    for impl in impls:
        test = original_gemm(small_a, small_b, impl)
        cp.cuda.get_current_stream().synchronize()
        np_error = float(np.max(np.abs(cp.asnumpy(test).astype(np.float64) - np_ref)))
        print(f"[8x8] {impl:>8} max_abs vs NumPy FP64 = {np_error:.3e}")
        if not math.isfinite(np_error) or np_error >= 1e-5:
            raise RuntimeError(f"8x8 numerical gate FAILED for {impl}")

    summary_rows = []
    trial_rows = []
    for idx, (group,m,n,k) in enumerate(shapes, 1):
        print(f"\n[{idx}/{len(shapes)}] {group}: ({m},{k}) @ ({k},{n})")
        a = rng.standard_normal((m,k)).astype(cp.float32)
        b = rng.standard_normal((k,n)).astype(cp.float32)
        cupy_fn = lambda a=a,b=b: cp.matmul(a,b)
        reference = cupy_fn()
        cp.cuda.get_current_stream().synchronize()
        for impl in impls:
            candidate_fn = lambda a=a,b=b,impl=impl: original_gemm(a,b,impl)
            result = candidate_fn()
            cp.cuda.get_current_stream().synchronize()
            err = check_numerical(a,b,result,reference,args.rtol,args.atol)
            print(f"  Numerical {impl}: max_abs={err['max_abs_error']:.4e} relL2={err['rel_l2_error']:.4e} bad={err['bad_elements']}/{err['elements']}")
            if err["bad_elements"]:
                raise RuntimeError(f"Numerical gate FAILED for {impl} at (M,N,K)={(m,n,k)}; no timing is claimed")
            warmup(cupy_fn,args.warmup)
            warmup(candidate_fn,args.warmup)
            records = defaultdict(list)
            for rep in range(args.repeats):
                order = (("cupy",cupy_fn),(impl,candidate_fn)) if rep % 2 == 0 else ((impl,candidate_fn),("cupy",cupy_fn))
                for name_,fn in order:
                    measured = bench_once(fn,args.iters)
                    records[name_].append(measured)
                    trial_rows.append({"group":group,"M":m,"N":n,"K":k,"implementation":impl,
                                       "round":rep+1,"backend":name_,
                                       "wall_ms":measured["wall_ms"],"gpu_event_batch_ms":measured["gpu_event_batch_ms"]})
            cw = statistics.median(x["wall_ms"] for x in records["cupy"])
            sw = statistics.median(x["wall_ms"] for x in records[impl])
            cg = statistics.median(x["gpu_event_batch_ms"] for x in records["cupy"])
            sg = statistics.median(x["gpu_event_batch_ms"] for x in records[impl])
            paired_ratios = [records["cupy"][i]["wall_ms"] / records[impl][i]["wall_ms"] for i in range(args.repeats)]
            winner_count = sum(x > 1 for x in paired_ratios)
            entry = {"group":group,"M":m,"N":n,"K":k,"implementation":impl,
                     "cupy_wall_ms":cw,"custom_wall_ms":sw,
                     "speedup_wall":cw/sw,
                     "cupy_gpu_event_batch_ms":cg,"custom_gpu_event_batch_ms":sg,
                     "speedup_event_batch":cg/sg,
                     "median_paired_speedup_wall":statistics.median(paired_ratios),
                     "wins":winner_count,"repeats":args.repeats,
                     "max_abs_error":err["max_abs_error"],"rel_l2_error":err["rel_l2_error"],
                     "bad_elements":err["bad_elements"]}
            summary_rows.append(entry)
            print(f"  CuPy={cw:.4f} ms; original {impl}={sw:.4f} ms; "
                  f"speedup={cw/sw:.3f}x; wins={winner_count}/{args.repeats}")

    write_csv(out_dir / "gemm_comparison_summary.csv", summary_rows)
    write_csv(out_dir / "gemm_comparison_trials.csv", trial_rows)
    print("\n=== FINAL TABLE: original GEMM compared with CuPy ===")
    build_table(summary_rows,out_dir)
    generate_plots(summary_rows,out_dir)
    print(f"\n[DONE] Reports: {out_dir.resolve()}")
    print("    gemm_comparison_summary.csv  - Excel-friendly summary table")
    print("    gemm_comparison_trials.csv   - per-repeat measurements")
    print("    gemm_comparison_table.md    - Markdown table")
    print("    gemm_*_latency.png          - latency chart")
    print("    gemm_*_speedup.png          - speedup chart")
    print("Reminder: 1x is break-even; below 1x means original CUDA GEMM is SLOWER than CuPy.")


if __name__ == "__main__":
    main()
