"""MyTorch lesson 19: compare NumPy, CuPy, and 3 CUDA C++ MatMul variants.

All matrices: float32, row-major contiguous. Same seeded NumPy inputs.
Times: NumPy uses CPU perf_counter; CuPy/custom CUDA use CUDA events.
Host/device copies are timed separately (CPU wall-clock). Kernel-only timings
exclude allocations, H2D/D2H, verification, compilation, and Python startup.

Windows:
  1) nvcc -O2 -std=c++14 -shared matmul_bench_kernels.cu -o matmul_bench.dll
  2) python benchmark_matmul.py --quick
  3) python benchmark_matmul.py --full --repeat 3
  4) python benchmark_matmul.py --sizes 24x32x20 256 512 --compare-tile32
"""
from __future__ import annotations

import argparse
import csv
import json
import ctypes
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


METHODS = ["NumPy", "CuPy", "CUDA Naive", "CUDA Tiled", "CUDA Shared"]
CUDA_EXPORTS = {
    "CUDA Naive": "mt_matmul_naive_f32",
    "CUDA Tiled": "mt_matmul_tiled_f32",
    "CUDA Shared": "mt_matmul_shared16_f32",
    "CUDA Tiled32": "mt_matmul_tiled32_f32",
    "CUDA Shared32": "mt_matmul_shared32_f32",
}
BLOCKS = {
    "NumPy": "CPU", "CuPy": "cuBLAS",
    "CUDA Naive": "8x8", "CUDA Tiled": "16x16",
    "CUDA Shared": "16x16", "CUDA Tiled32": "32x32",
    "CUDA Shared32": "32x32",
}
SHARED_BYTES = {
    "NumPy": 0, "CuPy": "", "CUDA Naive": 0, "CUDA Tiled": 0,
    "CUDA Shared": 2 * 16 * 16 * 4,
    "CUDA Tiled32": 0,
    "CUDA Shared32": 2 * 32 * 32 * 4,
}
CSV_FIELDS = [
    "M", "K", "N", "dtype", "seed", "method", "block", "shared_bytes_per_block",
    "repeats", "warmup", "compute_ms_mean", "compute_ms_median",
    "compute_ms_min", "compute_ms_max", "speedup_vs_numpy",
    "speedup_vs_cupy", "h2d_ms_median", "d2h_ms_median",
    "max_abs_error", "max_rel_error", "passed", "compute_samples_ms",
]


def parse_shape(value: str) -> tuple[int, int, int]:
    """'256' means square 256x256 @ 256x256; '24x32x20' is M,K,N."""
    fields = value.lower().replace("×", "x").replace(",", "x").split("x")
    try:
        vals = [int(v.strip()) for v in fields]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid matrix size: {value!r}") from exc
    if len(vals) == 1:
        vals = vals * 3
    if len(vals) != 3 or min(vals) <= 0:
        raise argparse.ArgumentTypeError(
            f"Use a positive N or MxKxN, e.g. 256 or 24x32x20: {value!r}")
    return (vals[0], vals[1], vals[2])


class CudaLibrary:
    """ctypes loads a DLL that operates on CuPy GPU pointers, without copies."""

    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Cannot find {path}. Compile matmul_bench_kernels.cu "
                "with nvcc -shared in the directory containing this script.")
        self.dll = ctypes.CDLL(str(path.resolve()))
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        self.functions = {}
        for method, exported_name in CUDA_EXPORTS.items():
            fn = getattr(self.dll, exported_name)
            fn.argtypes = [ptr, ptr, ptr, integer, integer, integer, ptr]
            fn.restype = integer
            self.functions[method] = fn

    def launch(self, method: str, a, b, out, stream) -> None:
        # CuPy's GPU pointer is ndarray.data.ptr, not PyTorch data_ptr().
        m, k = a.shape
        k_b, n = b.shape
        if k != k_b or out.shape != (m, n):
            raise ValueError("Mismatched CUDA matmul shapes")
        if (a.dtype != np.float32 or b.dtype != np.float32
                or out.dtype != np.float32):
            raise ValueError("This CUDA DLL supports only float32")
        if not (a.flags.c_contiguous and b.flags.c_contiguous
                and out.flags.c_contiguous):
            raise ValueError("All CuPy arrays must be C-contiguous")
        error_code = self.functions[method](
            ctypes.c_void_p(a.data.ptr), ctypes.c_void_p(b.data.ptr),
            ctypes.c_void_p(out.data.ptr), m, n, k,
            ctypes.c_void_p(stream.ptr))
        if error_code != 0:
            try:
                reason = cp.cuda.runtime.getErrorString(error_code)
            except Exception:
                reason = f"CUDA error code {error_code}"
            raise RuntimeError(f"{method} failed to launch: {reason}")


def summary_ms(times: list[float]) -> dict[str, float]:
    return {
        "compute_ms_mean": statistics.mean(times),
        "compute_ms_median": statistics.median(times),
        "compute_ms_min": min(times),
        "compute_ms_max": max(times),
    }


def cpu_timing(op: Callable[[], None], repeat: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        op()
    result = []
    for _ in range(repeat):
        start = time.perf_counter()
        op()
        result.append((time.perf_counter() - start) * 1e3)
    return result


def gpu_timing(op: Callable[[], None], stream, repeat: int,
               warmup: int) -> list[float]:
    # One event pair per launch; no H2D/D2H. Host submission gaps may fall
    # inside this event window, especially for tiny kernels. This is not a
    # profiler's isolated kernel duration.
    for _ in range(warmup):
        op()
    stream.synchronize()
    result = []
    for _ in range(repeat):
        start = cp.cuda.Event()
        stop = cp.cuda.Event()
        start.record(stream)
        op()
        stop.record(stream)
        stop.synchronize()
        result.append(float(cp.cuda.get_elapsed_time(start, stop)))
    return result


def copy_timing(copy_op: Callable[[], None], stream,
                repeat: int) -> float:
    """Median transfer wall time (including API overhead; NOT a CUDA kernel)."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        copy_op()
        stream.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def errors(got: np.ndarray, reference: np.ndarray,
           atol: float, rtol: float) -> tuple[float, float, bool]:
    # Relative error is reported for inspection; pass/fail uses allclose,
    # since relative error is unstable when the reference is near zero.
    delta = np.abs(got - reference)
    max_abs = float(np.max(delta))
    max_rel = float(np.max(delta / np.maximum(np.abs(reference), 1.0e-6)))
    passed = bool(np.allclose(got, reference, atol=atol, rtol=rtol))
    return max_abs, max_rel, passed


def make_row(m: int, k: int, n: int, seed: int, method: str,
             times: list[float], h2d: float | None,
             d2h: float | None, error: tuple[float, float, bool],
             repeat: int, warmup: int) -> dict:
    row = {
        "M": m, "K": k, "N": n, "dtype": "float32", "seed": seed,
        "method": method, "block": BLOCKS[method],
        "shared_bytes_per_block": SHARED_BYTES[method],
        "repeats": repeat, "warmup": warmup,
        "h2d_ms_median": h2d if h2d is not None else "",
        "d2h_ms_median": d2h if d2h is not None else "",
        "max_abs_error": error[0], "max_rel_error": error[1],
        "passed": error[2], "speedup_vs_numpy": "", "speedup_vs_cupy": "",
        "compute_samples_ms": json.dumps(times),
    }
    row.update(summary_ms(times))
    return row


def benchmark_one(m: int, k: int, n: int, seed: int,
                  library: CudaLibrary, repeat: int, warmup: int,
                  atol: float, rtol: float, compare_tile32: bool,
                  order_seed=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    a_cpu = np.ascontiguousarray(rng.uniform(-0.25, 0.25, (m, k)), dtype=np.float32)
    b_cpu = np.ascontiguousarray(rng.uniform(-0.25, 0.25, (k, n)), dtype=np.float32)
    reference = np.empty((m, n), dtype=np.float32)

    # NumPy baseline: BLAS matmul on CPU, preallocated output, no transfers.
    cpu_samples = cpu_timing(lambda: np.matmul(a_cpu, b_cpu, out=reference),
                             repeat, warmup)
    rows = [make_row(m, k, n, seed, "NumPy", cpu_samples,
                     None, None, (0.0, 0.0, True), repeat, warmup)]

    # CuPy and all three default custom GPU methods use identical GPU-resident arrays.
    a_gpu = cp.empty((m, k), dtype=cp.float32)
    b_gpu = cp.empty((k, n), dtype=cp.float32)
    c_gpu = cp.empty((m, n), dtype=cp.float32)
    stream = cp.cuda.get_current_stream()

    def copy_inputs() -> None:
        a_gpu.set(a_cpu)
        b_gpu.set(b_cpu)

    h2d_ms = copy_timing(copy_inputs, stream, repeat)
    c_cpu = np.empty((m, n), dtype=np.float32)

    def copy_output() -> None:
        c_gpu.get(out=c_cpu)

    # Initialize the output before measuring D2H (do not copy uninitialized data).
    c_gpu.fill(0)
    stream.synchronize()
    # The D2H copy time is measured independently of kernel execution.
    d2h_ms = copy_timing(copy_output, stream, repeat)
    gpu_methods = METHODS[1:] + (
        ["CUDA Tiled32", "CUDA Shared32"] if compare_tile32 else [])
    if order_seed is not None:
        np.random.default_rng(order_seed).shuffle(gpu_methods)
    for method in gpu_methods:
        if method == "CuPy":
            launch = lambda: cp.matmul(a_gpu, b_gpu, out=c_gpu)
        else:
            launch = lambda method=method: library.launch(
                method, a_gpu, b_gpu, c_gpu, stream)

        samples = gpu_timing(launch, stream, repeat, warmup)
        # The final timed kernel has completed before copying the result.
        copy_output()
        error = errors(c_cpu, reference, atol, rtol)
        # PPT page 70 specifically requires max absolute error < 1e-5 for 8x8.
        if (m, k, n) == (8, 8, 8):
            error = (error[0], error[1], error[2] and error[0] < 1e-5)
        rows.append(make_row(m, k, n, seed, method, samples,
                             h2d_ms, d2h_ms, error, repeat, warmup))

    numpy_ms = rows[0]["compute_ms_median"]
    cupy_ms = next(row["compute_ms_median"] for row in rows if row["method"] == "CuPy")
    for row in rows:
        ms = row["compute_ms_median"]
        row["speedup_vs_numpy"] = numpy_ms / ms if ms > 0 else ""
        row["speedup_vs_cupy"] = cupy_ms / ms if ms > 0 else ""
    return rows


def plot_results(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("--plot requires matplotlib: python -m pip install matplotlib") from exc
    fig, ax = plt.subplots(figsize=(10, 5.5))
    all_shapes = list(dict.fromkeys((r["M"], r["K"], r["N"]) for r in rows))
    names = [str(m) if m == k == n else f"{m}x{k}x{n}" for m, k, n in all_shapes]
    for method in dict.fromkeys(r["method"] for r in rows):
        y = []
        for shape in all_shapes:
            selected = [r for r in rows
                        if (r["M"], r["K"], r["N"]) == shape and r["method"] == method]
            y.append(selected[0]["compute_ms_median"] if selected else float("nan"))
        ax.plot(range(len(names)), y, marker="o", label=method)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix shape (N or MxKxN)")
    ax.set_ylabel("Compute-only latency, CUDA events on GPU (ms, log scale)")
    ax.set_title("MyTorch MatMul: identical FP32 inputs, no data transfers in compute time")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument("--sizes", nargs="+", type=parse_shape,
                        help="Shapes: e.g. --sizes 8 24x32x20 256 512")
    shapes.add_argument("--full", action="store_true",
                        help="Course's 1024, 2048, 4096 square matrices; may be slow")
    shapes.add_argument("--quick", action="store_true",
                        help="Short correctness/performance smoke test (default)")
    parser.add_argument("--repeat", type=int, default=3,
                        help="Timing repetitions (default: 3)")
    parser.add_argument("--warmup", type=int, default=2,
                        help="Warmup repetitions excluded from timings (default: 2)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Fixed random seed used for every implementation")
    parser.add_argument("--atol", type=float, default=1e-5,
                        help="NumPy allclose absolute tolerance (default 1e-5)")
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="NumPy allclose relative tolerance (default 1e-4)")
    parser.add_argument("--compare-tile32", action="store_true",
                        help="Compare BOTH Output-Tiled and Shared at tile=16 vs tile=32 (two extra rows)")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).with_name("benchmark_matmul_results.csv"))
    parser.add_argument("--plot", action="store_true",
                        help="Also generate a PNG runtime comparison (needs matplotlib)")
    parser.add_argument("--library", type=Path, help="Use an independently rebuilt benchmark DLL")
    args = parser.parse_args()
    if args.repeat <= 0 or args.warmup < 0 or args.atol < 0 or args.rtol < 0:
        parser.error("--repeat must be positive; --warmup/--atol/--rtol nonnegative")
    if cp is None:
        print("ERROR: CuPy not installed. On CUDA 12.x use: python -m pip install cupy-cuda12x",
              file=sys.stderr)
        return 2
    try:
        gpu_count = cp.cuda.runtime.getDeviceCount()
        if gpu_count < 1:
            raise RuntimeError("No CUDA GPUs detected")
        library = CudaLibrary(args.library or Path(__file__).with_name(
            "matmul_bench.dll" if sys.platform == "win32" else "libmatmul_bench.so"))
    except Exception as exc:
        print(f"ERROR: CUDA library/device initialization failed: {exc}", file=sys.stderr)
        return 2

    requested = args.sizes if args.sizes is not None else (
        [(s, s, s) for s in (1024, 2048, 4096)] if args.full else
        [parse_shape(v) for v in ("8", "17x8x19", "17x19x19", "32", "256")]
    )
    try:
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = properties.get("name", "unknown")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
    except Exception:
        name = "unknown"
    print(f"GPU: {name}; CuPy: {cp.__version__}; NumPy: {np.__version__}")
    print(f"float32, seed={args.seed}, repeats={args.repeat}, warmup={args.warmup}, "
          f"allclose(atol={args.atol:g}, rtol={args.rtol:g})")
    print("Compute time: CPU perf_counter (NumPy); CUDA events (all GPU). H2D/D2H separate.")
    print("PPT methods: NumPy, CuPy, CUDA Basic (8x8), Output-Tiled (16x16), Shared (16x16).")
    print("Relative error: max |GPU-NumPy|/max(|NumPy|, 1e-6).")
    all_rows = []
    failed = False
    for m, k, n in requested:
        print(f"\n=== A={m}x{k}, B={k}x{n}, C={m}x{n} ===", flush=True)
        try:
            rows = benchmark_one(m, k, n, args.seed, library, args.repeat,
                                 args.warmup, args.atol, args.rtol,
                                 args.compare_tile32)
        except Exception as exc:
            print(f"ERROR on shape {m}x{k}x{n}: {exc}", file=sys.stderr)
            return 2
        print(f"{'Method':<16} {'Mean ms':>12} {'Median ms':>12} "
              f"{'vs CuPy':>9} {'Max abs':>12} {'Max rel':>12} {'Check':>6}")
        for row in rows:
            if not row["passed"]:
                failed = True
            print(f"{row['method']:<16} {row['compute_ms_mean']:>12.4f} "
                  f"{row['compute_ms_median']:>12.4f} "
                  f"{row['speedup_vs_cupy']:>9.2f}x "
                  f"{row['max_abs_error']:>12.4g} "
                  f"{row['max_rel_error']:>12.4g} "
                  f"{'PASS' if row['passed'] else 'FAIL':>6}")
        print(f"Input H2D median: {rows[1]['h2d_ms_median']:.3f} ms; "
              f"Output D2H median: {rows[1]['d2h_ms_median']:.3f} ms "
              "(wall-clock, separate from compute)")
        all_rows.extend(rows)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCSV saved: {args.csv.resolve()}")
    if args.plot:
        png = args.csv.with_name(args.csv.stem + "_times.png")
        plot_results(all_rows, png)
        print(f"Chart saved: {png.resolve()}")
    if failed:
        print("FAIL: Some GPU results differ from NumPy beyond tolerance.")
        return 1
    print("PASS: All GPU implementations agree with NumPy within the stated tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
