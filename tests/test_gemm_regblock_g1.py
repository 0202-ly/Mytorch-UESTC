"""G1 independent GEMM correctness + microbenchmark.

python -m tests.test_gemm_regblock_g1
python -m tests.test_gemm_regblock_g1 --bench
python -m tests.test_gemm_regblock_g1 --bench --course --iters 20
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import cupy as cp
from mytorch.cuda.gemm_regblock_g1 import gemm_regblock_g1

# M,N,K recorded from earlier ResNet18 CuPy vs shared32 benchmark.
SHAPES = [
    (1600,64,576), (64,576,1600), (1600,576,64),
    (30,512,4608), (512,4608,30), (30,4608,512),
    (400,128,1152), (128,1152,400),
    (100,256,2304), (256,2304,100),
]
COURSE_SHAPES = [(1024,1024,1024), (2048,2048,2048), (4096,4096,4096)]


def _rel_l2(actual, expected):
    delta = actual.astype(cp.float64) - expected.astype(cp.float64)
    return float(cp.linalg.norm(delta).get() / max(float(cp.linalg.norm(expected.astype(cp.float64)).get()), 1e-30))


def correctness():
    rng = cp.random.RandomState(2026)
    cases = [(8,8,8),(1,1,1),(3,5,7),(65,63,17),(79,75,33),(64,64,16),
             (30,512,4608),(1600,64,576),(64,576,1600)]
    print("[1] Numeric gate: G1 vs CuPy; small 8x8 also vs NumPy float64")
    for m,n,k in cases:
        a = rng.standard_normal((m,k)).astype(cp.float32)
        b = rng.standard_normal((k,n)).astype(cp.float32)
        got = gemm_regblock_g1(a,b)
        ref = a @ b
        cp.cuda.get_current_stream().synchronize()
        max_abs = float(cp.max(cp.abs(got-ref)).get())
        bad = int(cp.count_nonzero(~cp.isclose(got,ref,rtol=2e-3,atol=2e-3)).get())
        rel = _rel_l2(got,ref)
        print(f"  {m:5d}x{k:<5d} @ {k:5d}x{n:<5d} max_abs={max_abs:.3e} rel_l2={rel:.3e} bad={bad}/{m*n}")
        assert bad == 0, f"Incorrect GEMM for {(m,n,k)}"
        if (m,n,k)==(8,8,8):
            np_ref = cp.asnumpy(a).astype(np.float64) @ cp.asnumpy(b).astype(np.float64)
            np_err = float(np.max(np.abs(cp.asnumpy(got).astype(np.float64)-np_ref)))
            assert np_err < 1e-5, f"8x8 NumPy FP64 error too high: {np_err}"
    # Non-contiguous matrices, including transpose. Full wrapper must copy when needed.
    aa = rng.standard_normal((27,13)).astype(cp.float32)
    bb = rng.standard_normal((27,11)).astype(cp.float32)
    a, b = aa.T, bb
    assert not a.flags.c_contiguous
    got = gemm_regblock_g1(a, b)
    ref = a @ b
    assert bool(cp.allclose(got,ref,rtol=2e-3,atol=2e-3).get()), "Noncontiguous operand failure"
    print("  [PASS] transpose / noncontiguous input")
    print("  [PASS] independent GEMM numerical correctness")


def _optional_shared32():
    try:
        from mytorch.cuda_matmul import matmul_forward
        return lambda a,b: matmul_forward(a,b,cp,backend="shared32")
    except (ImportError, AttributeError) as e:
        print(f"  [SKIP] old shared32 import unavailable: {e}")
        return None


def _measure(call, warmup, iters, repeats):
    stream = cp.cuda.get_current_stream()
    for _ in range(warmup):
        _ = call()
    stream.synchronize()
    wall = []
    gpu = []
    for _ in range(repeats):
        s = cp.cuda.Event()
        e = cp.cuda.Event()
        stream.synchronize()
        t0 = time.perf_counter()
        s.record(stream)
        for i in range(iters):
            output = call()
        e.record(stream)
        e.synchronize()
        t1 = time.perf_counter()
        gpu.append(float(cp.cuda.get_elapsed_time(s,e))/iters)
        wall.append((t1-t0)*1e3/iters)
    return statistics.median(gpu), statistics.median(wall)


def benchmark(args):
    rng = cp.random.RandomState(2026)
    shapes = COURSE_SHAPES if args.course else SHAPES
    if args.shape:
        m,n,k = [int(v) for v in args.shape.split(',')]
        shapes = [(m,n,k)]
    old = _optional_shared32()
    rows = []
    print("\n[2] GEMM benchmark: (M,K) @ (K,N) => (M,N); GPU events and synchronized wall clock")
    print("    GEMM inputs C contiguous; wrapper output allocation INCLUDED in both arms")
    for m,n,k in shapes:
        a = rng.standard_normal((m,k)).astype(cp.float32)
        b = rng.standard_normal((k,n)).astype(cp.float32)
        results = {}
        for name, func in [("cupy",lambda: cp.matmul(a,b)),
                           ("reg64",lambda: gemm_regblock_g1(a,b)),
                           ("shared32",(lambda:old(a,b)) if old else None)]:
            if func is None:
                continue
            try:
                out = func()
                cp.cuda.get_current_stream().synchronize()
                assert bool(cp.allclose(out, a@b, rtol=2e-3, atol=2e-3).get())
                results[name] = _measure(func,args.warmup,args.iters,args.repeats)
            except (FileNotFoundError, AttributeError, RuntimeError) as err:
                if name == "shared32":
                    print(f"  [SKIP] shared32 not available for {m,n,k}: {err}")
                    old = None
                else:
                    raise
        cg,cw = results["cupy"]
        ng,nw = results["reg64"]
        sg,sw = results.get("shared32",(None,None))
        print(f"  M={m:5d} N={n:5d} K={k:5d} | CuPy={cw:.4f} ms Reg64={nw:.4f} ms "
              f"wall speedup={cw/nw:.3f}x | event speedup={cg/ng:.3f}x")
        rows.append({"m":m,"n":n,"k":k,"cupy_event_ms":cg,"reg64_event_ms":ng,
                     "shared32_event_ms":sg,"cupy_wall_ms":cw,"reg64_wall_ms":nw,
                     "shared32_wall_ms":sw,"cupy_over_reg64_wall":cw/nw,
                     "cupy_over_reg64_event":cg/ng})
    path = Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(f"  Saved: {path}")
    print("  Note: a per-shape microbenchmark win does not imply full ResNet18 speedup.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bench',action='store_true')
    p.add_argument('--course',action='store_true',help='1024/2048/4096 square course sizes; combine with --bench')
    p.add_argument('--shape',type=str,help='one M,N,K case, e.g. 1600,64,576')
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--iters',type=int,default=40)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--out',default='profile_reports/gemm_regblock_g1_bench.csv')
    args=p.parse_args()
    assert args.iters>0 and args.repeats>0 and args.warmup>=0
    print('GPU:',cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['name'])
    correctness()
    if args.bench:benchmark(args)


if __name__=='__main__':main()
