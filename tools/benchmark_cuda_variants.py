"""Repeat lesson-19 comparisons and persist the best implementation per shape."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from mytorch.cuda import benchmark_matmul as bench


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_best(rows):
    valid = [r for r in rows if r['passed']]
    if not valid:
        raise ValueError('No correct candidate')
    best = min(valid, key=lambda r:r['compute_ms_median'])
    near = [r['method'] for r in valid if r['compute_ms_median'] <= best['compute_ms_median']*1.05]
    return best, near


def summarize_ncu(out):
    results = []
    for size in (1024,2048,4096):
        with (out/f'ncu_{size}_raw.csv').open(encoding='utf-8-sig') as f:
            raw = [r for r in csv.DictReader(f) if r.get('ID')]
        with (out/f'ncu_{size}_details.csv').open(encoding='utf-8-sig') as f:
            details = list(csv.DictReader(f))
        if len(raw) != 5:
            raise ValueError(f'Expected five kernels at {size}, got {len(raw)}')
        for r in raw:
            name, block = r['Kernel Name'], r['Block Size'].replace(' ', '')
            if 'naive' in name:
                method = 'CUDA Naive'
            elif 'shared' in name:
                method = 'CUDA Shared32' if '<32>' in name else 'CUDA Shared'
            else:
                method = 'CUDA Tiled32' if block.startswith('(32,') else 'CUDA Tiled'
            metrics = {d['Metric Name']:d['Metric Value'] for d in details if d.get('ID')==r['ID']}
            results.append(dict(size=size,method=method,block=block,
                dram_read_bytes=r['dram__bytes_read.sum'],dram_write_bytes=r['dram__bytes_write.sum'],
                dram_throughput_pct=metrics.get('DRAM Throughput',''),
                memory_throughput_pct=metrics.get('Memory Throughput',''),
                sm_throughput_pct=metrics.get('Compute (SM) Throughput',''),
                issued_warp_per_scheduler=metrics.get('Issued Warp Per Scheduler','')))
    write_csv(out/'ncu_summary.csv', results)
    with (out/'REPORT.md').open('a',encoding='utf-8') as report:
        report.write('\n## Nsight Compute 硬件证据\n\n三档共 15 个 kernel 实测成功。见 ncu_summary.csv 和原始 ncu_*_raw/details.csv。'
            'DRAM 读写字节数是硬件计数器值，不能等同于源码逻辑读取量；缓存会改变它们。'
            'Issued Warp Per Scheduler 为每调度器每周期发射 warp 数，不是百分比。'
            '共享内存不保证 DRAM 字节数一定按 TILE 倍数下降。\n')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'output/cuda_variants')
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--sizes', nargs='+', type=bench.parse_shape, default=[(n,n,n) for n in (8,32,128,256,512,1024,2048,4096)])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--repeat', type=int, default=10)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--ncu', default='C:/Program Files/NVIDIA Corporation/Nsight Compute 2024.3.0/target/windows-desktop-win7-x64/ncu.exe')
    args = p.parse_args()
    if min(args.rounds,args.repeat) <= 0 or args.warmup < 0:
        p.error('rounds/repeat must be positive and warmup nonnegative')
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'measurements.csv').exists():
        raise FileExistsError('Choose a new output directory; measurements.csv already exists')
    library = bench.CudaLibrary(args.library.absolute())
    props = bench.cp.cuda.runtime.getDeviceProperties(0)
    metadata = dict(gpu=props['name'].decode(), numpy=bench.np.__version__, cupy=bench.cp.__version__,
        seed=2026, rounds=args.rounds, repeat=args.repeat, warmup=args.warmup,
        library=str(args.library.absolute()), library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'mytorch/cuda/matmul_bench_kernels.cu').read_bytes()).hexdigest(),
        policy='Correct candidates only; median of round medians; within 5 percent is near-tie, not statistical significance',
        timing='CUDA event windows may include host submission gaps; transfers recorded separately',
        atol=1e-5, rtol=1e-4)
    (out/'environment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    all_rows = []
    for round_id in range(args.rounds):
        shapes = list(args.sizes)
        bench.np.random.default_rng(2026+round_id).shuffle(shapes)
        for m,k,n in shapes:
            print(f'Round {round_id+1}: {m}x{k}x{n}', flush=True)
            rows = bench.benchmark_one(m,k,n,2026,library,args.repeat,args.warmup,1e-5,1e-4,True,
                                       order_seed=2026+round_id)
            all_rows.extend(dict(round=round_id+1, **row) for row in rows)
            write_csv(out/'measurements.csv', all_rows)
    aggregates, winners = [], []
    for m,k,n in args.sizes:
        group = []
        for method in bench.METHODS+['CUDA Tiled32','CUDA Shared32']:
            runs = [r for r in all_rows if (r['M'],r['K'],r['N'],r['method'])==(m,k,n,method)]
            row = dict(runs[0]); row.pop('round')
            samples = [x for r in runs for x in json.loads(r['compute_samples_ms'])]
            row.update(compute_ms_median=statistics.median(r['compute_ms_median'] for r in runs),
                compute_ms_mean=statistics.mean(samples), compute_ms_min=min(samples),compute_ms_max=max(samples),
                compute_samples_ms=json.dumps(samples), passed=all(r['passed'] for r in runs),
                max_abs_error=max(r['max_abs_error'] for r in runs),max_rel_error=max(r['max_rel_error'] for r in runs),
                h2d_ms_median=statistics.median(r['h2d_ms_median'] for r in runs) if method!='NumPy' else '',
                d2h_ms_median=statistics.median(r['d2h_ms_median'] for r in runs) if method!='NumPy' else '')
            group.append(row)
        cpu = next(r['compute_ms_median'] for r in group if r['method']=='NumPy')
        gpu = next(r['compute_ms_median'] for r in group if r['method']=='CuPy')
        for row in group:
            row.update(speedup_vs_numpy=cpu/row['compute_ms_median'], speedup_vs_cupy=gpu/row['compute_ms_median'])
        aggregates.extend(group)
        base, near_base = select_best([r for r in group if r['method'] in bench.METHODS[2:]])
        cuda, near_cuda = select_best([r for r in group if r['method'].startswith('CUDA')])
        gpu_best, near_gpu = select_best([r for r in group if r['method']!='NumPy'])
        any_best, _ = select_best(group)
        winners.append(dict(M=m,K=k,N=n,three_version_best=base['method'],three_version_ms=base['compute_ms_median'],
            cuda_best=cuda['method'],cuda_ms=cuda['compute_ms_median'],cuda_near_ties=';'.join(near_cuda),
            gpu_best=gpu_best['method'],gpu_ms=gpu_best['compute_ms_median'],gpu_near_ties=';'.join(near_gpu),
            all_best=any_best['method'],all_ms=any_best['compute_ms_median'],cuda_speedup_vs_cupy=cuda['speedup_vs_cupy']))
    write_csv(out/'aggregate.csv', aggregates)
    write_csv(out/'best_by_size.csv', winners)
    bench.plot_results(aggregates, out/'times.png')
    report = ['# CUDA 三种实现规模对比', '',
        '固定 FP32 输入与 seed=2026；3 类 CUDA 实现均已有源码，本实验额外比较 TILE16/32。',
        f'{args.rounds} 轮，每方法每轮预热 {args.warmup} 次、测量 {args.repeat} 次；打乱规模与 GPU 方法顺序。',
        '最优采用正确性通过后的“各轮中位数的中位数”；5% 内列为接近，不意味着统计显著。',
        'GPU Event 窗口可能含主机提交空隙，尤其小规模；不将微小差距解释为纯 kernel 优势。', '',
        '| M=K=N/形状 | 三版最优（16 tile） | ms | 自写含32最优 | ms | GPU总体最优 | ms |',
        '|---|---|---:|---|---:|---|---:|']
    for r in winners:
        report.append(f"|{r['M']}x{r['K']}x{r['N']}|{r['three_version_best']}|{r['three_version_ms']:.6f}|{r['cuda_best']}|{r['cuda_ms']:.6f}|{r['gpu_best']}|{r['gpu_ms']:.6f}|")
    report += ['', '基础版使用 8x8 block，输出分块版使用 16x16/32x32 block，两者均直接读取全局内存；仅 block 几何不同，不声称有输入复用。共享内存版显式缓存 A/B tile，分别用 2 KiB / 8 KiB 每 block。',
        '误差标准：allclose(atol=1e-5, rtol=1e-4)，8x8 另外要求最大绝对误差 <1e-5。大矩阵 PASS 不等于每个元素的绝对误差都小于1e-5。',
        'NumPy/CuPy/自写的比较均不含 H2D/D2H；CPU 最优不代表 GPU 驻留数据应该来回拷贝。',
        '结果只针对当前 GPU、FP32、连续矩阵和测试规模；不自动更改框架 GEMM 路由，不能推广到所有 Conv2d 形状。',
        'measurements.csv 保存每轮及单次样本，aggregate.csv 保存耗时/误差/传输与加速比，best_by_size.csv 保存具体选择及近似并列候选。']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    if not all(r['passed'] for r in aggregates):
        raise RuntimeError('Correctness failed; see measurements.csv')
    if args.profile:
        for size in (1024,2048,4096):
            print('Nsight Compute:',size,flush=True)
            prefix = out/f'ncu_{size}'
            cmd = [args.ncu,'--kernel-name','regex:matmul_.*_kernel','--launch-count','5',
                '--section','SpeedOfLight','--section','MemoryWorkloadAnalysis','--section','SchedulerStats',
                '--metrics','dram__bytes_read.sum,dram__bytes_write.sum','--export',str(prefix),
                sys.executable,str(ROOT/'mytorch/cuda/benchmark_matmul.py'),'--sizes',str(size),
                '--repeat','1','--warmup','0','--compare-tile32','--library',str(args.library.absolute()),
                '--csv',str(out/f'profiler_timing_NOT_BASELINE_{size}.csv')]
            with (out/f'ncu_{size}.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            for page in ('details','raw'):
                with (out/f'ncu_{size}_{page}.csv').open('w',encoding='utf-8') as log:
                    subprocess.run([args.ncu,'--import',str(prefix)+'.ncu-rep','--page',page,'--csv'],stdout=log,check=True)
        summarize_ncu(out)
    print('DONE:',out,flush=True)


if __name__=='__main__':
    main()
