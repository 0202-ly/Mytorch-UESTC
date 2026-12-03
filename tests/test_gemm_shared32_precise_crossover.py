"""Precise square-GEMM crossover: original MyTorch shared32 vs CuPy.

For reproducibility, use the same path as the earlier square GEMM benchmark:
  mytorch.cuda_matmul.matmul_forward(a,b,cp,backend='shared32')
  cp.matmul(a,b)

This measures synchronized wrapper+output-allocation wall time, not bare kernel time.
It runs exclusively on the user's CUDA GPU; it does not change production files.

From project root:
  python -m tests.test_gemm_shared32_precise_crossover --scan adaptive
  python -m tests.test_gemm_shared32_precise_crossover --scan exhaustive --repeats 11 --iters 40
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError as exc:
    raise SystemExit('CuPy not found. Run inside your CUDA-enabled donkey-env.') from exc
try:
    from mytorch.cuda_matmul import matmul_forward
except ImportError as exc:
    raise SystemExit('Run from MyTorch project root; cannot import mytorch.cuda_matmul.') from exc


def sync():
    cp.cuda.get_current_stream().synchronize()


def warmup(fn, n):
    for _ in range(n):
        result = fn()
    sync()
    if n:
        del result


def measure(fn, iters):
    """Same measurement scope as original_scaling: synchronized batch wall+event.

    Event batch includes idle time between Python launches, NOT pure kernel time.
    """
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    start = time.perf_counter()
    ev0.record(stream)
    for _ in range(iters):
        output = fn()
    ev1.record(stream)
    ev1.synchronize()
    elapsed = (time.perf_counter()-start)*1000.0/iters
    gpu_event = float(cp.cuda.get_elapsed_time(ev0, ev1))/iters
    del output
    return elapsed, gpu_event


def numeric_check(actual, ref, rtol, atol):
    sync()
    delta = actual.astype(cp.float64)-ref.astype(cp.float64)
    max_abs = float(cp.max(cp.abs(delta)).get())
    ref_norm = float(cp.linalg.norm(ref.astype(cp.float64)).get())
    rel_l2 = float(cp.linalg.norm(delta).get()) / max(ref_norm, 1e-30)
    bad = int(cp.count_nonzero(~cp.isclose(actual, ref, rtol=rtol, atol=atol)).get())
    return max_abs, rel_l2, bad


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def classify(median_ratio, wins, repeats, margin):
    """Conservative classification based on paired repeats plus effect size."""
    needed = math.ceil(0.8*repeats)
    if wins>=needed and median_ratio >= 1+margin:
        return 'CUDA_FASTER'
    if repeats-wins>=needed and median_ratio <= 1/(1+margin):
        return 'CUPY_FASTER'
    return 'INCONCLUSIVE'


def benchmark_n(n, args, phase, trial_rows, seed):
    # Both methods receive exactly the same inputs. Creation/checks are untimed.
    rng = cp.random.RandomState(seed)
    a=rng.standard_normal((n,n)).astype(cp.float32)
    b=rng.standard_normal((n,n)).astype(cp.float32)
    assert a.flags.c_contiguous and b.flags.c_contiguous
    cupy_fn = lambda: cp.matmul(a,b)
    custom_fn = lambda: matmul_forward(a,b,cp,backend='shared32')
    ref=cupy_fn()
    got=custom_fn()  # Explicit 'shared32': missing DLL/symbol MUST fail.
    max_abs,rel_l2,bad=numeric_check(got,ref,args.rtol,args.atol)
    if bad or not (math.isfinite(max_abs) and math.isfinite(rel_l2)):
        raise RuntimeError(f'Numerical gate FAILED at N={n}, bad={bad}, max_abs={max_abs}, rel_l2={rel_l2}')
    warmup(cupy_fn,args.warmup)
    warmup(custom_fn,args.warmup)
    # Historical benchmark uses AB/BA alternating inside each size.
    old_wall=[]; new_wall=[]; old_event=[]; new_event=[]; ratios=[]
    for rep in range(args.repeats):
        order=(('cupy',cupy_fn),('shared32',custom_fn)) if rep%2==0 else (('shared32',custom_fn),('cupy',cupy_fn))
        record={}
        for name,fn in order:
            wall,event = measure(fn,args.iters)
            record[name]=(wall,event)
            trial_rows.append(dict(phase=phase,N=n,M=n,K=n,round=rep+1,backend=name,
                                   wall_ms=wall,gpu_event_batch_ms=event))
        c,e1=record['cupy']; s,e2=record['shared32']
        old_wall.append(c);new_wall.append(s)
        old_event.append(e1);new_event.append(e2)
        ratios.append(c/s)
    med_c=statistics.median(old_wall)
    med_s=statistics.median(new_wall)
    med_pair=statistics.median(ratios)
    wins=sum(x>1.0 for x in ratios)
    result=dict(phase=phase,N=n,M=n,K=n,impl='shared32',
                cupy_wall_ms_median=med_c,shared32_wall_ms_median=med_s,
                ratio_of_medians=med_c/med_s,paired_speedup_median=med_pair,
                cupy_event_batch_ms_median=statistics.median(old_event),
                shared32_event_batch_ms_median=statistics.median(new_event),
                wins_shared32=wins,repeats=args.repeats,
                decision=classify(med_pair,wins,args.repeats,args.margin),
                max_abs_error=max_abs,relative_l2_error=rel_l2,bad_elements=bad)
    print(f'  {phase:6s} N={n:3d}: CuPy={med_c:.5f}ms  shared32={med_s:.5f}ms  '
          f'paired={med_pair:.4f}x  wins={wins}/{args.repeats}  [{result["decision"]}]',flush=True)
    return result


def adaptive_targets(coarse, low, high, pad):
    """Refine every adjacent coarse pair that differs or is inconclusive.

    Cannot guarantee absence of hidden off-grid crossings; exhaustive does.
    """
    targets=set()
    for left,right in zip(coarse,coarse[1:]):
        if left['decision']!=right['decision'] or 'INCONCLUSIVE' in (left['decision'],right['decision']):
            lo=max(low,left['N']-pad)
            hi=min(high,right['N']+pad)
            targets.update(range(lo,hi+1))
    return sorted(targets-{r['N'] for r in coarse})


def transition_analysis(rows, low, high, exhaustive):
    ordered=sorted(rows,key=lambda x:x['N'])
    seq=[]
    for r in ordered:
        seq.append((r['N'],r['decision']))
    transitions=[]
    for a,b in zip(ordered,ordered[1:]):
        if a['decision'] != b['decision']:
            transitions.append(dict(from_n=a['N'],to_n=b['N'],from_label=a['decision'],
                                    to_label=b['decision'],adjacent_sizes=(b['N']-a['N']==1)))
    # All observed stable CUDA -> stable CuPy switches for adjacent sizes.
    direct=[x for x in transitions if x['adjacent_sizes'] and x['from_label']=='CUDA_FASTER' and x['to_label']=='CUPY_FASTER']
    ambiguous=[r['N'] for r in ordered if r['decision']=='INCONCLUSIVE']
    warnings=[]
    if ambiguous:
        warnings.append('INCONCLUSIVE sizes exist; classify these as a transition REGION, not a precise point.')
    if not exhaustive:
        warnings.append('Adaptive scan does NOT test every integer N: an off-grid reversal may be missed. Run --scan exhaustive for exhaustive discrete crossover search.')
    if len(direct)!=1:
        warnings.append(f'Observed {len(direct)} direct adjacent stable CUDA->CuPy switches; do not claim a unique exact crossover without further investigation.')
    if any(x['decision']=='CUDA_FASTER' for x in ordered if x['N']>=512) or any(x['decision']=='CUPY_FASTER' for x in ordered if x['N']<=256):
        warnings.append('Endpoint behavior contradicts initial wide-grid assumption; inspect raw CSV.')
    return dict(direct_adjacent_cuda_to_cupy=direct,all_label_changes=transitions,
                inconclusive_sizes=ambiguous,warnings=warnings,
                fully_scanned_integer_range=exhaustive,
                tested_sizes=len(ordered))


def make_plot(rows,out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[WARN] matplotlib unavailable: CSV and Markdown saved, PNG omitted')
        return
    rows=sorted(rows,key=lambda r:r['N'])
    x=[r['N'] for r in rows]
    cu=[r['cupy_wall_ms_median'] for r in rows]
    sh=[r['shared32_wall_ms_median'] for r in rows]
    speed=[r['paired_speedup_median'] for r in rows]
    fig,ax=plt.subplots(figsize=(11,5))
    ax.plot(x,cu,marker='.',label='CuPy matmul',linewidth=1.6)
    ax.plot(x,sh,marker='.',label='MyTorch CUDA shared32',linewidth=1.6)
    ax.set(title='GEMM crossover: synchronized wall ms/call',xlabel='Square N (A: N x N, B: N x N)',ylabel='Milliseconds per call')
    ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(out/'gemm_precise_latency.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    ax.plot(x,speed,marker='.',linewidth=1.6,label='Paired median (CuPy ms / shared32 ms)')
    ax.axhline(1,color='gray',linestyle='--',label='Break-even (1x)')
    ax.set(title='GEMM crossover: paired speedup',xlabel='Square N',ylabel='Ratio (>1: CUDA faster)')
    ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(out/'gemm_precise_speedup.png',dpi=180);plt.close(fig)


def report(rows,transition,args,out):
    lines=['# MyTorch shared32 vs CuPy: 精确性能临界规模测试','',
           '## 口径',
           '- 同原始脚本：FP32 方阵 `A=(N,N) @ B=(N,N)`；`shared32` 调用原有 `mytorch.cuda_matmul.matmul_forward` 和 `matmul_bench.dll`，非 G1。',
           '- 性能：CUDA 同步的 Python wrapper + 输出数组分配 + GPU 执行完整调用，**不是单纯的 Kernel 时间**。',
           '- `speedup = CuPy / shared32`，大于 1 为 CUDA 快。用各轮配对加速比的中位数分类。',
           f'- `--scan={args.scan}`，范围 {args.low}..{args.high}，每档 warmup={args.warmup}、iterations={args.iters}、repeats={args.repeats}。',
           f'- 稳定胜出要求：至少 80% 配对轮次同方向且效应超过 {args.margin*100:.1f}% ，否则为 INCONCLUSIVE。',
           '- CUDA 线程分块和 CuPy 库算法选路可能产生多个局部交叉，不保证唯一全局临界。',
           '', '## 测量结果', '',
           '|N|CuPy ms|shared32 ms|配对中位加速比|CUDA 胜出轮次|分类|最大绝对误差|',
           '|---:|---:|---:|---:|---:|---|---:|']
    for r in sorted(rows,key=lambda q:q['N']):
        lines.append(f'|{r["N"]}|{r["cupy_wall_ms_median"]:.5f}|{r["shared32_wall_ms_median"]:.5f}|'
                     f'{r["paired_speedup_median"]:.4f}×|{r["wins_shared32"]}/{r["repeats"]}|'
                     f'{r["decision"]}|{r["max_abs_error"]:.2e}|')
    lines.extend(['','## 临界点判断',''])
    matches=transition['direct_adjacent_cuda_to_cupy']
    if matches:
        for t in matches:
            lines.append(f'- 观测到相邻规模 N={t["from_n"]} (CUDA 稳定更快) -> N={t["to_n"]} (CuPy 稳定更快)。')
    else:
        lines.append('- 未观测到相邻整数规模的稳定 CUDA->CuPy 直接翻转；可能存在不确定带或多个交叉。')
    if transition['inconclusive_sizes']:
        lines.append(f'- 不确定规模 N={transition["inconclusive_sizes"]}。')
    for warning in transition['warnings']:
        lines.append('- **注意：** '+warning)
    lines.extend(['','`gemm_precise_summary.csv` 和 `gemm_precise_trials.csv` 为原始证据；'
                  '严谨的 PPT 结论应写“在本显卡/当前驱动/CuPy 版本/本计时口径下，观测到……”而非宣称硬件普适阈值。'])
    (out/'gemm_precise_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan',choices=('adaptive','exhaustive','coarse'),default='adaptive',
                   help='adaptive: coarse + local integer refinement; exhaustive: EVERY integer N; coarse: quick scout')
    p.add_argument('--low',type=int,default=256)
    p.add_argument('--high',type=int,default=512)
    p.add_argument('--coarse-step',type=int,default=16)
    p.add_argument('--refine-pad',type=int,default=8)
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--iters',type=int,default=30)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--margin',type=float,default=.03,help='Conservative meaningful gap; default 3%%')
    p.add_argument('--rtol',type=float,default=2e-3)
    p.add_argument('--atol',type=float,default=2e-3)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--outdir',default='profile_reports/gemm_precise_crossover')
    args=p.parse_args()
    if args.low<=0 or args.high<args.low or min(args.coarse_step,args.iters,args.repeats)<=0 or min(args.refine_pad,args.warmup)<0:
        p.error('Invalid positive interval / iterations / repeats / steps')
    if not 0<=args.margin<1 or min(args.rtol,args.atol)<0:
        p.error('Invalid margin/rtol/atol')
    # Catch early use of wrong DLL / kernel path.
    import mytorch.cuda_matmul as gemm_module
    dll_file=getattr(gemm_module,'_DLL_PATH',None)
    if dll_file is not None and not Path(dll_file).is_file():
        raise FileNotFoundError(f'Original matmul_bench.dll missing: {dll_file}')
    dev=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    name=dev.get('name',b'GPU')
    if isinstance(name,bytes):name=name.decode('utf-8','replace')
    print(f'GPU={name}; CuPy={cp.__version__}; backend=shared32 (ORIGINAL DLL)')
    print(f'Comparing square GEMM for N={args.low}..{args.high}, scan={args.scan}, reps={args.repeats}, iters={args.iters}, warmup={args.warmup}')
    print('Wall ms includes wrapper/allocations. No GPU result is fabricated.\n',flush=True)
    out=Path(args.outdir)
    out.mkdir(parents=True,exist_ok=True)
    trials=[]; results={}
    if args.scan=='exhaustive':
        coarse_ns=list(range(args.low,args.high+1))
        phase='full'
    else:
        coarse_ns=sorted(set([args.low,args.high]+list(range(args.low,args.high+1,args.coarse_step))))
        phase='coarse'
    for n in coarse_ns:
        results[n]=benchmark_n(n,args,phase,trials,args.seed+n)
    if args.scan=='adaptive':
        targets=adaptive_targets([results[n] for n in coarse_ns],args.low,args.high,args.refine_pad)
        print(f'\n[refine] {len(targets)} untested integer sizes in suspicious intervals',flush=True)
        if not targets:
            print('No suspicious coarse intervals; for a guaranteed all-integer scan use --scan exhaustive',flush=True)
        for n in targets:
            results[n]=benchmark_n(n,args,'refine',trials,args.seed+n)
    ordered=[results[n] for n in sorted(results)]
    transition=transition_analysis(ordered,args.low,args.high,args.scan=='exhaustive')
    write_csv(out/'gemm_precise_summary.csv',ordered)
    write_csv(out/'gemm_precise_trials.csv',trials)
    (out/'gemm_precise_transition.json').write_text(json.dumps(transition,ensure_ascii=False,indent=2),encoding='utf-8')
    report(ordered,transition,args,out)
    make_plot(ordered,out)
    print('\n=== Result ===',flush=True)
    if transition['direct_adjacent_cuda_to_cupy']:
        for t in transition['direct_adjacent_cuda_to_cupy']:
            print(f'Adjacent stable reversal: N={t["from_n"]} -> N={t["to_n"]}',flush=True)
    else:
        print('No single adjacent stable CUDA->CuPy reversal; see report for INCONCLUSIVE regions.',flush=True)
    for warning in transition['warnings']:
        print('[NOTE]',warning,flush=True)
    print(f'[DONE] {out.resolve()} / gemm_precise_report.md',flush=True)


if __name__=='__main__':
    main()
