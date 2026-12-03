"""MyTorch MultiTensorFusedAdam verification and optimizer-step benchmark.

Commands:
    python -m tests.test_multitensor_adam
    python -m tests.test_multitensor_adam --bench --tensors 64 --elements 4096 --warmup 20 --steps 80 --repeats 8

Expected MyTorch layout: mytorch/{tensor.py,optim.py,optim_cuda_adam.py},
mytorch/cuda/{multitensor_adam.cu,multitensor_adam.py}, tests/this_file.py.
"""
import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import numpy as np


def assert_close(actual, reference, label, atol=4e-6, rtol=5e-5):
    a = np.asarray(actual)
    b = np.asarray(reference)
    if a.shape != b.shape or not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f'{label}: largest abs error = {np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))):.6e}')


def make_parameter(cp, array):
    from mytorch.tensor import Tensor
    return Tensor(cp.asarray(array, dtype=cp.float32), requires_grad=True)


def test_against_existing_adam(cp):
    """weight_decay=0: compare with actual unchanged MyTorch.Adam for many steps."""
    from mytorch.optim import Adam
    from mytorch.optim import MultiTensorFusedAdam
    rng = np.random.default_rng(20261110)
    shapes = [(1,), (7,), (15,), (256,), (257,), (1025,), (13, 19), (64, 16)]
    initial = [rng.normal(size=s).astype(np.float32) for s in shapes]
    old_p = [make_parameter(cp, a) for a in initial]
    new_p = [make_parameter(cp, a) for a in initial]
    old = Adam(old_p, lr=0.003, eps=1e-10, betas=(0.9, 0.999))
    fast = MultiTensorFusedAdam(new_p, lr=0.003, eps=1e-10, betas=(0.9, 0.999))
    assert fast._adam_cuda_kernel is None
    for t in range(1, 6):
        grads = [rng.normal(size=s).astype(np.float64 if i % 3 == 0 else np.float32)
                 for i, s in enumerate(shapes)]
        for po, pn, g in zip(old_p, new_p, grads):
            po.grad = cp.asarray(g)
            pn.grad = cp.asarray(g)
        old.step()
        fast.step()
        cp.cuda.get_current_stream().synchronize()
        for i, (po, pn, g) in enumerate(zip(old_p, new_p, grads)):
            assert_close(cp.asnumpy(pn.data), cp.asnumpy(po.data), f'Adam old vs CUDA weight t={t} p={i}')
            assert_close(cp.asnumpy(fast.state[pn]['v'].data), cp.asnumpy(old.state[po]['v'].data), f'Adam first moment t={t} p={i}')
            assert_close(cp.asnumpy(fast.state[pn]['sum'].data), cp.asnumpy(old.state[po]['sum'].data), f'Adam second moment t={t} p={i}')
            assert np.array_equal(cp.asnumpy(pn.grad), g), 'raw grads must not change'
            assert fast.state[pn]['step'] == old.state[po]['step'] == t
    assert fast._kernel().launch_count == 5
    print('[PASS] 5 steps vs original Adam, weight_decay=0, FP32/FP64 grads, 8 tensor sizes, moments/weights/grads')


def numpy_expected(w, g, m, v, step, lr, b1, b2, eps, wd):
    """Independent single-step FP32 NumPy reference with coupled decay."""
    wd = np.float32(wd)
    g_eff = np.asarray(g + wd * w, dtype=np.float32)
    m_new = np.asarray(np.float32(b1)*m + np.float32(1-b1)*g_eff, dtype=np.float32)
    v_new = np.asarray(np.float32(b2)*v + np.float32(1-b2)*(g_eff*g_eff), dtype=np.float32)
    step_size = np.float32(lr * math.sqrt(1-b2**step)/(1-b1**step))
    next_w = np.asarray(w - step_size * (m_new / (np.sqrt(v_new)+np.float32(eps))), dtype=np.float32)
    return next_w, m_new, v_new


def test_decay_groups_and_skip(cp):
    from mytorch.optim import MultiTensorFusedAdam
    r = np.random.default_rng(123)
    initial = [r.normal(size=s).astype(np.float32) for s in [(513,), (17, 11), (7,), (3, 4)]]
    ps = [make_parameter(cp, x) for x in initial]
    grads = [r.normal(size=x.shape).astype(np.float32) for x in initial]
    for p, g in zip(ps, grads):
        p.grad = cp.asarray(g)
    ps[2].grad = None  # skipped parameter must not increment state step
    optimizer = MultiTensorFusedAdam([
        {'params': ps[:2], 'lr': .003, 'weight_decay': .04},
        {'params': ps[2:], 'lr': .01, 'weight_decay': .0, 'betas': (0.8, 0.95)},
    ], lr=.007, eps=1e-10)
    # Original optimizer uses beta1/beta2 keys, not a 'betas' group key.
    optimizer.param_groups[1]['beta1'] = 0.8
    optimizer.param_groups[1]['beta2'] = 0.95
    expected = {}
    for i, p in enumerate(ps):
        if p.grad is None:
            continue
        group = optimizer.param_groups[0] if i < 2 else optimizer.param_groups[1]
        expected[i] = numpy_expected(initial[i], grads[i],
                                    np.zeros_like(initial[i]), np.zeros_like(initial[i]),
                                    1, group['lr'], group['beta1'], group['beta2'],
                                    group['eps'], group['weight_decay'])
    optimizer.step()
    cp.cuda.get_current_stream().synchronize()
    for i, p in enumerate(ps):
        if i == 2:
            assert optimizer.state[p]['step'] == 0
            assert_close(cp.asnumpy(p.data), initial[i], 'skipped unchanged')
            continue
        exp_p, exp_m, exp_v = expected[i]
        assert_close(cp.asnumpy(p.data), exp_p, f'group parameter {i}', atol=1e-5)
        assert_close(cp.asnumpy(optimizer.state[p]['v'].data), exp_m, f'group m {i}')
        assert_close(cp.asnumpy(optimizer.state[p]['sum'].data), exp_v, f'group v {i}')
        assert np.array_equal(cp.asnumpy(p.grad), grads[i]), 'weight decay must not mutate .grad'
    assert optimizer._kernel().launch_count == 1
    print('[PASS] coupled L2 weight_decay, two parameter groups, skipped grad, 1 CUDA launch')


def test_noncontiguous_rejected(cp):
    from mytorch.optim import MultiTensorFusedAdam
    p = make_parameter(cp, np.ones((5, 5), dtype=np.float32))
    p.grad = cp.ones((5, 5), dtype=cp.float32)[:, ::-1]
    opt = MultiTensorFusedAdam([p])
    try:
        opt.step()
    except ValueError as e:
        assert 'noncontiguous' in str(e)
    else:
        raise AssertionError('noncontiguous gradient must be rejected, not silently copied')
    assert opt.state[p]['step'] == 0
    print('[PASS] noncontiguous gradient rejected without modifying optimizer state')


def test_zerograd(cp):
    from mytorch.optim import MultiTensorFusedAdam
    p = make_parameter(cp, np.ones((16,), dtype=np.float32))
    opt = MultiTensorFusedAdam([p])
    p.grad = cp.ones_like(p.data)
    opt.zero_grad()  # inherited original optimizer interface
    assert bool(cp.all(p.grad == 0).item())
    print('[PASS] original MyTorch zero_grad() interface remains available')


def run_tests(cp):
    print('GPU:', cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'])
    test_against_existing_adam(cp)
    test_decay_groups_and_skip(cp)
    test_noncontiguous_rejected(cp)
    test_zerograd(cp)
    print('[DONE] MultiTensorFusedAdam numeric tests passed')


def clone_optimizer(cp, data, grads, which):
    from mytorch.optim import Adam
    from mytorch.optim import MultiTensorFusedAdam
    ps = [make_parameter(cp, w) for w in data]
    for p, g in zip(ps, grads):
        p.grad = cp.asarray(g)
    opt = Adam(ps, lr=.001, eps=1e-10) if which == 'old' else MultiTensorFusedAdam(ps, lr=.001, eps=1e-10)
    return opt


def time_steps(cp, optimizer, warmup, steps):
    stream = cp.cuda.get_current_stream()
    for _ in range(warmup):
        optimizer.step()
    stream.synchronize()
    a, b = cp.cuda.Event(), cp.cuda.Event()
    wall_start = time.perf_counter()
    a.record(stream)
    for _ in range(steps):
        optimizer.step()
    b.record(stream)
    b.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000 / steps
    event_ms = cp.cuda.get_elapsed_time(a, b) / steps
    return wall_ms, event_ms


def benchmark(cp, args):
    rng = np.random.default_rng(args.seed)
    weights = [rng.normal(scale=.05, size=args.elements).astype(np.float32)
               for _ in range(args.tensors)]
    grads = [rng.normal(scale=.005, size=args.elements).astype(np.float32)
             for _ in range(args.tensors)]
    rows = []
    for r in range(args.repeats):
        results = {}
        order = ('old','fused') if r % 2 == 0 else ('fused','old')
        for name in order:
            opt = clone_optimizer(cp, weights, grads, name)
            results[name] = time_steps(cp, opt, args.warmup, args.steps)
        old, new = results['old'], results['fused']
        ratio = old[0] / new[0]
        rows.append({'round':r+1, 'old_wall_ms':old[0], 'fused_wall_ms':new[0],
                     'old_event_ms':old[1], 'fused_event_ms':new[1], 'wall_speedup':ratio})
        print(f'round {r+1:2d}/{args.repeats}: old={old[0]:.4f}ms '
              f'fused={new[0]:.4f}ms speedup={ratio:.3f}x '
              f'event={old[1]:.4f}/{new[1]:.4f}ms')
    a = statistics.median(x['old_wall_ms'] for x in rows)
    b = statistics.median(x['fused_wall_ms'] for x in rows)
    paired = statistics.median(x['wall_speedup'] for x in rows)
    wins = sum(x['wall_speedup'] > 1 for x in rows)
    print(f'\n[SUMMARY] {args.tensors} tensors × {args.elements} float32 elements')
    print(f'original Adam median={a:.4f}ms/step; fused Adam median={b:.4f}ms/step')
    print(f'median ratio={a/b:.3f}x; paired median={paired:.3f}x; wins={wins}/{args.repeats}')
    out = Path('profile_reports/fused_adam_v1.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('Saved:', out)
    print('NOTE: optimizer.step() only; no backward, zero_grad or full ResNet18 benchmark here.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--tensors', type=int, default=64)
    parser.add_argument('--elements', type=int, default=4096)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261110)
    args = parser.parse_args()
    if min(args.tensors, args.elements, args.steps, args.repeats) <= 0 or args.warmup < 0:
        parser.error('positive tensors/elements/steps/repeats and nonnegative warmup required')
    import cupy as cp
    run_tests(cp)
    if args.bench:
        benchmark(cp, args)


if __name__ == '__main__':
    main()
