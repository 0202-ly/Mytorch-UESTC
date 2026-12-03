"""MyTorch ResNet18: native Adam vs native MultiTensorFusedAdam.

The production optimizers are imported FROM mytorch.optim.  No production
files or model forwards are monkeypatched.  Both arms use native CuPy GEMM,
CUDA P1/P2/P3/P4-B and P4-C (eight fused residual tails).

Run from project root:
    python -m tests.test_resnet18_fused_adam_ab --check-only
    python -m tests.test_resnet18_fused_adam_ab --batch 2 --warmup 30 --steps 100 --repeats 8
    python -m tests.test_resnet18_fused_adam_ab --batch 2 --warmup 40 --steps 200 --repeats 16

IMPORTANT: The old MyTorch Adam has a broken weight_decay != 0 branch.  This
A/B uses weight_decay=0 for true old-versus-new semantics.  The CUDA fused
Adam must accept the actual ResNet18 parameter gradient layouts, otherwise
we fail explicitly instead of silently copying/reformatting them.

One timing sample = optimizer.zero_grad + model(x) + cross entropy +
loss.backward() + optimizer.step().  No instrumentation inside timed steps.
"""
from __future__ import annotations

import argparse
import csv
import functools
import inspect
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import cupy as cp
import numpy as np


# --------------------------- Shared utilities ----------------------------
def synchronize():
    cp.cuda.get_current_stream().synchronize()


def module_walk(root):
    from mytorch.modules import Module
    visited = set()

    def walk(obj, name=''):
        if isinstance(obj, Module):
            if id(obj) in visited:
                return
            visited.add(id(obj))
            yield (name or '<root>'), obj
            for k, v in vars(obj).items():
                if not k.startswith('_'):
                    yield from walk(v, f'{name}.{k}' if name else k)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from walk(v, f'{name}[{i}]')
        elif isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(v, f'{name}[{k}]')

    yield from walk(root)


def named_parameters(model):
    pairs = list(model.named_parameters())
    if not pairs or len({n for n, _ in pairs}) != len(pairs):
        raise RuntimeError('Missing or duplicate named parameters')
    return pairs


def named_tensors(model):
    return dict(model.named_tensors(include_buffers=True))


def _numeric_arrays(ref, got, label, atol, rtol):
    """Compare on GPU; transfer only 3 scalar statistics to host."""
    a = cp.asarray(ref)
    b = cp.asarray(got)
    if a.shape != b.shape:
        raise AssertionError(f'{label}: shape {a.shape} != {b.shape}')
    if a.dtype != b.dtype:
        raise AssertionError(f'{label}: dtype {a.dtype} != {b.dtype}')
    if a.size == 0:
        return (0, 0, 0.0)
    if not bool(cp.all(cp.isfinite(a)).item()) or not bool(cp.all(cp.isfinite(b)).item()):
        raise AssertionError(f'{label}: nonfinite values detected')
    # float64 subtraction avoids overflow/roundoff in the difference itself.
    aa = a.astype(cp.float64, copy=False)
    bb = b.astype(cp.float64, copy=False)
    diff = cp.abs(aa - bb)
    bad = int(cp.count_nonzero(diff > atol + rtol * cp.abs(aa)).item())
    err = float(cp.max(diff).item())
    return bad, int(a.size), err


class NumericGate:
    def __init__(self, args):
        self.atol, self.rtol = args.atol, args.rtol
        self.errors = 0
        self.count = 0
        self.max_abs = 0.0
        self.worst = ''

    def one(self, ref, got, label):
        bad, n, err = _numeric_arrays(ref, got, label, self.atol, self.rtol)
        self.errors += bad
        self.count += n
        if err > self.max_abs:
            self.worst, self.max_abs = label, err
        if bad:
            raise AssertionError(f'{label}: {bad}/{n} elements outside tolerance, max_abs={err:.6e}')
        return err

    def summary(self, tag):
        print(f'  {tag:<22} checked={self.count:,} bad={self.errors} '
              f'max_abs={self.max_abs:.3e} worst={self.worst or "-"}')


def copy_model_state(src, dst):
    s, d = named_tensors(src), named_tensors(dst)
    if s.keys() != d.keys():
        missing, extra = sorted(s.keys()-d.keys()), sorted(d.keys()-s.keys())
        raise AssertionError(f'Model tensor names differ: missing={missing}, extra={extra}')
    for name in s:
        a, b = s[name].data, d[name].data
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f'Incompatible model tensor: {name}')
        b[...] = a


def snapshot_model(model):
    return {k: v.data.copy() for k, v in named_tensors(model).items()}


def restore_model(model, snapshot):
    now = named_tensors(model)
    if now.keys() != snapshot.keys():
        raise AssertionError('Model tensor names changed since snapshot')
    for name, t in now.items():
        t.data[...] = snapshot[name]
    for _, p in named_parameters(model):
        p.grad = None


def snapshot_optimizer(model, opt):
    saved = {}
    for name, p in named_parameters(model):
        state = opt.state[p]
        saved[name] = (int(state['step']), state['v'].data.copy(), state['sum'].data.copy())
    return saved


def restore_optimizer(model, opt, saved):
    ps = dict(named_parameters(model))
    if ps.keys() != saved.keys():
        raise AssertionError('Optimizer parameter names changed')
    for name, p in ps.items():
        t, m, v = saved[name]
        state = opt.state[p]
        state['step'] = t
        state['v'].data[...] = m
        state['sum'].data[...] = v
        p.grad = None


def restore_arm(arm, saved_model, saved_opt):
    model, opt, _ = arm
    restore_model(model, saved_model)
    restore_optimizer(model, opt, saved_opt)


def build_model(args):
    from model.resnet import ResNet18Original
    from mytorch.modules import ReLU
    sig = inspect.signature(ResNet18Original)
    for option in ('gemm_backend', 'fused_bn_add_relu'):
        if option not in sig.parameters:
            raise RuntimeError(f'ResNet18Original missing {option}; apply P1.5/P4-C integration')

    model = ResNet18Original(num_classes=args.classes, backend='cuda',
                             gemm_backend='cupy', fused_bn_add_relu=True).cuda().train()
    for _, mod in module_walk(model):
        if isinstance(mod, ReLU):
            mod.backward_backend = 'cuda'

    # The installed MaxPool implementation may expose backward_backend or
    # pool_backward_backend; if present, explicitly enable P3 on both arms.
    if hasattr(model.maxpool, 'backward_backend'):
        model.maxpool.backward_backend = 'cuda'
    if hasattr(model.maxpool, 'pool_backward_backend'):
        model.maxpool.pool_backward_backend = 'cuda'
    return model


def check_model_config(model):
    from mytorch.modules import Conv2d, Linear, BatchNorm2d, ReLU, MaxPool, AdaptiveAvgPool2d
    from model.resnet import BasicBlockOriginal, Downsample
    counts = Counter()
    if model.backend != 'cuda' or model.gemm_backend != 'cupy' or not model.fused_bn_add_relu:
        raise AssertionError('Expected backend=cuda, gemm_backend=cupy, P4C=ON')
    for name, m in module_walk(model):
        if isinstance(m, Conv2d):
            counts['conv'] += 1
            if getattr(m, 'im2col_backend', None) != 'cuda' or getattr(m, 'col2im_backend', None) != 'cuda':
                raise AssertionError(f'{name}: CUDA im2col/col2im not enabled')
        elif isinstance(m, Linear):
            counts['linear'] += 1
        elif isinstance(m, BatchNorm2d):
            counts['bn'] += 1
            if getattr(m, 'backend', None) != 'cuda':
                raise AssertionError(f'{name}: expected CUDA BatchNorm')
        elif isinstance(m, ReLU):
            counts['relu'] += 1
            if getattr(m, 'backward_backend', None) != 'cuda':
                raise AssertionError(f'{name}: expected CUDA ReLU Backward')
        elif isinstance(m, MaxPool):
            counts['maxpool'] += 1
            if getattr(m, 'pool_backend', None) != 'cuda':
                raise AssertionError(f'{name}: expected CUDA MaxPool forward')
        elif isinstance(m, AdaptiveAvgPool2d):
            counts['gap'] += 1
            if (tuple(m.output_size) != (1, 1) or
                    getattr(m, 'pool_backend', None) != 'cuda'):
                raise AssertionError(f'{name}: expected CUDA GlobalAvgPool')
        if isinstance(m, (BasicBlockOriginal, Downsample)):
            if m.backend != 'cuda' or m.gemm_backend != 'cupy':
                raise AssertionError(f'{name}: independent GEMM backend lost')
        if isinstance(m, BasicBlockOriginal):
            counts['blocks'] += 1
            if not getattr(m, 'fused_bn_add_relu', False):
                raise AssertionError(f'{name}: P4-C tail not enabled')
    expected = Counter(conv=20, linear=1, bn=20, relu=17, maxpool=1, gap=1, blocks=8)
    if counts != expected:
        raise AssertionError(f'Unexpected modules: {counts} != {expected}')
    return counts


def build_criterion():
    from mytorch.loss import CrossEntropyLoss
    sig = inspect.signature(CrossEntropyLoss)
    kw = {}
    if 'backend' in sig.parameters:
        kw['backend'] = 'cuda'
    if 'validate_targets' in sig.parameters:
        kw['validate_targets'] = False
    if 'fused' in sig.parameters:
        kw['fused'] = True
    return CrossEntropyLoss(**kw)


def build_optimizer(model, which, args):
    from mytorch.optim import Adam, MultiTensorFusedAdam
    ctor = Adam if which == 'old' else MultiTensorFusedAdam
    return ctor(model.parameters(), lr=args.lr, eps=args.eps,
                betas=(args.beta1, args.beta2), weight_decay=0.0)


def build_batches(args):
    from mytorch.tensor import Tensor
    rng = np.random.default_rng(args.seed + 222)
    result = []
    for _ in range(args.data_batches):
        x = rng.random((args.batch, 3, args.height, args.width)).astype(np.float32)
        y = rng.integers(0, args.classes, size=args.batch, dtype=np.int64)
        result.append((Tensor(cp.asarray(x), requires_grad=False),
                       Tensor(cp.asarray(y), requires_grad=False)))
    return result


def run_train_step(arm, batch):
    model, opt, criterion = arm
    x, labels = batch
    opt.zero_grad()
    logits = model(x)
    loss = criterion(logits, labels)
    loss.backward()
    opt.step()
    del loss, logits


def check_fused_adam_inputs(model):
    issues = []
    count, elements, fp64 = 0, 0, 0
    for name, p in named_parameters(model):
        if p.grad is None:
            continue
        count += 1
        elements += p.data.size
        for label, arr, allowed in (
            ('parameter', p.data, (cp.float32,)),
            ('gradient', p.grad, (cp.float32, cp.float64)),
        ):
            if not isinstance(arr, cp.ndarray):
                issues.append(f'{name}/{label}: expected CuPy array; got {type(arr).__name__}')
                continue
            if arr.dtype not in allowed:
                issues.append(f'{name}/{label}: unsupported dtype={arr.dtype}')
            if not arr.flags.c_contiguous:
                issues.append(f'{name}/{label}: non-contiguous shape={arr.shape}, strides={arr.strides}')
        if isinstance(p.grad, cp.ndarray) and p.grad.dtype == cp.float64:
            fp64 += 1
    if issues:
        raise RuntimeError('CUDA Adam v1 cannot update these real ResNet18 gradients:\n  ' +
                           '\n  '.join(issues[:20]) +
                           ('\n  ... more errors' if len(issues)>20 else '') +
                           '\nNo silent layout conversion was applied.')
    print(f'  [PASS] CUDA Adam inputs: {count} tensors, {elements:,} elements; {fp64} FP64 gradients')


def compare_optimizer_states(old_model, old_opt, new_model, new_opt, gate):
    p0 = dict(named_parameters(old_model))
    p1 = dict(named_parameters(new_model))
    if p0.keys() != p1.keys():
        raise AssertionError('Parameter name mismatch')
    for name in p0:
        a, b = old_opt.state[p0[name]], new_opt.state[p1[name]]
        if int(a['step']) != int(b['step']):
            raise AssertionError(f'{name}: Adam step count differs: {a["step"]} vs {b["step"]}')
        gate.one(a['v'].data, b['v'].data, name+'/m')
        gate.one(a['sum'].data, b['sum'].data, name+'/v')


def compare_model_state(old_model, new_model, gate):
    a, b = named_tensors(old_model), named_tensors(new_model)
    if a.keys() != b.keys():
        raise AssertionError('Model tensor name mismatch')
    for name in a:
        gate.one(a[name].data, b[name].data, name)


def diagnostic_target_before_step(old_model, old_opt, new_model, new_opt, target):
    """GPU diagnostic only; does not alter either model or optimizer."""
    pa = dict(named_parameters(old_model))
    pb = dict(named_parameters(new_model))
    if target not in pa or target not in pb:
        print(f'  [DIAG] parameter {target!r} not found; skip target diagnostic')
        return
    p, q = pa[target], pb[target]
    sa, sb = old_opt.state[p], new_opt.state[q]
    print(f'  [DIAG] {target}: Adam step counts before update: '
          f'{sa["step"]} vs {sb["step"]}')
    for label, av, bv in (
        ('weight',p.data,q.data),
        ('grad', p.grad,q.grad),
        ('moment_m',sa['v'].data,sb['v'].data),
        ('moment_v',sa['sum'].data,sb['sum'].data),
    ):
        if av is None or bv is None:
            print(f'  [DIAG] {label}: one gradient absent')
            continue
        a, b = cp.asnumpy(av).astype(np.float64), cp.asnumpy(bv).astype(np.float64)
        delta = np.abs(a-b)
        k = int(np.argmax(delta))
        ai, bi = a.reshape(-1)[k], b.reshape(-1)[k]
        print(f'  [DIAG] {label:<9}: max_abs={delta.reshape(-1)[k]:.9e}, '
              f'at_flat_index={k}, values={ai:.9e} / {bi:.9e}, '
              f'max_abs_value={np.max(np.abs(a)):.9e}')
        if label == 'grad':
            sign_flip = int(np.count_nonzero((a.reshape(-1)*b.reshape(-1)) < 0))
            near_zero = int(np.count_nonzero((np.abs(a) < 1e-6) | (np.abs(b) < 1e-6)))
            print(f'  [DIAG] grad near zero (<1e-6 either arm)={near_zero}/{a.size}; '
                  f'opposite signs={sign_flip}/{a.size}')


def diagnostic_replay_same_input(old_model, old_opt, target, args):
    """Replay exactly ONE parameter from IDENTICAL (weight, grad, moments, t).

    This isolates the Adam implementation from neural-network feedback.
    Does NOT write into the live original/candidate model or optimizers.
    """
    from mytorch.tensor import Tensor
    from mytorch.optim import Adam, MultiTensorFusedAdam
    pmap = dict(named_parameters(old_model))
    if target not in pmap or pmap[target].grad is None:
        print(f'  [DIAG-REPLAY] {target} missing or has no gradient')
        return
    p = pmap[target]
    s = old_opt.state[p]
    a = Tensor(p.data.copy(), requires_grad=True)
    b = Tensor(p.data.copy(), requires_grad=True)
    o1 = Adam([a], lr=args.lr, eps=args.eps, betas=(args.beta1,args.beta2), weight_decay=0)
    o2 = MultiTensorFusedAdam([b], lr=args.lr, eps=args.eps,
                              betas=(args.beta1,args.beta2), weight_decay=0)
    for opt, par in ((o1,a),(o2,b)):
        dst=opt.state[par]
        dst['step']=int(s['step'])
        dst['v'].data[...] = s['v'].data
        dst['sum'].data[...] = s['sum'].data
        par.grad=p.grad.copy()
    o1.step()
    o2.step()
    synchronize()
    for label, left, right in (
        ('weight',a.data,b.data),
        ('moment_m',o1.state[a]['v'].data,o2.state[b]['v'].data),
        ('moment_v',o1.state[a]['sum'].data,o2.state[b]['sum'].data),
    ):
        x, y = cp.asnumpy(left).astype(np.float64), cp.asnumpy(right).astype(np.float64)
        z=np.abs(x-y)
        index=int(np.argmax(z))
        print(f'  [DIAG-REPLAY] IDENTICAL inputs, {target}/{label}: '
              f'max_abs={np.max(z):.9e}, flat_index={index}')


def diagnostic_target_after_failure(old_model, new_model, target):
    a = dict(named_parameters(old_model))
    b = dict(named_parameters(new_model))
    if target not in a or target not in b:
        return
    x,y=cp.asnumpy(a[target].data).astype(np.float64),cp.asnumpy(b[target].data).astype(np.float64)
    d=np.abs(x-y)
    order=np.argsort(d.reshape(-1))[::-1][:min(5,d.size)]
    print(f'  [DIAG-FAIL] top differences for {target} after optimizer step:')
    for i in order:
        print(f'    index={i} old={x.reshape(-1)[i]:.10e} '
              f'fused={y.reshape(-1)[i]:.10e} abs={d.reshape(-1)[i]:.10e}')


def numerical_gate(old_arm, fused_arm, batches, args):
    print('\n[1] NUMERICAL GATE: native Adam vs native MultiTensorFusedAdam')
    from mytorch.optim import Adam, MultiTensorFusedAdam
    assert type(old_arm[1]) is Adam, 'Reference optimizer must be original Adam'
    assert isinstance(fused_arm[1], MultiTensorFusedAdam), 'Candidate must be CUDA Adam'
    original_model, original_opt, original_loss = old_arm
    cuda_model, cuda_opt, cuda_loss = fused_arm
    for step in range(args.check_steps):
        data, label = batches[step % len(batches)]
        original_opt.zero_grad()
        cuda_opt.zero_grad()
        a = original_model(data)
        b = cuda_model(data)
        la = original_loss(a, label)
        lb = cuda_loss(b, label)
        before = NumericGate(args)
        before.one(la.data, lb.data, f'loss step {step}')
        before.one(a.data, b.data, f'logits step {step}')
        la.backward()
        lb.backward()
        synchronize()
        pa = dict(named_parameters(original_model))
        pb = dict(named_parameters(cuda_model))
        if pa.keys() != pb.keys():
            raise AssertionError('Parameter names differ')
        for name in pa:
            ga, gb = pa[name].grad, pb[name].grad
            if (ga is None) != (gb is None):
                raise AssertionError(f'{name}: missing gradient in one arm')
            if ga is not None:
                before.one(ga, gb, 'grad/'+name)
        if step == 0:
            check_fused_adam_inputs(cuda_model)
        if args.diagnose:
            print(f'\n  [DIAG] before optimizer.step at training step {step+1}')
            diagnostic_target_before_step(original_model, original_opt,
                                          cuda_model, cuda_opt, args.diagnose_param)
            diagnostic_replay_same_input(original_model, original_opt,
                                         args.diagnose_param, args)
        original_opt.step()
        cuda_opt.step()
        synchronize()
        after = NumericGate(args)
        try:
            compare_model_state(original_model, cuda_model, after)
            compare_optimizer_states(original_model, original_opt, cuda_model, cuda_opt, after)
        except AssertionError:
            if args.diagnose:
                diagnostic_target_after_failure(original_model, cuda_model,
                                                 args.diagnose_param)
                print('  [DIAG] A multi-step state comparison failed. This does NOT '
                      'prove which optimizer is wrong; use the identical-input '
                      'replay differences above to isolate optimizer arithmetic.')
            raise
        print(f'  step {step + 1}/{args.check_steps}: '
              f'pre-update max_abs={before.max_abs:.3e}, '
              f'weights+BN+moments max_abs={after.max_abs:.3e} [PASS]')
        del a, b, la, lb
    print('  [PASS] multi-step loss/logits/gradients/weights/BN/moments/step count')


def routing_gate(arm, batch):
    """Untimed observational instrumentation; never overwrite computations."""
    from mytorch import function as fn
    from mytorch.function import MatMul
    from mytorch.cuda import bn_add_relu_p4c as p4c
    from mytorch.cuda import multitensor_adam as adam_mod
    from mytorch.cuda import col2im_cuda as p1
    from mytorch.cuda import global_avgpool_cuda as p2
    from mytorch.cuda import maxpool_backward_cuda as p3
    from mytorch.cuda import relu_backward_cuda as p4b
    from mytorch.cuda import batchnorm_backward_v2 as bn
    counter = Counter()

    def instrument(name, original):
        @functools.wraps(original)
        def inner(*a, **kw):
            counter[name] += 1
            return original(*a, **kw)
        return inner

    old_gemm = fn._gemm
    old_matmul = MatMul.forward

    def gemm(a, b, xp, backend='cupy'):
        counter[('gemm', backend)] += 1
        return old_gemm(a, b, xp, backend=backend)

    def matmul(self, a, b, backend='cupy'):
        counter[('matmul', backend)] += 1
        return old_matmul(self, a, b, backend=backend)

    # A separate arm-wide route check is necessary because a configuration flag
    # alone does not prove which CUDA kernel actually ran.
    with ExitStack() as patches:
        patches.enter_context(patch.object(fn, '_gemm', gemm))
        patches.enter_context(patch.object(MatMul, 'forward', matmul))
        for module, method, name in (
            (p4c.FusedBNAddReLUP4COp, 'forward', 'p4c_fwd'),
            (p4c.FusedBNAddReLUP4COp, 'backward', 'p4c_bwd'),
            (p1, 'col2im_cuda', 'p1_col2im'),
            (p2, 'global_avgpool_forward_cuda', 'p2_fwd'),
            (p2, 'global_avgpool_backward_cuda', 'p2_bwd'),
            (p3, 'maxpool_backward_cuda', 'p3_bwd'),
            (p4b, 'relu_backward_cuda', 'p4b_relu'),
            (bn, 'batchnorm_backward_train_cuda_v2', 'bn_cuda_bwd'),
            (adam_mod.MultiTensorAdamKernel, 'launch', 'fused_adam_launch'),
        ):
            original = getattr(module, method)
            patches.enter_context(patch.object(module, method, instrument(name, original)))
        run_train_step(arm, batch)
        synchronize()

    expected = {('gemm','cupy'):61, ('matmul','cupy'):1, 'p4c_fwd':8,
                'p4c_bwd':8, 'p1_col2im':19, 'p2_fwd':1, 'p2_bwd':1,
                'p3_bwd':1, 'p4b_relu':9, 'bn_cuda_bwd':20,
                'fused_adam_launch':1}
    for name, want in expected.items():
        if counter[name] != want:
            raise AssertionError(f'Native routing {name}: expected {want}, got {counter[name]}; all={counter}')
    if any(isinstance(k, tuple) and k[0] in ('gemm','matmul') and k[1] != 'cupy'
           for k in counter):
        raise AssertionError(f'Non-CuPy GEMM detected: {counter}')
    print('  [PASS] routes: 62 CuPy GEMM, P1=19, P2=1/1, P3 BWD=1, '
          'P4-B=9, BN V2=20, P4-C=8/8, fused Adam launch=1')


def timed_arm(arm, batches, args, model_snapshot, opt_snapshot):
    restore_arm(arm, model_snapshot, opt_snapshot)
    synchronize()
    for j in range(args.warmup):
        run_train_step(arm, batches[j % len(batches)])
    synchronize()
    # Warmup changes Adam moments/BN stats; restore both arms to exactly the
    # same starting state so measurements compare equivalent training paths.
    restore_arm(arm, model_snapshot, opt_snapshot)
    synchronize()
    start = cp.cuda.Event()
    stop = cp.cuda.Event()
    stream = cp.cuda.get_current_stream()
    start.record(stream)
    wall_start = time.perf_counter()
    for j in range(args.steps):
        run_train_step(arm, batches[j % len(batches)])
    stop.record(stream)
    stop.synchronize()
    wall_ms = (time.perf_counter()-wall_start)*1000/args.steps
    event_ms = cp.cuda.get_elapsed_time(start, stop)/args.steps
    return wall_ms, event_ms


def benchmark(old_arm, fused_arm, batches, args, reference_snapshot, old_opt_snap, fused_opt_snap):
    print('\n[3] COMPLETE TRAINING A/B: zero_grad + forward + backward + Adam.step; uninstrumented')
    records = []
    for i in range(args.repeats):
        order = ('old','fused') if i % 2 == 0 else ('fused','old')
        result = {}
        for label in order:
            arm = old_arm if label == 'old' else fused_arm
            opt_snap = old_opt_snap if label == 'old' else fused_opt_snap
            result[label] = timed_arm(arm, batches, args, reference_snapshot, opt_snap)
        old_w, old_e = result['old']
        cuda_w, cuda_e = result['fused']
        row = dict(round=i+1, old_wall_ms=old_w, fused_wall_ms=cuda_w,
                   old_event_ms=old_e, fused_event_ms=cuda_e,
                   speedup=old_w/cuda_w, saved_ms=old_w-cuda_w,
                   old_images_per_s=args.batch*1000/old_w,
                   fused_images_per_s=args.batch*1000/cuda_w)
        records.append(row)
        print(f'  round {i+1:2d}/{args.repeats}: old={old_w:.4f} ms '
              f'fused={cuda_w:.4f} ms speedup={old_w/cuda_w:.4f}x '
              f'event={old_e:.4f}/{cuda_e:.4f} ms')
    a = statistics.median(x['old_wall_ms'] for x in records)
    b = statistics.median(x['fused_wall_ms'] for x in records)
    ratios = [x['speedup'] for x in records]
    savings = [x['saved_ms'] for x in records]
    win = sum(x > 1 for x in ratios)
    print('\n== Native ResNet18 Adam vs MultiTensorFusedAdam ==')
    print(f'  Original Adam median={a:.4f} ms/step; Fused Adam median={b:.4f} ms/step')
    print(f'  median ratio={a/b:.4f}x; paired median={statistics.median(ratios):.4f}x')
    print(f'  paired saved median={statistics.median(savings):.4f} ms; wins={win}/{args.repeats}')
    print(f'  throughput: original={args.batch*1000/a:.2f}, fused={args.batch*1000/b:.2f} img/s')
    summary = [dict(batch=args.batch, input_shape=f'3x{args.height}x{args.width}',
                    steps=args.steps, repeats=args.repeats,
                    old_median_ms=a, fused_median_ms=b, median_ratio=a/b,
                    paired_median_speedup=statistics.median(ratios),
                    paired_saved_median_ms=statistics.median(savings),
                    wins=win)]
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix, rows in (('_runs.csv', records), ('_summary.csv', summary)):
        path = prefix.parent / (prefix.name + suffix)
        with path.open('w', newline='', encoding='utf-8-sig') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print('  saved:', path)



def breakdown_once(arm, batches, args, model_snapshot, opt_snapshot):
    """Synchronized stage diagnostic. NOT an uninstrumented speed benchmark."""
    restore_arm(arm, model_snapshot, opt_snapshot)
    synchronize()
    model, opt, criterion = arm
    buckets = {'zero_grad_ms': [], 'forward_loss_ms': [],
               'backward_ms': [], 'adam_step_ms': []}
    for j in range(args.breakdown_steps):
        x, y = batches[j % len(batches)]
        t0 = time.perf_counter()
        opt.zero_grad()
        synchronize()
        t1 = time.perf_counter()
        output = model(x)
        loss = criterion(output, y)
        synchronize()
        t2 = time.perf_counter()
        loss.backward()
        synchronize()
        t3 = time.perf_counter()
        opt.step()
        synchronize()
        t4 = time.perf_counter()
        for key, elapsed in zip(buckets, (t1-t0, t2-t1, t3-t2, t4-t3)):
            buckets[key].append(elapsed*1000)
        del loss, output
    return {key: statistics.median(v) for key, v in buckets.items()}


def save_breakdown(old_arm, fused_arm, batches, args, model_snapshot, old_opt, fused_opt):
    print('\n[4] SYNCHRONIZED STAGE BREAKDOWN (diagnostic, not additive to uninstrumented total)')
    a = breakdown_once(old_arm, batches, args, model_snapshot, old_opt)
    b = breakdown_once(fused_arm, batches, args, model_snapshot, fused_opt)
    rows = []
    for key in a:
        rows.append(dict(stage=key, old_median_ms=a[key], fused_median_ms=b[key],
                         ratio=a[key]/b[key] if b[key] > 0 else float('nan')))
        print(f'  {key:<20}: old={a[key]:.4f} ms, fused={b[key]:.4f} ms')
    prefix = Path(args.out)
    path = prefix.parent/(prefix.name+'_breakdown.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('  saved:', path)
    print('  NOTE: each stage synchronizes the GPU; stage times CANNOT be summed '
          'or compared to unsynchronized step timing as an equivalent total.')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key, default in (('batch',2), ('height',80), ('width',160),
                         ('classes',10), ('data-batches',4), ('seed',20261110),
                         ('check-steps',3), ('warmup',30), ('steps',100), ('repeats',8)):
        ap.add_argument('--'+key, type=int, default=default)
    ap.add_argument('--lr', type=float, default=.001)
    ap.add_argument('--eps', type=float, default=1e-10)
    ap.add_argument('--beta1', type=float, default=.9)
    ap.add_argument('--beta2', type=float, default=.999)
    ap.add_argument('--atol', type=float, default=2e-4)
    ap.add_argument('--rtol', type=float, default=1e-3)
    ap.add_argument('--diagnose', action='store_true', help='print target gradient/moment drift and isolated same-input Adam replay')
    ap.add_argument('--diagnose-param', default='conv1.bias', help='parameter to diagnose, as reported by model.named_parameters')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--breakdown', action='store_true', help='extra synchronized phase diagnostics')
    ap.add_argument('--breakdown-steps', type=int, default=6)
    ap.add_argument('--out', default='profile_reports/resnet18_fused_adam_ab')
    args = ap.parse_args()
    for key in ('batch','height','width','classes','data_batches','check_steps','steps','repeats','breakdown_steps'):
        if getattr(args,key) <= 0:
            ap.error(f'--{key.replace("_","-")} must be > 0')
    if args.warmup < 0 or args.atol < 0 or args.rtol < 0:
        ap.error('warmup and tolerances must be nonnegative')
    if (not math.isfinite(args.lr) or args.lr < 0 or not math.isfinite(args.eps)
            or args.eps <= 0 or not (0 <= args.beta1 < 1) or not (0 <= args.beta2 < 1)):
        ap.error('Invalid Adam hyperparameters')

    from mytorch.optim import Adam, MultiTensorFusedAdam
    from mytorch.cuda.multitensor_adam import MultiTensorAdamKernel
    if not issubclass(MultiTensorFusedAdam, Adam):
        raise RuntimeError('Expected integrated MultiTensorFusedAdam to inherit MyTorch Adam')
    print('GPU:', cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'])
    print('CuPy:', cp.__version__, '| Native optimizers:', Adam.__name__, '/', MultiTensorFusedAdam.__name__)
    print('Only difference: optimizer; fixed GEMM=CuPy, P1/P2/P3/P4-B/P4-C=CUDA')
    print('No production MyTorch changes, no timed monkeypatches, no weight decay')
    random.seed(args.seed)
    np.random.seed(args.seed)
    cp.random.seed(args.seed)
    reference_model = build_model(args)
    candidate_model = build_model(args)
    copy_model_state(reference_model, candidate_model)
    print('  [PASS] same initial model parameters + BN buffers')
    print('  [PASS] modules:', dict(check_model_config(reference_model)))
    check_model_config(candidate_model)
    criterion_ref, criterion_new = build_criterion(), build_criterion()
    optimizer_ref = build_optimizer(reference_model, 'old', args)
    optimizer_new = build_optimizer(candidate_model, 'fused', args)
    reference = (reference_model, optimizer_ref, criterion_ref)
    candidate = (candidate_model, optimizer_new, criterion_new)
    batches = build_batches(args)
    model_baseline = snapshot_model(reference_model)
    optimizer_ref_baseline = snapshot_optimizer(reference_model, optimizer_ref)
    optimizer_new_baseline = snapshot_optimizer(candidate_model, optimizer_new)
    numerical_gate(reference, candidate, batches, args)
    restore_arm(reference, model_baseline, optimizer_ref_baseline)
    restore_arm(candidate, model_baseline, optimizer_new_baseline)
    synchronize()
    print('\n[2] UNTIMED NATIVE ROUTING GATE')
    routing_gate(candidate, batches[0])
    if not args.check_only:
        benchmark(reference, candidate, batches, args,
                  model_baseline, optimizer_ref_baseline, optimizer_new_baseline)
        if args.breakdown:
            save_breakdown(reference, candidate, batches, args, model_baseline,
                           optimizer_ref_baseline, optimizer_new_baseline)
    print('[DONE] Native optimizer dispatch retained. Production files untouched.')


if __name__ == '__main__':
    main()
