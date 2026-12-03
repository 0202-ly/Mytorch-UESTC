"""MyTorch operator + ResNet18 numerical-analysis and speed A/B benchmark (v3).

This file is intentionally an EXTERNAL test, not a production patch.
Place it next to compare_driving_cuda.py, profile_driving.py and train_driving.py.

Measures:
  * isolated ResNet-shaped module timing; independent NumPy FP64 mathematical oracle;
  * complete ResNet18 training step with ONLY the named feature changed;
  * complete net: independent MSE FP64 check + sampled directional finite differences;
  * Adam: independent NumPy FP64 first-step state/parameter oracle;
  * CSV raw trials + summary + detailed numeric checks.

Fixed: ResNet18(num_classes=1), MSELoss, CuPy GEMM, identical model state,
       identical GPU-resident real driving batches. No CrossEntropy or SGD.

For P3, both arms use CUDA MaxPool forward. For P4C, both arms use CUDA BN
and CUDA ReLU-backward. Adam is compared in fully optimized context.
These prerequisite contexts are explicit in the CSV, not hidden.

The 'standalone' time is an isolated MyTorch MODULE/SUBGRAPH invocation,
NOT a pure .cu kernel duration (MSE/autograd dispatch can be included).
The 'resnet' time is uninstrumented complete zero_grad/FWD/MSE/BWD/step.
Use Nsight for pure kernel times.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
import json
import math
import os
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

# This choice is shared with the existing real-driving A/B code.
os.environ['CUPY_ACCELERATORS'] = ''
import numpy as np
import cupy as cp

import compare_driving_cuda as base
import numerical_oracles as oracle


@dataclass(frozen=True)
class Pair:
    name: str
    reference: base.Stage
    optimized: base.Stage
    module_path: str
    description: str


def cfg(name: str, **kwargs):
    return base.Stage(name=name, **kwargs)


ALL_ON = dict(bn=True, max_fwd=True, p1=True, p2=True, p3=True,
              p4b=True, p4c=True)
PAIRS = [
    Pair('BN', cfg('BN_ref'), cfg('BN_cuda', bn=True), 'layer2[0].bn1', 'BatchNorm FWD/BWD'),
    Pair('MFWD', cfg('MFWD_ref'), cfg('MFWD_cuda', max_fwd=True), 'maxpool', 'MaxPool FWD ONLY'),
    Pair('P1', cfg('P1_ref'), cfg('P1_cuda', p1=True), 'layer2[0].conv1', 'Conv im2col/col2im, CuPy GEMM'),
    Pair('P2', cfg('P2_ref'), cfg('P2_cuda', p2=True), 'avgpool', 'GlobalAvgPool FWD/BWD'),
    Pair('P3', cfg('P3_ref', max_fwd=True), cfg('P3_cuda', max_fwd=True, p3=True),
         'maxpool', 'MaxPool BWD ONLY; both FWD=CUDA'),
    Pair('P4B', cfg('P4B_ref'), cfg('P4B_cuda', p4b=True), 'layer2[0].relu1', 'ReLU BWD ONLY'),
    Pair('P4C', cfg('P4C_ref', bn=True, p4b=True), cfg('P4C_cuda', bn=True, p4b=True, p4c=True),
         'layer1[0]', 'BasicBlock BN2+Add+ReLU2 fusion; both BN/P4B=CUDA'),
    Pair('ADAM', cfg('Adam_ref', **ALL_ON), cfg('Adam_cuda', **ALL_ON, fused_adam=True),
         '__optimizer__', '82-tensor ResNet Adam update; full CUDA context'),
]
PHASES = {
    'BN': ('forward', 'backward', 'forward_backward'),
    'MFWD': ('forward',),
    'P1': ('forward', 'backward', 'forward_backward'),
    'P2': ('forward', 'backward', 'forward_backward'),
    'P3': ('backward',),
    'P4B': ('backward',),
    'P4C': ('forward', 'backward', 'forward_backward'),
    'ADAM': ('step',),
}


def sync():
    cp.cuda.get_current_stream().synchronize()


def write_csv(path, rows, fields=None):
    if not rows and fields is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def snap(model):
    # Use the actual current GPU tensors, including running mean/variance.
    return {name: tensor.data.copy() for name, tensor in model.named_tensors(include_buffers=True)}


def restore(model, snapshot):
    tensors = dict(model.named_tensors(include_buffers=True))
    if tensors.keys() != snapshot.keys():
        raise AssertionError('Model tensors changed across A/B stage toggles')
    for key, t in tensors.items():
        t.data[...] = snapshot[key]
    for _, p in model.named_parameters():
        p.grad = None


def grab_grads(model):
    return {name: p.grad.copy() if p.grad is not None else None
            for name, p in model.named_parameters()}


def compare_to_fp64(reference, observed, atol, rtol, name, group, scope,
                    *, method='numpy_fp64_analytic'):
    """Evaluate computed CUDA result against independent CPU FP64 oracle.

    Unlike the v2 script, this never evaluates the baseline/CuPy result as
    a numeric truth. Recasting the reference to float32 is intentionally NOT
    done; the comparison preserves the high-precision target.
    """
    if observed is None:
        raise AssertionError(f'{group}/{scope}/{name}: missing output or gradient')
    a = np.asarray(reference, dtype=np.float64)
    b = cp.asnumpy(cp.asarray(observed)).astype(np.float64, copy=False)
    if a.shape != b.shape:
        raise AssertionError(f'{name}: oracle shape {a.shape} != GPU {b.shape}')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise FloatingPointError(f'{group}/{scope}/{name}: nonfinite value')
    err=np.abs(a-b)
    tol=atol+rtol*np.abs(a)
    bad=int(np.count_nonzero(err>tol))
    max_abs=float(np.max(err)) if a.size else 0.0
    max_rel=float(np.max(err/np.maximum(np.abs(a),1e-8))) if a.size else 0.0
    return dict(group=group,scope=scope,name=name,method=method,
                max_abs=max_abs,max_rel=max_rel,bad=bad,count=int(a.size),
                status='PASS' if not bad else 'OUTSIDE_TOL',
                oracle='independent_CPU_NumPy_float64',
                atol=atol,rtol=rtol)


def compare_oracle_pack(expected, observed, args, group, scope):
    extra=set(observed)-set(expected)
    missing=set(expected)-set(observed)
    if extra or missing:
        raise AssertionError(f'{group}/{scope}: oracle field mismatch, missing={missing}, extra={extra}')
    return [compare_to_fp64(expected[k],observed[k],args.atol,args.rtol,k,group,scope)
            for k in expected]


def aggregate_error(rows):
    if not rows:
        return dict(max_abs=None,max_rel=None,bad=None,count=None,worst='',status='NOT_CHECKED')
    valid=[r for r in rows if r.get('status') not in ('INCONCLUSIVE_FP32','NOT_CHECKED')]
    uncertain=any(str(r.get('status','')).startswith('INCONCLUSIVE') or r.get('status')=='NOT_CHECKED' for r in rows)
    worst=max(rows,key=lambda r:float(r.get('max_abs') or 0))
    bad=sum(int(r.get('bad') or 0) for r in valid)
    status='OUTSIDE_TOL' if bad else ('INCONCLUSIVE_FP32' if uncertain else 'PASS')
    return dict(max_abs=max(float(r.get('max_abs') or 0) for r in rows),
                max_rel=max(float(r.get('max_rel') or 0) for r in rows),
                bad=bad,count=sum(int(r.get('count') or 0) for r in valid),
                worst=worst['name'],status=status)


def make_model(args):
    from model.resnet import ResNet18Original
    model = ResNet18Original(num_classes=1, backend='cuda', gemm_backend='cupy').cuda()
    model.train()
    return model


def load_batches(args):
    from mytorch.tensor import Tensor
    if args.data == 'synthetic':
        rng = np.random.default_rng(args.seed + 11)
        batches = []
        for _ in range(args.preload_batches):
            x = cp.asarray(rng.standard_normal((args.batch, 3, args.height, args.width)).astype(np.float32))
            y = cp.asarray(rng.uniform(-0.5, 0.5, (args.batch, 1)).astype(np.float32))
            batches.append((Tensor(x), Tensor(y)))
        return batches, 'synthetic regression tensors (GPU resident)'
    from mytorch import Dataloader, split_driving_log
    train, _ = split_driving_log(str(args.data_root), val_fraction=args.val_fraction,
                                gap=args.gap, height=args.height, width=args.width,
                                seed=args.seed, augment=False)
    loader = Dataloader(train, batch_size=args.batch, shuffle=False)
    iterator = iter(loader)
    batches = []
    for _ in range(args.preload_batches):
        try:
            x, y = next(iterator)
        except StopIteration:
            break
        x, y = x.cuda(), y.cuda()
        if y.data.shape != (x.data.shape[0], 1):
            raise AssertionError(f'Expected driving labels [B,1], got {y.data.shape}')
        batches.append((x, y))
    if not batches:
        raise ValueError('Not enough driving data to make any batch')
    return batches, f'real driving data preloaded from {args.data_root}; no I/O inside timings'


def named_module_walk(root):
    """Yield (hierarchical path, module) without changing production MyTorch.

    compare_driving_cuda.module_walk() yields MODULE OBJECTS ONLY, not
    (name, module) pairs. The paths here follow MyTorch named_tensors()
    convention: layer2[0].bn1, layer1[0], maxpool, avgpool, etc.
    """
    from mytorch.modules import Module
    seen = set()

    def visit(obj, path):
        if isinstance(obj, Module):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            yield path, obj
            for key, child in vars(obj).items():
                if not key.startswith('_'):
                    child_path = f'{path}.{key}' if path else key
                    yield from visit(child, child_path)
        elif isinstance(obj, (list, tuple)):
            for index, child in enumerate(obj):
                yield from visit(child, f'{path}[{index}]')
        elif isinstance(obj, dict):
            for key, child in obj.items():
                child_path = f'{path}.{key}' if path else str(key)
                yield from visit(child, child_path)

    yield from visit(root, '')


def capture_shapes(model, x):
    """Observe real module input shapes in unmodified ResNet forward."""
    from mytorch.modules import Module
    names = {id(mod): name for name, mod in named_module_walk(model)}
    targets = {p.module_path for p in PAIRS if p.module_path != '__optimizer__'}
    result = {}
    old_call = Module.__call__
    def call(mod, *a, **kw):
        name = names.get(id(mod))
        if name in targets and a and hasattr(a[0], 'data') and name not in result:
            result[name] = tuple(a[0].data.shape)
        return old_call(mod, *a, **kw)
    with patch.object(Module, '__call__', call):
        _ = model(x)
    sync()
    if missing := (targets - result.keys()):
        raise RuntimeError(f'Failed to capture module shapes: {sorted(missing)}; got {sorted(result)}')
    return result


def get_module(model, path):
    modules = dict(named_module_walk(model))
    if path not in modules:
        raise KeyError(f'Cannot find {path}; available={list(modules)}')
    return modules[path]


def make_unit_data(shape, seed):
    from mytorch.tensor import Tensor
    rng = np.random.default_rng(seed)
    x = cp.asarray(rng.standard_normal(shape).astype(np.float32))
    # Predetermined contiguous inputs reused across A/B.
    return x


def make_unit_target(model, pair, input_array):
    """Prepare same output-shaped MSE target for both modes, untimed."""
    from mytorch.tensor import Tensor
    base.configure(model, pair.reference)
    with base.pool_backward(pair.reference):
        out = get_module(model, pair.module_path)(Tensor(input_array, requires_grad=False)) if pair.name != 'P1' else get_module(model, pair.module_path)(Tensor(input_array), backend='cupy')
        shape = tuple(out.data.shape)
    return Tensor(cp.zeros(shape, dtype=cp.float32), requires_grad=False)


def invoke_unit(model, pair, x_array, target, phase, *, finish=True):
    """Return output + optional loss, with fresh leaf to avoid stale autograd graphs."""
    from mytorch.tensor import Tensor
    from mytorch.loss import MSELoss
    mod = get_module(model, pair.module_path)
    x = Tensor(x_array, requires_grad=True)
    if pair.name == 'P1':
        out = mod(x, backend='cupy')
    else:
        out = mod(x)
    loss = None
    if phase != 'forward':
        loss = MSELoss()(out, target)
        if finish:
            loss.backward()
    return x, out, loss


def unit_numeric(model, snapshot, pair, x_array, target, args):
    """Run only CUDA implementation for errors; independent CPU FP64 formulas.

    The CuPy/original branch remains exclusively a SPEED baseline.
    """
    x_np=cp.asnumpy(x_array).astype(np.float64)
    target_np=cp.asnumpy(target.data).astype(np.float64)
    restore(model,snapshot)
    base.configure(model,pair.optimized)
    mod=get_module(model,pair.module_path)
    to_cpu=lambda a:cp.asnumpy(a).astype(np.float64,copy=False)
    if pair.name=='BN':
        expected=oracle.oracle_bn(mod,x_np,target_np,to_cpu)
    elif pair.name in ('MFWD','P3'):
        expected=oracle.maxpool_forward_backward(x_np,target_np,
                             mod.kernel_size,mod.stride,mod.padding)
    elif pair.name=='P1':
        expected=oracle.oracle_conv(mod,x_np,target_np,to_cpu)
    elif pair.name=='P2':
        expected=oracle.gap_forward_backward(x_np,target_np)
    elif pair.name=='P4B':
        expected=oracle.relu_forward_backward(x_np,target_np)
    elif pair.name=='P4C':
        expected=oracle.oracle_block(mod,x_np,target_np,to_cpu)
    else:
        raise ValueError(pair.name)
    restore(model,snapshot)
    base.configure(model,pair.optimized)
    with base.pool_backward(pair.optimized):
        x,out,loss=invoke_unit(model,pair,x_array,target,'forward_backward')
        sync()
        pack={'output':out.data,'loss':loss.data,
              'input_grad':x.grad if x.grad is not None else None}
        for name,p in mod.named_parameters():
            pack['grad/'+name]=p.grad
        for name,t in mod.named_tensors(include_buffers=True):
            if not t.requires_grad:
                pack['buffer/'+name]=t.data
        rows=compare_oracle_pack(expected,pack,args,pair.name,'standalone')
    restore(model,snapshot)
    return rows


def adam_grad_fixture(model, args):
    """Same FP32 gradient values and layouts for every Adam A/B run."""
    rng = np.random.default_rng(args.seed + 989)
    return {name: cp.asarray(rng.standard_normal(p.data.shape).astype(np.float32)*0.01)
            for name, p in model.named_parameters()}


def attach_grads(model, fixtures):
    for name, p in model.named_parameters():
        p.grad = fixtures[name].copy()


def capture_adam(model, opt):
    result = {'param/'+name:p.data.copy() for name,p in model.named_parameters()}
    for name, p in model.named_parameters():
        state = opt.state[p]
        result['moment1/'+name] = state['v'].data.copy()
        result['moment2/'+name] = state['sum'].data.copy()
        result['step/'+name] = cp.asarray(np.array(state['step'], dtype=np.int64))
    return result


def adam_numeric(model, snapshot, pair, fixtures, args):
    """Compare optimized Adam first step against NumPy FP64 Adam definition."""
    expected={}
    for name,p in model.named_parameters():
        pp=cp.asnumpy(snapshot[name]); gg=cp.asnumpy(fixtures[name])
        new_p,m,v=oracle.first_step_adam_numpy64(pp,gg,lr=args.lr,eps=1e-10)
        expected['param/'+name]=new_p
        expected['moment1/'+name]=m
        expected['moment2/'+name]=v
        expected['step/'+name]=np.asarray(1.,dtype=np.float64)
    restore(model,snapshot)
    base.configure(model,pair.optimized)
    opt=base.make_optimizer(model,pair.optimized,args)
    attach_grads(model,fixtures)
    opt.step();sync()
    actual=capture_adam(model,opt)
    rows=compare_oracle_pack(expected,actual,args,pair.name,'standalone')
    restore(model,snapshot)
    return rows


def single_train_step(model, optimizer, criterion, batch):
    optimizer.zero_grad()
    pred = model(batch[0])
    if tuple(pred.data.shape) != tuple(batch[1].data.shape):
        raise AssertionError(f'MSE regression shape mismatch {pred.data.shape}/{batch[1].data.shape}')
    loss = criterion(pred, batch[1])
    loss.backward()
    optimizer.step()
    return pred, loss


def full_numeric(model,snapshot,pair,batch,args):
    """Independent full-network checks, no reference/CuPy output comparisons.

    The entire 11M-parameter ResNet cannot be exhaustively differentiated by
    finite differences. Sample representative tensors and use paired central
    differences. Both +/- passes start from IDENTICAL weights and BN buffers.
    """
    from mytorch.loss import MSELoss
    c=pair.optimized
    restore(model,snapshot);base.configure(model,c)
    with base.pool_backward(c):
        for _,p in model.named_parameters():p.grad=None
        pred=model(batch[0]);loss=MSELoss()(pred,batch[1]);loss.backward();sync()
    pred_np=cp.asnumpy(pred.data).astype(np.float64)
    label_np=cp.asnumpy(batch[1].data).astype(np.float64)
    mse_ref=float(np.mean((pred_np-label_np)**2,dtype=np.float64))
    rows=[compare_to_fp64(np.asarray(mse_ref),loss.data,args.atol,args.rtol,
                          'loss/MSE_numpy64',pair.name,'resnet',method='numpy_fp64_MSE_formula')]
    # FP64 forward reference for the entire ResNet is intentionally NOT claimed.
    # Full-net grad correctness is checked using the loss function directly.
    named=dict(model.named_parameters())
    selected=[key for key in ('conv1.weight','layer1[0].bn1.weight',
                'layer2[0].conv1.weight','fc.weight','fc.bias')
              if key in named and named[key].grad is not None]
    if not selected:
        raise RuntimeError('No suitable named parameters for directional FD')
    grad_cpu={key:cp.asnumpy(named[key].grad).astype(np.float64) for key in selected}
    original={key:cp.asnumpy(snapshot[key]) for key in selected}
    rng=np.random.default_rng(args.seed+2027)
    batch_x,batch_y=batch

    def loss_at(name,altered):
        restore(model,snapshot)
        base.configure(model,c)
        named[name].data[...] = cp.asarray(altered,dtype=named[name].data.dtype)
        with base.pool_backward(c):
            value=MSELoss()(model(batch_x),batch_y)
            sync()
        return float(cp.asnumpy(value.data))

    for name in selected:
        p0=original[name]
        g=grad_cpu[name]
        gnorm=float(np.linalg.norm(g.ravel()))
        if not np.isfinite(gnorm):raise FloatingPointError(f'{name} grad norm nonfinite')
        if gnorm < 1e-20:
            rows.append(dict(group=pair.name,scope='resnet',name='grad_fd/'+name,
                 method='central_difference_FP32',oracle='loss_finite_difference',
                 max_abs=None,max_rel=None,bad=None,count=0,status='INCONCLUSIVE_FP32',
                 reason='analytical_gradient_norm_zero'))
            continue
        rnd=rng.standard_normal(g.shape)
        rnd/=np.linalg.norm(rnd.ravel())
        direction=g/gnorm+0.2*rnd
        direction/=np.linalg.norm(direction.ravel())
        # Different steps expose truncation (large h) versus FP32 cancellation (small h).
        for h in args.fd_steps:
            plus=np.asarray(p0.astype(np.float64)+h*direction,dtype=np.float32)
            minus=np.asarray(p0.astype(np.float64)-h*direction,dtype=np.float32)
            lp=loss_at(name,plus)
            lm=loss_at(name,minus)
            fd=(lp-lm)/(2.*h)
            # Actual effective FP32 perturbation, avoids blaming quantization
            # of weight storage on an incorrect analytic gradient.
            effective=(plus.astype(np.float64)-minus.astype(np.float64))/(2.*h)
            predicted=float(np.sum(g*effective,dtype=np.float64))
            diff=abs(fd-predicted)
            rel=diff/max(abs(fd),abs(predicted),1e-8)
            # Conservative FP32 cancellation bound (scaled by observed MSE).
            noise=(32.*np.finfo(np.float32).eps*max(abs(lp),abs(lm),1e-3))/(2.*h)
            sufficient=(abs(fd)*h >= 10*noise*h and abs(predicted)*h >= 10*noise*h)
            bad=int(diff>args.fd_atol+args.fd_rtol*abs(predicted)) if sufficient else None
            status=('INCONCLUSIVE_FP32' if not sufficient else
                    ('OUTSIDE_TOL' if bad else 'PASS'))
            rows.append(dict(group=pair.name,scope='resnet',name='grad_fd/'+name,
                method='central_difference_FP32',oracle='loss_finite_difference',
                step=h,fd_slope=fd,backprop_slope=predicted,fp32_noise_floor=noise,
                max_abs=diff,max_rel=rel,bad=bad,count=1 if sufficient else 0,
                status=status,reason='' if sufficient else 'FP32_loss_cancellation',
                atol=args.fd_atol,rtol=args.fd_rtol))
    restore(model,snapshot)
    return rows


def timed_full_arm(model, snapshot, c, batches, args):
    from mytorch.loss import MSELoss
    restore(model,snapshot)
    base.configure(model,c)
    opt=base.make_optimizer(model,c,args)
    criterion=MSELoss()
    with base.pool_backward(c):
        for i in range(args.warmup):
            single_train_step(model,opt,criterion,batches[i%len(batches)])
        sync()
        # Restore params, BN stats, and optimizer moments by constructing a
        # fresh optimizer after warmup. Not in the timing interval.
        restore(model,snapshot)
        opt=base.make_optimizer(model,c,args)
        sync()
        begin=cp.cuda.Event(); end=cp.cuda.Event()
        begin.record()
        t0=time.perf_counter()
        for i in range(args.steps):
            single_train_step(model,opt,criterion,batches[i%len(batches)])
        end.record(); end.synchronize()
        wall_ms=(time.perf_counter()-t0)*1000/args.steps
        event_ms=cp.cuda.get_elapsed_time(begin,end)/args.steps
    return wall_ms,event_ms


def time_unit(model,snapshot,pair,x_array,target,phase,c,fixtures,args):
    """GPU event times; backward-only prepares graph OUTSIDE timing."""
    from mytorch.loss import MSELoss
    restore(model,snapshot)
    base.configure(model,c)
    if pair.name=='ADAM':
        opt=base.make_optimizer(model,c,args)
        attach_grads(model,fixtures)
        with base.pool_backward(c):
            for _ in range(args.unit_warmup):
                opt.step()
            sync()
            restore(model,snapshot)
            opt=base.make_optimizer(model,c,args)
            attach_grads(model,fixtures)
            start=cp.cuda.Event(); end=cp.cuda.Event()
            start.record(); wall_start=time.perf_counter()
            for _ in range(args.unit_iters):
                opt.step()
            end.record(); end.synchronize()
            return (time.perf_counter()-wall_start)*1000/args.unit_iters, cp.cuda.get_elapsed_time(start,end)/args.unit_iters

    mod=get_module(model,pair.module_path)
    def run_before():
        # Preserve the same weights across all modes and iterations; no
        # optimizer runs in isolated module tests.
        for p in mod.parameters():
            p.grad=None
        x,out,loss=invoke_unit(model,pair,x_array,target,
                               phase if phase=='forward' else 'backward',
                               finish=False)
        return x,out,loss
    with base.pool_backward(c):
        if phase=='backward':
            # Full forward+MSE occurs outside timing; measure autograd BWD only.
            records=[]
            for i in range(args.unit_warmup+args.unit_iters):
                _,out,loss=run_before()
                sync()
                start=cp.cuda.Event();end=cp.cuda.Event()
                start.record(); t0=time.perf_counter(); loss.backward()
                end.record();end.synchronize()
                if i>=args.unit_warmup:
                    records.append(((time.perf_counter()-t0)*1000, cp.cuda.get_elapsed_time(start,end)))
            return (statistics.mean(x[0] for x in records), statistics.mean(x[1] for x in records))
        def work():
            for p in mod.parameters():
                p.grad=None
            invoke_unit(model,pair,x_array,target,phase,finish=True)
        for _ in range(args.unit_warmup):
            work()
        sync()
        # BN buffer drift from warmup isn't part of timed scope.
        restore(model,snapshot)
        base.configure(model,c)
        sync()
        start=cp.cuda.Event();end=cp.cuda.Event()
        start.record();t0=time.perf_counter()
        for _ in range(args.unit_iters):
            work()
        end.record();end.synchronize()
        return ((time.perf_counter()-t0)*1000/args.unit_iters,
                cp.cuda.get_elapsed_time(start,end)/args.unit_iters)


def segmented_errors(numeric_rows, is_unit):
    """Keep forward/gradient/update errors separate in the final CSV."""
    groups = {
        'output': ('output', 'logits'),
        'loss': ('loss',),
        'input_grad': ('input_grad',),
        'parameter_grad': ('grad/',),
        'buffer': ('buffer/',),
        'updated_parameter': ('updated/', 'param/'),
        'optimizer_moments': ('moment1/', 'moment2/', 'step/'),
        'gradient_fd': ('grad_fd/',),
    }
    result = {}
    for label, prefixes in groups.items():
        selected = [r for r in numeric_rows if any(r['name'].startswith(prefix) for prefix in prefixes)]
        result[label+'_max_abs'] = max((r['max_abs'] for r in selected if r.get('max_abs') is not None), default=None)
        result[label+'_outside_tol'] = sum(int(r.get('bad') or 0) for r in selected) if selected else None
    return result


def summarise_latency(rows, unit, numeric):
    output=[]
    for pair in PAIRS:
        phases = PHASES[pair.name] if unit else ('complete_training_step',)
        for phase in phases:
            subset=[r for r in rows if r['operator']==pair.name and r['phase']==phase]
            ref=[r for r in subset if r['mode']=='reference']
            opt=[r for r in subset if r['mode']=='cuda']
            if not ref or not opt:
                continue
            a=statistics.mean(r['wall_ms'] for r in ref)
            b=statistics.mean(r['wall_ms'] for r in opt)
            ea=statistics.mean(r['gpu_event_ms'] for r in ref)
            eb=statistics.mean(r['gpu_event_ms'] for r in opt)
            # Use SAME metric for both arms. Standalone backward-only is
            # fundamentally event-oriented; entire net is wall oriented.
            speedup=(ea/eb if unit else a/b)
            n=[x for x in numeric if x['group']==pair.name and
               x['scope']==('standalone' if unit else 'resnet')]
            if unit and phase=='forward':
                n=[x for x in n if x['name']=='output' or x['name']=='loss'
                   or x['name'].startswith('buffer/')]
            elif unit and phase=='backward':
                n=[x for x in n if x['name']=='input_grad'
                   or x['name'].startswith('grad/')]
            ag=aggregate_error(n)
            output.append(dict(operator=pair.name, description=pair.description,
                phase=phase, source_module=pair.module_path,
                reference_context=str(pair.reference), cuda_context=str(pair.optimized),
                repeats=len(ref), baseline_mean_wall_ms=a, cuda_mean_wall_ms=b,
                baseline_mean_gpu_event_ms=ea, cuda_mean_gpu_event_ms=eb,
                speedup=speedup, speedup_metric='gpu_event_ms' if unit else 'wall_ms',
                saved_mean_wall_ms=a-b, max_abs_error=ag['max_abs'],
                max_relative_error=ag['max_rel'],
                numeric_reference=('NumPy FP64 analytic formula' if unit else
                                   'NumPy FP64 MSE and sampled central finite difference'),
                numeric_status=ag['status'],
                outside_tol_elements=ag['bad'], compared_elements=ag['count'],
                worst_error_tensor=ag['worst'],
                verification=ag['status'],
                **segmented_errors(n,unit)))
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',choices=['real','synthetic'],default='real')
    ap.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parent/'data')
    ap.add_argument('--outdir',type=Path,default=Path('profile_reports/operator_numerical_fp64_b2'))
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--height',type=int,default=80)
    ap.add_argument('--width',type=int,default=160)
    ap.add_argument('--val-fraction',type=float,default=.2)
    ap.add_argument('--gap',type=int,default=20)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--preload-batches',type=int,default=2)
    ap.add_argument('--warmup',type=int,default=5)
    ap.add_argument('--steps',type=int,default=20)
    ap.add_argument('--unit-warmup',type=int,default=5)
    ap.add_argument('--unit-iters',type=int,default=30)
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--atol',type=float,default=1e-4)
    ap.add_argument('--rtol',type=float,default=1e-3)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--fd-steps',type=float,nargs='+',default=[0.01,0.03,0.1],
                    help='Directional finite difference steps for full network (FP32)')
    ap.add_argument('--fd-atol',type=float,default=1e-3)
    ap.add_argument('--fd-rtol',type=float,default=0.10)
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--strict',action='store_true',help='Fail if any value outside numerical tolerance')
    ap.add_argument('--no-route-gate',action='store_true',help='Disable existing native-call routing probes')
    ap.add_argument('--gpu',type=int,default=0,help='CUDA logical GPU ID')
    ap.add_argument('--only',default='',help='Comma-separated groups, e.g. BN,P1,P4C,ADAM')
    args=ap.parse_args()
    if min(args.batch,args.height,args.width,args.preload_batches,args.unit_iters,args.repeats,args.steps)<=0:
        ap.error('Batch, dimensions, iterations, repeats and steps must be positive')
    if min(args.warmup,args.unit_warmup)<0:
        ap.error('warmup values must be nonnegative')
    if not (math.isfinite(args.atol) and math.isfinite(args.rtol) and args.atol>=0 and args.rtol>=0):
        ap.error('invalid tolerances')
    if not args.fd_steps or any(h<=0 or not math.isfinite(h) for h in args.fd_steps):
        ap.error('fd-steps must be finite and positive')
    choices={n.strip().upper() for n in args.only.split(',') if n.strip()}
    unknown=choices-{p.name for p in PAIRS}
    if unknown:ap.error('Unknown groups: '+', '.join(sorted(unknown)))
    pairs=[p for p in PAIRS if not choices or p.name in choices]
    out=args.outdir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    cp.cuda.Device(args.gpu).use()
    np.random.seed(args.seed);cp.random.seed(args.seed)
    batches, data_desc=load_batches(args)
    model=make_model(args)
    base.configure(model,cfg('BASE'))
    initial=snap(model)
    print('GPU:',cp.cuda.runtime.getDeviceProperties(args.gpu)['name'])
    print('Loss=MSE, GEMM=CuPy for timing only; numerical oracle=NumPy FP64; input shape=', tuple(batches[0][0].data.shape), ';',data_desc,flush=True)
    shapes=capture_shapes(model,batches[0][0])
    restore(model,initial)
    save_json(out/'manifest.json',dict(args=vars(args),dataset=data_desc,
              gpu_name=str(cp.cuda.runtime.getDeviceProperties(args.gpu)['name']),
              note='v3: batch=2, 3x80x160; oracle=NumPy float64 analytic and full-net directional finite differences; CuPy ONLY for timing',
              module_shapes={k:list(v) for k,v in shapes.items()},
              explicit_pair_contexts=[dict(group=p.name,baseline=str(p.reference),optimized=str(p.optimized)) for p in pairs]))
    all_numeric=[]
    unit_trials=[]
    resnet_trials=[]
    fixtures=adam_grad_fixture(model,args)
    print('\n[1] NUMERICAL CHECKS: independent NumPy FP64 mathematical reference + directional finite differences')
    for p in pairs:
        print(f'  {p.name}: {p.description}',flush=True)
        if p.name=='ADAM':
            num_unit=adam_numeric(model,initial,p,fixtures,args)
        else:
            shape=shapes[p.module_path]
            x_arr=make_unit_data(shape,args.seed+len(p.name)*31)
            target=make_unit_target(model,p,x_arr)
            restore(model,initial)
            num_unit=unit_numeric(model,initial,p,x_arr,target,args)
        all_numeric.extend(num_unit)
        restore(model,initial)
        if not args.no_route_gate:
            for c in (p.reference,p.optimized):
                base.configure(model,c)
                optimizer=base.make_optimizer(model,c,args)
                result=base.route_probe(model,optimizer,c,batches[0],cp)
                if not result['passed']:
                    raise AssertionError(f'{p.name}/{c.name}: native route gate failed')
                restore(model,initial)
        full=full_numeric(model,initial,p,batches[0],args)
        all_numeric.extend(full)
        u=aggregate_error(num_unit);f=aggregate_error(full)
        print(f'      isolated FP64 max_abs={u["max_abs"]:.3e}, {u["status"]}; '
              f'ResNet FD max_abs={f["max_abs"]:.3e}, {f["status"]}',flush=True)
        if args.strict and (u['status']!='PASS' or f['status']!='PASS'):
            write_csv(out/'numeric_details.csv',all_numeric)
            raise AssertionError(f'{p.name}: numerical gate failed (strict mode)')
    write_csv(out/'numeric_details.csv',all_numeric)
    if args.check_only:
        print('[DONE] Numeric and routing gates finished. No performance measurements claimed.')
        return

    print('\n[2] ISOLATED MODULE/SUBGRAPH A/B (GPU events, not raw .cu kernel times)')
    for p in pairs:
        if p.name!='ADAM':
            x_arr=make_unit_data(shapes[p.module_path],args.seed+len(p.name)*31)
            target=make_unit_target(model,p,x_arr)
        else:x_arr=target=None
        for phase in PHASES[p.name]:
            for trial in range(args.repeats):
                order=(('reference',p.reference),('cuda',p.optimized)) if trial%2==0 else (
                    ('cuda',p.optimized),('reference',p.reference))
                for label,c in order:
                    wall,event=time_unit(model,initial,p,x_arr,target,phase,c,fixtures,args)
                    unit_trials.append(dict(operator=p.name,phase=phase,round=trial+1,
                                            mode=label,wall_ms=wall,gpu_event_ms=event,
                                            reference_context=str(p.reference),cuda_context=str(p.optimized),
                                            unit_shape=str(shapes.get(p.module_path,'82 model parameter tensors'))))
            rows=[r for r in unit_trials if r['operator']==p.name and r['phase']==phase]
            aa=statistics.mean(r['gpu_event_ms'] for r in rows if r['mode']=='reference')
            bb=statistics.mean(r['gpu_event_ms'] for r in rows if r['mode']=='cuda')
            print(f'  {p.name:4s} {phase:17s} CuPy={aa:.4f}ms CUDA={bb:.4f}ms speedup={aa/bb:.3f}x',flush=True)
        write_csv(out/'standalone_trials.csv',unit_trials)
        write_csv(out/'standalone_summary.csv',summarise_latency(unit_trials,True,all_numeric))

    print('\n[3] FULL ResNet18: only one named optimization differs per pair')
    for p in pairs:
        for trial in range(args.repeats):
            order=(('reference',p.reference),('cuda',p.optimized)) if trial%2==0 else (
                ('cuda',p.optimized),('reference',p.reference))
            for label,c in order:
                wall,event=timed_full_arm(model,initial,c,batches,args)
                resnet_trials.append(dict(operator=p.name,phase='complete_training_step',
                    round=trial+1,mode=label,wall_ms=wall,gpu_event_ms=event,
                    reference_context=str(p.reference),cuda_context=str(p.optimized)))
        rows=[r for r in resnet_trials if r['operator']==p.name]
        a=statistics.mean(r['wall_ms'] for r in rows if r['mode']=='reference')
        b=statistics.mean(r['wall_ms'] for r in rows if r['mode']=='cuda')
        print(f'  {p.name:4s} BASE={a:.4f}ms CUDA={b:.4f}ms step speedup={a/b:.3f}x',flush=True)
        write_csv(out/'resnet_trials.csv',resnet_trials)
        write_csv(out/'resnet_summary.csv',summarise_latency(resnet_trials,False,all_numeric))
    print('[DONE]',out,flush=True)
    print('standalone_summary.csv; resnet_summary.csv; numeric_details.csv; both trials CSVs')


if __name__=='__main__':
    main()
