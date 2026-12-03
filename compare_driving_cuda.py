"""Real driving-data CuPy/CUDA training A/B; GEMM stays CuPy, loss stays MSE.

Run with donkey-env Python. See COMPARE_DRIVING_CUDA.md for measurement scope.
Production model/operators and train_driving.py are not modified.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

# Apply identically in the parent and every fresh worker, before importing CuPy.
# Avoid Windows CUB/nvcc host-compiler incompatibilities; recorded in manifest.
os.environ['CUPY_ACCELERATORS'] = ''
import numpy as np
from profile_driving import Resources, METRICS, HIDDEN, table
from train_driving import (write_json, validate, save_checkpoint, PREPROCESS,
                           numpy_array)

ROOT = Path(__file__).absolute().parent


@dataclass(frozen=True)
class Stage:
    name: str
    bn: bool = False
    max_fwd: bool = False
    p1: bool = False
    p2: bool = False
    p3: bool = False
    p4b: bool = False
    p4c: bool = False
    fused_adam: bool = False


STAGES = [Stage('BASE')]
for name, flag in [('BN', 'bn'), ('MFWD', 'max_fwd'), ('P1', 'p1'),
                   ('P2', 'p2'), ('P3', 'p3'), ('P4B', 'p4b'),
                   ('P4C', 'p4c'), ('CUDA', 'fused_adam')]:
    STAGES.append(replace(STAGES[-1], name=name, **{flag: True}))


def module_walk(root):
    from mytorch.modules import Module
    seen = set()
    def visit(obj):
        if isinstance(obj, Module):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            yield obj
            for key, value in vars(obj).items():
                if not key.startswith('_'):
                    yield from visit(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                yield from visit(value)
        elif isinstance(obj, dict):
            for value in obj.values():
                yield from visit(value)
    yield from visit(root)


def configure(model, cfg):
    from model.resnet import set_p4c_fusion
    from mytorch.modules import Conv2d, BatchNorm2d, ReLU, MaxPool, AdaptiveAvgPool2d
    set_p4c_fusion(model, cfg.p4c)
    for mod in module_walk(model):
        if hasattr(mod, 'gemm_backend') and mod.gemm_backend != 'cupy':
            raise AssertionError('Self-written GEMM must never enter this comparison')
        if isinstance(mod, Conv2d):
            mod.im2col_backend = mod.col2im_backend = 'cuda' if cfg.p1 else 'cupy'
        elif isinstance(mod, BatchNorm2d):
            mod.backend = 'cuda' if cfg.bn else 'cupy'
        elif isinstance(mod, ReLU):
            mod.backward_backend = 'cuda' if cfg.p4b else 'cupy'
        elif isinstance(mod, MaxPool):
            mod.pool_backend = 'cuda' if cfg.max_fwd else 'cupy'
        elif isinstance(mod, AdaptiveAvgPool2d):
            mod.pool_backend = 'cuda' if cfg.p2 else 'cupy'


@contextmanager
def pool_backward(cfg):
    # Existing native dispatch ties P3 to CUDA forward. This symmetric wrapper
    # is needed only to distinguish MFWD/P1/P2 from P3 in the nine-stage suite.
    from mytorch.function import MaxPoolOp, _ExtremumPoolOp
    selected = MaxPoolOp.backward if cfg.p3 else _ExtremumPoolOp.backward
    with patch.object(MaxPoolOp, 'backward', selected):
        yield


def state_hash(state):
    h = hashlib.sha256()
    for name, arr in sorted(state.items()):
        arr = np.ascontiguousarray(arr)
        h.update(name.encode()); h.update(str(arr.shape).encode())
        h.update(arr.dtype.str.encode()); h.update(arr.tobytes())
    return h.hexdigest()


def stats(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return dict(count=len(values), mean=statistics.mean(values) if values else None,
                median=statistics.median(values) if values else None,
                min=min(values) if values else None, max=max(values) if values else None)


def summarize(rows, resources, windows):
    """Raw hardware samples, never duplicated/weighted by the number of steps."""
    measured = [r for r in rows if not r['warmup']]
    selected = [r for r in resources if any(a <= r['perf_ns'] <= b for a, b in windows)]
    result = {}
    for key in METRICS:
        source = selected if key in METRICS[:6] else measured
        # Recompute peak over selected windows; don't inherit warmup/validation peak.
        field = 'gpu_memory_mib' if key == 'gpu_memory_peak_mib' else key
        result[key] = stats([r.get(field) for r in source])
    seconds = sum((end-start)/1e9 for start, end in windows)
    samples = sum(r['batch_samples'] for r in measured)
    peak = result['gpu_memory_peak_mib']['max']
    result['gpu_memory_peak_mib']['value'] = peak
    result['samples_per_sec']['value'] = samples/seconds if seconds else None
    return dict(metrics=result, measured_steps=len(measured), measured_samples=samples,
                measured_wall_seconds=seconds, resource_samples=len(selected),
                metric_coverage=all(result[k]['count'] for k in METRICS),
                hardware_scope='selected physical GPU / system CPU; sampled peak only',
                throughput_scope='actual measured samples / contiguous measured training windows; validation/checkpoint excluded')


def make_optimizer(model, cfg, args):
    from mytorch.optim import Adam, MultiTensorFusedAdam
    cls = MultiTensorFusedAdam if cfg.fused_adam else Adam
    return cls(model.parameters(), lr=args.lr, eps=1e-10, weight_decay=0,
               betas=(0.9, 0.999))


def finite_parameters(model, cp):
    checks = []
    for name, p in model.named_parameters():
        if p.grad is None:
            raise AssertionError('Missing gradient: '+name)
        checks.extend([cp.all(cp.isfinite(p.data)), cp.all(cp.isfinite(p.grad))])
    if not bool(cp.all(cp.stack(checks)).item()):
        raise FloatingPointError('Nonfinite parameter/gradient')


def route_probe(model, opt, cfg, batch, cp):
    """Untimed real-image train step. Fail if any intended native route is absent."""
    from mytorch import function as fn
    from mytorch.loss import MSELoss
    from mytorch.cuda import (im2col_cuda, col2im_cuda, global_avgpool_cuda,
                              maxpool_cuda, maxpool_backward_cuda, relu_backward_cuda,
                              batchnorm_cuda_precise, batchnorm_backward_v2,
                              bn_add_relu_p4c, multitensor_adam)
    counts = Counter()
    def wrap(original, name):
        @functools.wraps(original)
        def run(*a, **kw):
            counts[name] += 1
            return original(*a, **kw)
        return run
    old_gemm, old_matmul = fn._gemm, fn.MatMul.forward
    def gemm(a, b, xp, backend='cupy'):
        if backend != 'cupy':
            raise AssertionError('Non-CuPy GEMM')
        return wrap(old_gemm, 'gemm')(a, b, xp, backend=backend)
    def matmul(self, a, b, backend='cupy'):
        if backend != 'cupy':
            raise AssertionError('Non-CuPy MatMul')
        return wrap(old_matmul, 'matmul')(self, a, b, backend=backend)
    hooks = [(im2col_cuda, 'im2col_cuda', 'im2col'),
             (col2im_cuda, 'col2im_cuda', 'col2im'),
             (global_avgpool_cuda, 'global_avgpool_forward_cuda', 'gap_fwd'),
             (global_avgpool_cuda, 'global_avgpool_backward_cuda', 'gap_bwd'),
             (maxpool_cuda, 'maxpool_cuda', 'max_fwd'),
             (maxpool_backward_cuda, 'maxpool_backward_cuda', 'max_bwd'),
             (relu_backward_cuda, 'relu_backward_cuda', 'relu_bwd'),
             (batchnorm_cuda_precise, 'batchnorm_train_cuda', 'bn_fwd'),
             (batchnorm_backward_v2, 'batchnorm_backward_train_cuda_v2', 'bn_bwd'),
             (bn_add_relu_p4c.FusedBNAddReLUP4COp, 'forward', 'fusion_fwd'),
             (bn_add_relu_p4c.FusedBNAddReLUP4COp, 'backward', 'fusion_bwd'),
             (multitensor_adam.MultiTensorAdamKernel, 'launch', 'adam')]
    with ExitStack() as stack:
        stack.enter_context(pool_backward(cfg))
        stack.enter_context(patch.object(fn, '_gemm', gemm))
        stack.enter_context(patch.object(fn.MatMul, 'forward', matmul))
        for obj, attr, label in hooks:
            stack.enter_context(patch.object(obj, attr, wrap(getattr(obj, attr), label)))
        x, y = [v.cuda() for v in batch]
        opt.zero_grad()
        pred = model(x)
        if pred.data.shape != y.data.shape or y.data.shape[1] != 1:
            raise AssertionError('Driving regression requires matching [N,1]')
        loss = MSELoss()(pred, y)
        loss.backward(); opt.step(); cp.cuda.get_current_stream().synchronize()
        finite_parameters(model, cp)
        prediction = cp.asnumpy(pred.data).tolist()
        loss_value = float(loss.data)
    expected = dict(gemm=61, matmul=1, im2col=20 if cfg.p1 else 0,
                    col2im=19 if cfg.p1 else 0, gap_fwd=int(cfg.p2), gap_bwd=int(cfg.p2),
                    max_fwd=int(cfg.max_fwd), max_bwd=int(cfg.p3),
                    relu_bwd=(9 if cfg.p4c else 17) if cfg.p4b else 0,
                    bn_fwd=(12 if cfg.p4c else 20) if cfg.bn else 0,
                    bn_bwd=20 if cfg.bn else 0, fusion_fwd=8 if cfg.p4c else 0,
                    fusion_bwd=8 if cfg.p4c else 0, adam=int(cfg.fused_adam))
    if any(counts[k] != v for k, v in expected.items()):
        raise AssertionError('Route mismatch: actual=%r expected=%r' % (dict(counts), expected))
    return dict(counts={k: counts[k] for k in expected}, expected=expected, passed=True,
                prediction=prediction, loss=loss_value,
                boundary='Route + finite gradients/updates. Not a full gradient equivalence proof.')


@contextmanager
def phase(cp, name, timings, mode, nvtx):
    diagnostic = mode == 'monitor'
    if diagnostic:
        cp.cuda.get_current_stream().synchronize()
    if nvtx:
        cp.cuda.nvtx.RangePush('phase:'+name)
    start = time.perf_counter_ns()
    try:
        yield
    finally:
        if diagnostic:
            cp.cuda.get_current_stream().synchronize()
        if nvtx:
            cp.cuda.nvtx.RangePop()
        timings[name+'_ms'] = (time.perf_counter_ns()-start)/1e6 if diagnostic else None


@contextmanager
def source_ranges(cp, enabled, output):
    """Optional Python launch-site NVTX only, excluded from normal A/B runs."""
    if not enabled:
        yield
        return
    from mytorch.function import Conv2dOp, BatchNorm2dOp
    from mytorch.cuda.bn_add_relu_p4c import FusedBNAddReLUP4COp
    from mytorch.optim import Adam, MultiTensorFusedAdam
    sources = {}
    def traced(fn):
        label = fn.__module__+'.'+fn.__qualname__
        source = Path(inspect.getsourcefile(fn)).absolute()
        sources[label] = dict(file=str(source), line=inspect.getsourcelines(fn)[1],
                              sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        @functools.wraps(fn)
        def call(*a, **kw):
            cp.cuda.nvtx.RangePush('src:'+label)
            try:
                return fn(*a, **kw)
            finally:
                cp.cuda.nvtx.RangePop()
        return call
    with ExitStack() as stack:
        for cls, attrs in [(Conv2dOp, ['forward','backward']),
                           (BatchNorm2dOp, ['forward','backward']),
                           (FusedBNAddReLUP4COp, ['forward','backward']),
                           (Adam, ['step']), (MultiTensorFusedAdam, ['step'])]:
            for attr in attrs:
                stack.enter_context(patch.object(cls, attr, traced(getattr(cls, attr))))
        write_json(output/'sources.json', sources)
        yield


def worker(args):
    import cupy as cp
    from mytorch import Dataloader, split_driving_log
    from mytorch.loss import MSELoss
    from model.resnet import ResNet18Original
    cp.cuda.Device(args.gpu).use()
    cfg = next(s for s in STAGES if s.name == args.stage)
    out = Path(args.output).absolute()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Worker output must be empty: '+str(out))
    np.random.seed(args.seed); cp.random.seed(args.seed)
    train, val = split_driving_log(args.data_root, val_fraction=args.val_fraction,
        gap=args.gap, height=args.height, width=args.width, seed=args.seed,
        augment=not args.no_augment)
    train_loader = Dataloader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = Dataloader(val, batch_size=args.batch_size, shuffle=False)
    if args.warmup >= min(len(train_loader), args.steps or len(train_loader)):
        raise ValueError('Each epoch must contain more steps than --warmup')
    model = ResNet18Original(num_classes=1, backend='cuda', gemm_backend='cupy').cuda()
    configure(model, cfg)
    with np.load(args.initial, allow_pickle=False) as z:
        initial = {k:z[k] for k in z.files}
    model.load_state_dict(initial)
    initial_hash = state_hash(model.state_dict())
    optimizer = make_optimizer(model, cfg, args)
    # Unaugmented first real batch for comparable gate outputs across all stages.
    probe = next(iter(val_loader))
    route = route_probe(model, optimizer, cfg, probe, cp)
    write_json(out/'routes.json', route)
    # Remove ALL probe updates, BN running-stat mutations and optimizer state.
    model.load_state_dict(initial)
    for p in model.parameters():
        p.grad = None
    del optimizer
    optimizer = make_optimizer(model, cfg, args)
    assert state_hash(model.state_dict()) == initial_hash
    del initial, probe
    csv_hash = hashlib.sha256(train.csv_path.read_bytes()).hexdigest()
    config = dict(vars(args), stage_config=asdict(cfg), loss='MSE', num_classes=1,
                  gemm_backend='cupy', initial_sha256=initial_hash, csv_sha256=csv_hash,
                  preprocess=PREPROCESS, train_samples=len(train), val_samples=len(val),
                  cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  cuda_driver=cp.cuda.runtime.driverGetVersion(),
                  gpu_name=cp.cuda.runtime.getDeviceProperties(args.gpu)['name'].decode(),
                  cupy_accelerators=os.environ['CUPY_ACCELERATORS'])
    write_json(out/'config.json', config)
    write_json(out/'split.json', dict(train=list(train.indices), val=list(val.indices)))
    resources = Resources(out, args.interval, args.smi_gpu) if args.mode == 'monitor' else None
    rows, history, windows, orders, resource_rows = [], [], [], [], []
    criterion, best = MSELoss(), None
    try:
        if resources:
            resources.start()
        with pool_backward(cfg), source_ranges(cp, args.nvtx, out):
            for epoch in range(1, args.epochs+1):
                np.random.seed((args.seed+epoch) % 2**32)
                cp.random.seed((args.seed+epoch) % 2**32)
                train.set_epoch(epoch)
                iterator = iter(train_loader)
                nsteps = min(len(train_loader), args.steps or len(train_loader))
                order = [int(train.indices[i]) for i in train_loader.indices[:nsteps*args.batch_size]]
                orders.append(dict(epoch=epoch, csv_rows=order))
                model.train()
                cp.cuda.get_current_stream().synchronize()
                epoch_start = time.perf_counter_ns()
                measured_start = None
                train_squared = samples = 0
                for step in range(1, nsteps+1):
                    start = time.perf_counter_ns()
                    if step == args.warmup+1:
                        measured_start = start
                    if args.nvtx:
                        cp.cuda.nvtx.RangePush('step:%d:%d' % (epoch, step))
                        if step == args.warmup+1:
                            cp.cuda.nvtx.RangePush('ncu_target')
                    times = {}
                    with phase(cp, 'data_load', times, args.mode, args.nvtx):
                        images, labels = next(iterator)
                    count = images.data.shape[0]
                    with phase(cp, 'h2d', times, args.mode, args.nvtx):
                        images, labels = images.cuda(), labels.cuda()
                    with phase(cp, 'zero_grad', times, args.mode, args.nvtx):
                        optimizer.zero_grad()
                    with phase(cp, 'forward', times, args.mode, args.nvtx):
                        prediction = model(images)
                        if prediction.data.shape != labels.data.shape:
                            raise AssertionError('Prediction/target shape mismatch')
                        loss = criterion(prediction, labels)
                    with phase(cp, 'backward', times, args.mode, args.nvtx):
                        loss.backward()
                    with phase(cp, 'optimizer', times, args.mode, args.nvtx):
                        optimizer.step()
                    cp.cuda.get_current_stream().synchronize()
                    end = time.perf_counter_ns()
                    if args.nvtx:
                        if step == args.warmup+1:
                            cp.cuda.nvtx.RangePop()
                        cp.cuda.nvtx.RangePop()
                    value = float(loss.data)
                    if not math.isfinite(value):
                        raise FloatingPointError('Nonfinite training loss')
                    train_squared += value*count; samples += count
                    pool = cp.get_default_memory_pool()
                    row = dict(epoch=epoch, step=step, warmup=step <= args.warmup,
                        batch_samples=count, start_ns=start, end_ns=end,
                        step_ms=(end-start)/1e6, **times, loss=value,
                        samples_per_sec=count/((end-start)/1e9),
                        pool_used_mib=pool.used_bytes()/2**20,
                        pool_reserved_mib=pool.total_bytes()/2**20)
                    # Per-step resource values are a convenience only. Aggregates
                    # below use independent samples restricted to train windows.
                    if resources:
                        with resources.lock:
                            latest = dict(resources.latest)
                        row.update({k:latest.get(k) for k in METRICS[:6]})
                        row['resource_age_ms'] = (end-latest['perf_ns'])/1e6 if latest else None
                    else:
                        row.update({k:None for k in METRICS[:6]})
                        row['resource_age_ms'] = None
                    rows.append(row)
                    del loss, prediction, images, labels
                epoch_end = time.perf_counter_ns()
                windows.append((measured_start, end))
                finite_parameters(model, cp)
                validation, predictions = validate(model, val_loader, cp, args)
                record = dict(epoch=epoch, full_epoch=samples == len(train) and validation['samples'] == len(val),
                    train_samples=samples, train_mse=train_squared/samples,
                    train_seconds=(epoch_end-epoch_start)/1e9,
                    train_samples_per_sec=samples/((epoch_end-epoch_start)/1e9),
                    **{'val_'+k:v for k,v in validation.items()})
                history.append(record)
                improved = best is None or validation['mse'] < best
                best = validation['mse'] if improved else best
                if args.checkpoints:
                    metadata = dict(config=config, epoch=epoch, csv_sha256=csv_hash,
                        architecture='ResNet18Original', num_classes=1, preprocess=PREPROCESS,
                        best_mse=best, history=history, bad_epochs=0)
                    if improved:
                        save_checkpoint(out/'best.npz', model, optimizer, metadata)
                    save_checkpoint(out/'last.npz', model, optimizer, metadata)
                table(out/'history.csv', history)
                table(out/'last_predictions.csv', predictions)
                table(out/'metrics.csv', rows)
                write_json(out/'data_order.json', orders)
                print('%s %s epoch %d: train MSE=%.6f val MSE=%.6f, %.2fs, full=%s' %
                      (cfg.name,args.mode,epoch,record['train_mse'],validation['mse'],
                       record['train_seconds'],record['full_epoch']), flush=True)
    finally:
        if resources:
            resources.close()
            resource_rows = resources.rows
        table(out/'metrics.csv', rows)
    summary = summarize(rows, resource_rows, windows)
    summary.update(stage=cfg.name, mode=args.mode, initial_sha256=initial_hash,
        csv_sha256=csv_hash, data_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),
        full_epochs=all(r['full_epoch'] for r in history), epochs=len(history),
        final_val_mse=history[-1]['val_mse'], best_val_mse=best,
        route_passed=route['passed'], resource_errors=resources.errors if resources else [],
        timing='phase-synchronized wall time' if args.mode=='monitor' else 'step-end synchronized wall time, no phase synchronization/hardware sampler',
        forward_scope='model forward + MSE loss', data_load_scope='real decode/augmentation/collation; H2D reported separately',
        warmup_scope='first N steps of EACH epoch excluded from summary, but trained and included in epoch loss',
        pool_used_peak_mib=max(r['pool_used_mib'] for r in rows),
        pool_reserved_peak_mib=max(r['pool_reserved_mib'] for r in rows),
        pool_scope='step-boundary snapshots of CuPy pool, NOT exact transient allocation peak')
    write_json(out/'summary.json', summary)


def run_order(round_index, suite):
    names = [s.name for s in STAGES] if suite == 'ablation' else ['BASE','CUDA']
    return names if round_index % 2 else list(reversed(names))


def report(out, runs):
    perf, hardware, pairs = [], [], []
    for run in runs:
        s = run['summary']
        common = {k:run[k] for k in ('round','stage','mode')}
        common.update(full_epochs=s['full_epochs'], final_val_mse=s['final_val_mse'])
        for keys, dest in [(METRICS[6:],perf), (METRICS[:6],hardware)]:
            row = dict(common)
            for key in keys:
                for stat in ('count','mean','median','min','max'):
                    row[key+'_'+stat] = s['metrics'][key][stat]
                if 'value' in s['metrics'][key]:
                    row[key] = s['metrics'][key]['value']
            dest.append(row)
    for mode in sorted({r['mode'] for r in runs}):
        for rd in sorted({r['round'] for r in runs}):
            subset = {r['stage']:r for r in runs if r['mode']==mode and r['round']==rd}
            if 'BASE' not in subset:
                continue
            base = subset['BASE']
            for name, run in subset.items():
                for key in ('initial_sha256','csv_sha256','data_order_sha256'):
                    if base['summary'][key] != run['summary'][key]:
                        raise AssertionError('Unpaired experiment: '+key)
                ref = np.asarray(base['route']['prediction'])
                got = np.asarray(run['route']['prediction'])
                sanity = bool(np.allclose(got,ref,rtol=1e-3,atol=1e-4))
                pairs.append(dict(round=rd, mode=mode, stage=name,
                    mean_step_speedup=base['summary']['metrics']['step_ms']['mean']/run['summary']['metrics']['step_ms']['mean'],
                    throughput_speedup=run['summary']['metrics']['samples_per_sec']['value']/base['summary']['metrics']['samples_per_sec']['value'],
                    probe_max_abs_error=float(np.max(np.abs(ref-got))),
                    probe_forward_sanity_passed=sanity,
                    boundary='Forward sanity only; no independent-trajectory numerical equivalence claim'))
    table(out/'training_comparison.csv', perf)
    table(out/'resources_comparison.csv', hardware)
    table(out/'paired_comparison.csv', pairs)
    lines = ['# 真实驾驶数据 CuPy / CUDA 训练对比','',
        '两组固定 CuPy GEMM、MSE 回归损失及同一初始模型/数据顺序；CUDA 组使用全部适用的自写算子和 Fused Adam。CrossEntropy、SGD 不属于本任务计算图。','',
        '## 配对性能','', '|模式|配置|配对轮数|step 均值加速比的中位数|吞吐加速比的中位数|', '|---|---|---|---|---|']
    for mode in sorted({p['mode'] for p in pairs}):
        for name in [s.name for s in STAGES]:
            ps = [p for p in pairs if p['mode']==mode and p['stage']==name]
            if ps:
                lines.append('|%s|%s|%d|%.4f×|%.4f×|' % (mode,name,len(ps),
                    statistics.median(p['mean_step_speedup'] for p in ps),
                    statistics.median(p['throughput_speedup'] for p in ps)))
    lines += ['', '## 范围与限制','',
        '- training_comparison.csv：六项训练指标，各轮均值/中位数/极值；samples_per_sec 为实际样本总数除以测量窗口总时间。',
        '- resources_comparison.csv：六项系统指标，来自原始硬件采样；显存峰值为选定训练窗口内 memory.used 最大值。缺失值保持空白。',
        '- monitor 用同频率硬件采样和阶段同步；performance 不启用硬件采样和阶段同步，空白阶段指标不能解读为 0。',
        '- 数据加载为图片解码、预处理、增强和拼 batch；H2D、zero_grad 在单步内单独记列；forward 包含 MSE。',
        '- 每 epoch 的前 N 步标记 warmup，仍参与训练。验证、检查点和路由探针不计入训练指标。',
        '- 所有实验均在新进程内开始，轮次交替执行顺序；操作系统文件缓存、温度和功率仍可能造成偏差。',
        '- 路由探针检验前后向真实调用与数值有限性；同输入前向 allclose 只是健全性检查，不是完整梯度等价证明。',
        '- 独立训练轨迹和验证 MSE 保留原值，不要求两种浮点归约路径训练后逐位一致。', '']
    bad = [p for p in pairs if not p['probe_forward_sanity_passed']]
    lines.append('前向探针：'+('存在超出容差的配置，需先检查 paired_comparison.csv，不能宣布正确性通过。' if bad else '所有已配对配置均通过 rtol=1e-3、atol=1e-4 的前向健全性检查。'))
    for r in runs:
        if r['mode']=='monitor' and not r['summary']['metric_coverage']:
            lines.append('\n监控采样不完整：%s；延长运行或检查 resources.csv。' % r['directory'])
        if not r['summary']['full_epochs']:
            lines.append('\n短测而非完整 epoch：%s。' % r['directory'])
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8-sig')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default=str(ROOT/'data'))
    p.add_argument('--output')
    p.add_argument('--mode', choices=['monitor','performance','both'], default='both')
    p.add_argument('--suite', choices=['ab','ablation'], default='ab')
    for key, default in [('epochs',1),('rounds',3),('batch-size',8),('warmup',5),
                         ('steps',0),('max-val-steps',0),('seed',2026),('gpu',0),
                         ('height',66),('width',200),('gap',20)]:
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--smi-gpu', help='Physical nvidia-smi index or UUID; auto-detected by CUDA PCI bus ID')
    p.add_argument('--interval',type=float,default=1.)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--val-fraction',type=float,default=.2)
    p.add_argument('--turn-threshold',type=float,default=.05)
    p.add_argument('--no-augment',action='store_true')
    p.add_argument('--no-checkpoints',dest='checkpoints',action='store_false')
    p.add_argument('--nvtx',action='store_true',help='Profiler-only source ranges; do not mix with normal A/B')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--stage',choices=[s.name for s in STAGES],default='BASE',help=argparse.SUPPRESS)
    p.add_argument('--initial',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    for key in ('epochs','rounds','batch_size','height','width'):
        if getattr(args,key)<=0:
            p.error(key+' must be positive')
    for key in ('warmup','steps','max_val_steps','seed','gpu','gap'):
        if getattr(args,key)<0:
            p.error(key+' must be nonnegative')
    if args.steps and args.steps<=args.warmup:
        p.error('--steps must exceed --warmup (0 = full epoch)')
    if not math.isfinite(args.interval) or args.interval<.2:
        p.error('--interval must be finite and >=0.2 seconds')
    if not math.isfinite(args.lr) or args.lr<=0 or not 0<args.val_fraction<1:
        p.error('Invalid learning rate or validation fraction')
    if args.worker and (not args.initial or not args.output or args.mode=='both' or not args.smi_gpu):
        p.error('Worker needs --initial, --output, concrete --mode and --smi-gpu')
    if args.nvtx and not args.worker:
        p.error('--nvtx is for generated standalone profiler worker commands only')
    return args


def child_command(args, out, initial, stage, mode):
    cmd=[sys.executable,str(Path(__file__).absolute()),'--worker','--stage',stage,
         '--mode',mode,'--output',str(out),'--initial',str(initial),
         '--data-root',str(Path(args.data_root).absolute()),'--smi-gpu',args.smi_gpu]
    for key in ('epochs','batch_size','warmup','steps','max_val_steps','seed','gpu',
                'height','width','gap','interval','lr','val_fraction','turn_threshold'):
        cmd.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
    if args.no_augment:
        cmd.append('--no-augment')
    if not args.checkpoints:
        cmd.append('--no-checkpoints')
    return cmd


def main(argv=None):
    args=parse_args(argv)
    if args.worker:
        worker(args)
        return
    import cupy as cp
    from model.resnet import ResNet18Original
    cp.cuda.Device(args.gpu).use()
    # Match CUDA logical device to nvidia-smi physical device, including remapping.
    pci=cp.cuda.runtime.deviceGetPCIBusId(args.gpu)
    if isinstance(pci,bytes):
        pci=pci.decode()
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,pci.bus_id,name',
        '--format=csv,noheader'],capture_output=True,text=True,check=True,creationflags=HIDDEN).stdout
    if not args.smi_gpu:
        for line in inventory.splitlines():
            uuid,bus,_=line.split(',',2)
            if bus.strip().lower().split(':')[-2:]==pci.lower().split(':')[-2:]:
                args.smi_gpu=uuid.strip()
                break
        if not args.smi_gpu:
            raise RuntimeError('Cannot match CUDA GPU to nvidia-smi; pass --smi-gpu UUID')
    out=Path(args.output or ROOT/'output'/'driving_cuda_ab'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).absolute()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new empty output directory: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    np.random.seed(args.seed)
    model=ResNet18Original(num_classes=1,backend='cupy',gemm_backend='cupy')
    initial=out/'initial_model.npz'
    np.savez(initial,**model.state_dict())
    del model
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for folder in ('mytorch','model') for p in (ROOT/folder).rglob('*')
             if p.suffix in ('.py','.cu','.dll')}
    sources[Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(out/'manifest.json',dict(config=vars(args),python=sys.version,
        executable=sys.executable,source_sha256=sources,gpu_inventory=inventory,
        architecture='ResNet18Original',loss='MSE',gemm='cupy',cupy_accelerators=''))
    # Keep historical synthetic/classification ablation separate from new data.
    old=ROOT/'profile_reports/resnet18_cuda_cumulative_ablation_summary.csv'
    if old.exists():
        import shutil
        shutil.copyfile(old,out/'historical_synthetic_ablation_NOT_this_run.csv')
    modes=['monitor','performance'] if args.mode=='both' else [args.mode]
    runs=[]
    for rd in range(1,args.rounds+1):
        for mode in modes if rd%2 else list(reversed(modes)):
            for stage in run_order(rd,args.suite):
                dest=out/('round_%02d'%rd)/mode/stage
                dest.parent.mkdir(parents=True,exist_ok=True)
                cmd=child_command(args,dest,initial,stage,mode)
                write_json(out/'current_command.json',cmd)
                print('RUN round=%d mode=%s stage=%s -> %s'%(rd,mode,stage,dest),flush=True)
                log=dest.parent/(stage+'.log')
                with log.open('w',encoding='utf-8') as handle:
                    rc=subprocess.run(cmd,cwd=str(ROOT),stdout=handle,stderr=subprocess.STDOUT,
                        creationflags=HIDDEN).returncode
                if rc:
                    write_json(out/'failure.json',dict(command=cmd,returncode=rc,log=str(log)))
                    raise RuntimeError('Worker failed; inspect '+str(log))
                runs.append(dict(round=rd,mode=mode,stage=stage,directory=str(dest),
                    summary=json.loads((dest/'summary.json').read_text(encoding='utf-8')),
                    route=json.loads((dest/'routes.json').read_text(encoding='utf-8'))))
                report(out,runs)
                print(log.read_text(encoding='utf-8'),flush=True)
    # Concrete commands reuse exactly this initialization/config, in new outputs.
    commands=[]
    def psquote(value):
        return "'"+str(value).replace("'","''")+"'"
    for stage in ('BASE','CUDA'):
        prof=replace_args(args,epochs=1,steps=max(args.warmup+5,10),max_val_steps=1,checkpoints=False)
        cmd=child_command(prof,out/('nsys_'+stage)/'worker',initial,stage,'performance')+['--nvtx']
        commands += ['# '+stage+'; profiler timings are diagnostic only',
            '& nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output '+psquote(out/('nsys_'+stage)/'timeline')+' '+ ' '.join(map(psquote,cmd))]
        cmd=child_command(prof,out/('ncu_'+stage)/'worker',initial,stage,'performance')+['--nvtx']
        commands += ['& ncu --nvtx --nvtx-include '+psquote('ncu_target/')+' --launch-count 8 --section SpeedOfLight --section MemoryWorkloadAnalysis --section SchedulerStats --export '+psquote(out/('ncu_'+stage)/'kernels')+' '+' '.join(map(psquote,cmd)),'']
    # Parent profiler directories must exist; no training data are written here.
    for prefix in ('nsys','ncu'):
        for stage in ('BASE','CUDA'):
            (out/(prefix+'_'+stage)).mkdir(exist_ok=True)
    (out/'profile_commands.ps1').write_text('\n'.join(commands),encoding='utf-8-sig')
    write_json(out/'completed.json',dict(runs=len(runs),report=str(out/'REPORT.md')))
    print('DONE:',out/'REPORT.md',flush=True)


def replace_args(args, **changes):
    return argparse.Namespace(**dict(vars(args),**changes))


if __name__=='__main__':
    main()
