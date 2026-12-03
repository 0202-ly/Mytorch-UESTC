"""Cumulative native ResNet18 CUDA ablation (MyTorch).

Place alongside the ALREADY TESTED v2 ``tests/test_resnet18_fused_adam_ab.py``.
This experiment REUSES its proven snapshot/timing helpers.

Nine cumulative stages (all on same model / same data / same CuPy GEMM):
  0 BASE   CuPy BN, CuPy MaxPool FWD/BWD, CuPy Conv transforms/GAP/ReLU BWD,
           no P4C, native original Adam
  1 BN     + CUDA BatchNorm
  2 MFWD   + CUDA MaxPool forward (backward STILL original CuPy)
  3 P1     + CUDA im2col AND col2im
  4 P2     + CUDA GlobalAvgPool forward/backward
  5 P3     + CUDA MaxPool backward gather (MaxPool forward unchanged)
  6 P4B    + CUDA ReLU backward
  7 P4C    + fused BN2+Add+ReLU2 (8 blocks)
  8 ADAM   + native MultiTensorFusedAdam

Cross-entropy backend='cuda' is FIXED across stages; GEMM='cupy' is FIXED.
P3's old path is selected through a *temporary test-only method dispatch*
(Python wrapper, one call/step, applied symmetrically to all nine stages).
ALL other toggles use native model/module configuration. No production edits.

Example:
  python -m tests.test_resnet18_cuda_ablation --check-only
  python -m tests.test_resnet18_cuda_ablation --warmup 10 --steps 40 --repeats 8
  python -m tests.test_resnet18_cuda_ablation --warmup 20 --steps 100 --repeats 16
"""
from __future__ import annotations

import argparse
import csv
import functools
import math
import random
import statistics
from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np

try:
    from tests import test_resnet18_fused_adam_ab as common
except ImportError as exc:
    raise RuntimeError(
        'Please keep the already-tested v2 file at '
        'tests/test_resnet18_fused_adam_ab.py; this ablation reuses its helpers.'
    ) from exc


@dataclass(frozen=True)
class Stage:
    name: str
    detail: str
    bn: bool = False
    max_fwd: bool = False
    p1: bool = False
    p2: bool = False
    p3: bool = False
    p4b: bool = False
    p4c: bool = False
    fused_adam: bool = False


# A cumulative construction keeps EACH step's difference explicit.
STAGES = [Stage('BASE', 'CuPy ops, CuPy GEMM; CUDA CE fixed')]
for changes in [
    dict(name='BN', detail='+ CUDA BatchNorm FWD/BWD', bn=True),
    dict(name='MFWD', detail='+ CUDA MaxPool Forward', max_fwd=True),
    dict(name='P1', detail='+ CUDA im2col + col2im', p1=True),
    dict(name='P2', detail='+ CUDA GlobalAvgPool FWD/BWD', p2=True),
    dict(name='P3', detail='+ CUDA MaxPool Backward', p3=True),
    dict(name='P4B', detail='+ CUDA ReLU Backward', p4b=True),
    dict(name='P4C', detail='+ fused BN2+Add+ReLU2', p4c=True),
    dict(name='ADAM', detail='+ MultiTensorFusedAdam', fused_adam=True),
]:
    STAGES.append(replace(STAGES[-1], **changes))


def sync():
    cp.cuda.get_current_stream().synchronize()


def configure_model(model, cfg: Stage):
    """Do not trust a single model.backend label; configure all native flags."""
    from mytorch.modules import (Conv2d, BatchNorm2d, ReLU, MaxPool,
                                 AdaptiveAvgPool2d, Linear)
    from model.resnet import BasicBlockOriginal, Downsample

    # The 'cuda' model is needed for the P4C native fusion guard. Its individual
    # non-GEMM dispatches are overwritten below to build the true BASE stage.
    if model.backend != 'cuda' or model.gemm_backend != 'cupy':
        raise AssertionError('Base model must be backend=cuda, gemm_backend=cupy')
    from model import resnet as resnet_module
    if hasattr(resnet_module, 'set_p4c_fusion'):
        resnet_module.set_p4c_fusion(model, cfg.p4c)
    else:
        model.fused_bn_add_relu = cfg.p4c
        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                block.fused_bn_add_relu = cfg.p4c

    counts = Counter()
    for name, mod in common.module_walk(model):
        if isinstance(mod, Conv2d):
            for attr, value in [('im2col_backend', 'cuda' if cfg.p1 else 'cupy'),
                                ('col2im_backend', 'cuda' if cfg.p1 else 'cupy')]:
                if not hasattr(mod, attr):
                    raise RuntimeError(f'{name}: missing {attr}; install P1 native integration')
                setattr(mod, attr, value)
            counts['conv'] += 1
        elif isinstance(mod, BatchNorm2d):
            if not hasattr(mod, 'backend'):
                raise RuntimeError(f'{name}: missing BatchNorm.backend')
            mod.backend = 'cuda' if cfg.bn else 'cupy'
            counts['bn'] += 1
        elif isinstance(mod, ReLU):
            if not hasattr(mod, 'backward_backend'):
                raise RuntimeError(f'{name}: missing ReLU.backward_backend (P4-B)')
            mod.backward_backend = 'cuda' if cfg.p4b else 'cupy'
            counts['relu'] += 1
        elif isinstance(mod, MaxPool):
            mod.pool_backend = 'cuda' if cfg.max_fwd else 'cupy'
            counts['maxpool'] += 1
        elif isinstance(mod, AdaptiveAvgPool2d):
            if not hasattr(mod, 'pool_backend'):
                raise RuntimeError(f'{name}: missing GlobalAvgPool.pool_backend (P2)')
            if tuple(mod.output_size) != (1, 1):
                raise RuntimeError(f'{name}: GlobalAvgPool must output (1,1)')
            mod.pool_backend = 'cuda' if cfg.p2 else 'cupy'
            counts['gap'] += 1
        elif isinstance(mod, Linear):
            counts['linear'] += 1
        if isinstance(mod, (BasicBlockOriginal, Downsample)):
            if mod.gemm_backend != 'cupy':
                raise RuntimeError(f'{name}: GEMM must stay CuPy')
        if isinstance(mod, BasicBlockOriginal):
            if bool(mod.fused_bn_add_relu) != cfg.p4c:
                raise RuntimeError(f'{name}: P4C toggle was not applied')
            counts['blocks'] += 1
    expected = Counter(conv=20, bn=20, relu=17, maxpool=1,
                       gap=1, linear=1, blocks=8)
    if counts != expected:
        raise AssertionError(f'Module inventory changed: {counts} != {expected}')
    return counts


@contextmanager
def maxpool_backward_selector(cfg: Stage):
    """Select old or native P3 while preserving identical forward behavior.

    P3 in the installed project is tied to MaxPool forward='cuda'. Merely
    mutating a pool backward_backend attribute would not disable it. We use
    the verified *old parent class* path for P3-off and the native installed
    MaxPoolOp.backward for P3-on; one symmetric method wrapper in ALL stages.
    """
    from mytorch.function import MaxPoolOp, _ExtremumPoolOp
    native = MaxPoolOp.backward
    original = _ExtremumPoolOp.backward
    if cfg.p3 and not cfg.max_fwd:
        raise AssertionError('P3 requires CUDA MaxPool forward')

    @functools.wraps(native)
    def selected(self, grad=None):
        if cfg.p3:
            return native(self, grad)
        return original(self, grad)

    with patch.object(MaxPoolOp, 'backward', selected):
        yield


def make_model(args):
    from model.resnet import ResNet18Original
    model = ResNet18Original(num_classes=args.classes, backend='cuda',
                             gemm_backend='cupy', fused_bn_add_relu=False)
    return model.cuda().train()


def make_arm(model, opt, criterion):
    return (model, opt, criterion)


def optimizer_for(cfg, old_opt, fused_opt):
    return fused_opt if cfg.fused_adam else old_opt


def state_for(cfg, old_snap, fused_snap):
    return fused_snap if cfg.fused_adam else old_snap


def safe_numeric(a, b):
    """Independent GPU scalar stats; diagnostic only (not a pass/fail gate)."""
    a, b = cp.asarray(a), cp.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError('Shape/dtype mismatch during numeric sanity check')
    if not bool(cp.all(cp.isfinite(a)).item()) or not bool(cp.all(cp.isfinite(b)).item()):
        raise AssertionError('Nonfinite values in model logits or loss')
    return float(cp.max(cp.abs(a.astype(cp.float64)-b.astype(cp.float64))).item())


def route_gate(cfg, arm, batch, baseline_snapshot, optimizer_snapshot):
    """One UNTIMED full train step, with tracing only in this gate.

    Strict zero/nonzero checks for native paths: toggles cannot silently fail.
    The actual timed phase has none of these tracing patches.
    """
    from mytorch import function as fn
    from mytorch.function import MatMul, MaxPoolOp
    from mytorch.cuda import col2im_cuda as p1
    from mytorch.cuda import global_avgpool_cuda as p2
    from mytorch.cuda import maxpool_backward_cuda as p3
    from mytorch.cuda import relu_backward_cuda as p4b
    from mytorch.cuda import bn_add_relu_p4c as p4c
    from mytorch.cuda import batchnorm_backward_v2 as bn
    from mytorch.cuda import multitensor_adam as adam

    common.restore_arm(arm, baseline_snapshot, optimizer_snapshot)
    counts = Counter()

    def counted(old, label):
        @functools.wraps(old)
        def wrapped(*args, **kwargs):
            counts[label] += 1
            return old(*args, **kwargs)
        return wrapped

    orig_gemm = fn._gemm
    orig_matmul = MatMul.forward
    orig_pool_fwd = MaxPoolOp.forward

    def gemm(a, b, xp, backend='cupy'):
        counts[('gemm', backend)] += 1
        return orig_gemm(a, b, xp, backend=backend)

    def matmul(self, a, b, backend='cupy'):
        counts[('matmul', backend)] += 1
        return orig_matmul(self, a, b, backend=backend)

    @functools.wraps(orig_pool_fwd)
    def max_forward(self, *args, **kwargs):
        # Native signature: forward(x, kernel_size, stride, padding=0, backend='cupy')
        backend = kwargs.get('backend', args[4] if len(args) > 4 else 'cupy')
        counts[('maxpool_forward', backend)] += 1
        return orig_pool_fwd(self, *args, **kwargs)

    # Make probe return before/update values WITHOUT modifying the step's math.
    model, opt, loss_fn = arm
    with ExitStack() as stack:
        stack.enter_context(maxpool_backward_selector(cfg))
        stack.enter_context(patch.object(fn, '_gemm', gemm))
        stack.enter_context(patch.object(MatMul, 'forward', matmul))
        stack.enter_context(patch.object(MaxPoolOp, 'forward', max_forward))
        items = [
            (p1, 'col2im_cuda', 'p1'),
            (p2, 'global_avgpool_forward_cuda', 'p2_fwd'),
            (p2, 'global_avgpool_backward_cuda', 'p2_bwd'),
            (p3, 'maxpool_backward_cuda', 'p3'),
            (p4b, 'relu_backward_cuda', 'p4b'),
            (bn, 'batchnorm_backward_train_cuda_v2', 'bn_v2'),
            (p4c.FusedBNAddReLUP4COp, 'forward', 'p4c_fwd'),
            (p4c.FusedBNAddReLUP4COp, 'backward', 'p4c_bwd'),
            (adam.MultiTensorAdamKernel, 'launch', 'fused_adam'),
        ]
        for obj, key, label in items:
            if not hasattr(obj, key):
                raise RuntimeError(f'Native dispatch hook missing: {obj}.{key}')
            stack.enter_context(patch.object(obj, key, counted(getattr(obj, key), label)))
        x, y = batch
        opt.zero_grad()
        output = model(x)
        loss = loss_fn(output, y)
        sync()
        saved_logits, saved_loss = output.data.copy(), loss.data.copy()
        loss.backward()
        opt.step()
        sync()
        # Capture gradients before another stage resets them.
        saved_grads = {name: (None if param.grad is None else param.grad.copy())
                       for name, param in common.named_parameters(model)}
        for name, param in common.named_parameters(model):
            if not bool(cp.all(cp.isfinite(param.data)).item()):
                raise AssertionError(f'{cfg.name}: nonfinite parameter {name}')
            if param.grad is not None and not bool(cp.all(cp.isfinite(param.grad)).item()):
                raise AssertionError(f'{cfg.name}: nonfinite gradient {name}')
        del loss, output

    expected = {
        ('gemm', 'cupy'): 61, ('matmul', 'cupy'): 1,
        ('maxpool_forward', 'cuda' if cfg.max_fwd else 'cupy'): 1,
        'p1': 19 if cfg.p1 else 0,
        'p2_fwd': 1 if cfg.p2 else 0,
        'p2_bwd': 1 if cfg.p2 else 0,
        'p3': 1 if cfg.p3 else 0,
        'p4b': (9 if cfg.p4c else 17) if cfg.p4b else 0,
        'bn_v2': 20 if cfg.bn else 0,
        'p4c_fwd': 8 if cfg.p4c else 0,
        'p4c_bwd': 8 if cfg.p4c else 0,
        'fused_adam': 1 if cfg.fused_adam else 0,
    }
    for k, value in expected.items():
        if counts[k] != value:
            raise AssertionError(f'{cfg.name}: route {k} expected {value}, got {counts[k]}. '
                                 f'All calls={dict(counts)}')
    for k in counts:
        if (isinstance(k, tuple) and k[0] in ('gemm', 'matmul', 'maxpool_forward')
                and k not in expected):
            raise AssertionError(f'{cfg.name}: unanticipated backend {k}: {dict(counts)}')
    print(f'  [{cfg.name:<5}] [PASS] GEMM=62 CuPy; BNv2={counts["bn_v2"]}; '
          f'MaxFWD={"cuda" if cfg.max_fwd else "cupy"}; '
          f'P1={counts["p1"]}; P2={counts["p2_fwd"]}/{counts["p2_bwd"]}; '
          f'P3={counts["p3"]}; P4B={counts["p4b"]}; '
          f'P4C={counts["p4c_fwd"]}/{counts["p4c_bwd"]}; Adam={counts["fused_adam"]}')
    return saved_logits, saved_loss, saved_grads


def timed_stage(cfg, arm, batches, args, model_snapshot, opt_snapshot):
    """Exactly same timing helper previously validated in the native Adam A/B."""
    with maxpool_backward_selector(cfg):
        return common.timed_arm(arm, batches, args, model_snapshot, opt_snapshot)


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        out = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        out.writeheader()
        out.writerows(rows)
    print(f'  saved {path}')


def save_plots(prefix: Path, rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  [NOTE] matplotlib not installed; CSV results saved; '
              'install with: pip install matplotlib')
        return

    names = [r['stage'] for r in rows]
    x = list(range(len(rows)))
    latency = [r['median_wall_ms'] for r in rows]
    speeds = [r['total_speedup_x'] for r in rows]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    bars = ax.bar(x, latency)
    ax.set_xticks(x, names)
    ax.set_ylabel('Whole training step latency (ms)')
    ax.set_title('ResNet18 cumulative CUDA ablation: time/step (lower is better)')
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    for rect, ms in zip(bars, latency):
        ax.annotate(f'{ms:.2f}', (rect.get_x()+rect.get_width()/2, ms),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    path = prefix.parent / (prefix.name + '_latency.png')
    fig.savefig(path, dpi=190)
    plt.close(fig)
    print(f'  saved {path}')

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.plot(x, speeds, marker='o', linewidth=2)
    ax.axhline(1., linestyle='--', linewidth=1, label='BASE = 1.0x')
    ax.set_xticks(x, names)
    ax.set_ylabel('Cumulative speedup vs BASE (x)')
    ax.set_title('ResNet18 cumulative CUDA ablation: total speedup')
    ax.grid(alpha=.22)
    ax.legend(loc='best')
    for i, s in enumerate(speeds):
        ax.annotate(f'{s:.3f}x', (i, s), xytext=(0, 7),
                    textcoords='offset points', ha='center', fontsize=8)
    fig.tight_layout()
    path = prefix.parent / (prefix.name + '_speedup.png')
    fig.savefig(path, dpi=190)
    plt.close(fig)
    print(f'  saved {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for flag, default in [('batch',2), ('height',80), ('width',160), ('classes',10),
                          ('data-batches',4), ('seed',20261110),
                          ('warmup',10), ('steps',40), ('repeats',8)]:
        parser.add_argument('--'+flag, type=int, default=default)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--eps', type=float, default=1e-10)
    parser.add_argument('--beta1', type=float, default=.9)
    parser.add_argument('--beta2', type=float, default=.999)
    parser.add_argument('--check-only', action='store_true', help='validate routes + finite outputs without timing')
    parser.add_argument('--strict-numeric', action='store_true',
                        help='also REQUIRE close initial logits/loss vs BASE; default diagnostic only')
    parser.add_argument('--atol', type=float, default=3e-4)
    parser.add_argument('--rtol', type=float, default=2e-3)
    parser.add_argument('--out', type=str, default='profile_reports/resnet18_cuda_cumulative_ablation')
    args = parser.parse_args()
    for k in ('batch', 'height', 'width', 'classes', 'data_batches', 'steps', 'repeats'):
        if getattr(args, k) <= 0:
            parser.error(f'--{k.replace("_","-")} must be positive')
    if args.warmup < 0 or args.atol < 0 or args.rtol < 0:
        parser.error('Warmup and tolerances must be nonnegative')
    if not (args.lr >= 0 and math.isfinite(args.lr) and args.eps > 0
            and math.isfinite(args.eps) and 0 <= args.beta1 < 1 and 0 <= args.beta2 < 1):
        parser.error('Invalid Adam hyperparameters')

    from mytorch.optim import Adam, MultiTensorFusedAdam
    print('GPU:', cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'])
    print(f'CuPy={cp.__version__} | Adam={Adam.__name__} | Fused={MultiTensorFusedAdam.__name__}')
    print('GEMM=CUPY in EVERY stage; CrossEntropy=CUDA in EVERY stage')
    print('NOTE: 9 cumulative stages include separate CUDA BatchNorm and MaxPool Forward.')
    print('NOTE: P3 is benchmark-only symmetric method selection, outside the inner timed loop.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    cp.random.seed(args.seed)

    model = make_model(args)
    assert len(list(model.named_parameters())) == 82, 'Unexpected ResNet18 parameter count'
    criterion = common.build_criterion()
    old_opt = Adam(model.parameters(), lr=args.lr, eps=args.eps,
                   betas=(args.beta1, args.beta2), weight_decay=0.)
    fused_opt = MultiTensorFusedAdam(model.parameters(), lr=args.lr, eps=args.eps,
                                    betas=(args.beta1, args.beta2), weight_decay=0.)
    if not isinstance(fused_opt, Adam):
        raise RuntimeError('Expected MultiTensorFusedAdam to inherit Adam')
    batches = common.build_batches(args)
    model_snapshot = common.snapshot_model(model)
    old_snapshot = common.snapshot_optimizer(model, old_opt)
    fused_snapshot = common.snapshot_optimizer(model, fused_opt)
    print(f'  [PASS] initial parameters: {sum(p.data.size for _,p in model.named_parameters()):,} elements')

    print('\n[1] UNTIMED ROUTING GATES (one step per stage)')
    baseline_logits = baseline_loss = baseline_grads = None
    for i, cfg in enumerate(STAGES):
        configure_model(model, cfg)
        opt = optimizer_for(cfg, old_opt, fused_opt)
        snap = state_for(cfg, old_snapshot, fused_snapshot)
        arm = make_arm(model, opt, criterion)
        logits, loss, grads = route_gate(cfg, arm, batches[0], model_snapshot, snap)
        if i == 0:
            baseline_logits, baseline_loss, baseline_grads = logits, loss, grads
        else:
            logit_delta = safe_numeric(baseline_logits, logits)
            loss_delta = safe_numeric(baseline_loss, loss)
            # Do not conflate the diff in CUDA rounding order with a Kernel bug.
            bad_logits, _, _ = common._numeric_arrays(
                baseline_logits, logits, 'logits', args.atol, args.rtol)
            bad_loss, _, _ = common._numeric_arrays(
                baseline_loss, loss, 'loss', args.atol, args.rtol)
            grad_bad = grad_count = 0
            grad_worst = (0.0, '')
            if baseline_grads.keys() != grads.keys():
                raise AssertionError('Gradient names changed between ablation stages')
            for name, ref_g in baseline_grads.items():
                got_g = grads[name]
                if (ref_g is None) != (got_g is None):
                    raise AssertionError(f'{cfg.name}: gradient None mismatch for {name}')
                if ref_g is not None:
                    bad, n, delta = common._numeric_arrays(
                        ref_g, got_g, name, args.atol, args.rtol)
                    grad_bad += bad
                    grad_count += n
                    if delta > grad_worst[0]:
                        grad_worst = (delta, name)
            total_bad = bad_logits + bad_loss + grad_bad
            print(f'         vs BASE: logits_max={logit_delta:.3e}, '
                  f'loss_max={loss_delta:.3e}, grads_max={grad_worst[0]:.3e} '
                  f'({grad_worst[1]}); outside_tol logits/loss/grads='
                  f'{bad_logits}/{bad_loss}/{grad_bad} of {grad_count:,} grad elements' +
                  (' [STRICT FAIL]' if args.strict_numeric and total_bad else ' [DIAG]'))
            if args.strict_numeric and total_bad:
                raise AssertionError(f'{cfg.name}: initial outputs/grads differ beyond atol={args.atol} rtol={args.rtol}')
        del logits, loss, grads
    sync()
    if args.check_only:
        print('[DONE] All nine native routing gates passed. No timed performance was claimed.')
        return

    print('\n[2] UNINSTRUMENTED CUMULATIVE FULL-STEP BENCHMARK')
    print(f'  batch={args.batch}; warmup={args.warmup}; steps={args.steps}; '
          f'repeats={args.repeats}; one model reused with restored weights/BN/Adam moments')
    samples = []
    for j in range(args.repeats):
        # Reverse stage order every other round: temper heat/clock/time drift.
        order = range(len(STAGES)) if j % 2 == 0 else range(len(STAGES)-1, -1, -1)
        result = {}
        for idx in order:
            cfg = STAGES[idx]
            configure_model(model, cfg)
            opt = optimizer_for(cfg, old_opt, fused_opt)
            snap = state_for(cfg, old_snapshot, fused_snapshot)
            wall, event = timed_stage(cfg, make_arm(model,opt,criterion), batches,
                                      args, model_snapshot, snap)
            result[idx] = (wall, event)
        base_ms = result[0][0]
        print(f'  round {j+1}/{args.repeats}: ' +
              ' | '.join(f'{STAGES[i].name}={result[i][0]:.3f}ms'
                         for i in range(len(STAGES))))
        for idx, cfg in enumerate(STAGES):
            wall, event = result[idx]
            samples.append(dict(round=j+1, stage_order=idx, stage=cfg.name,
                                wall_ms_per_step=wall, event_ms_per_step=event,
                                paired_speedup_vs_base=base_ms/wall,
                                batch=args.batch, gemm='cupy', ce='cuda',
                                optimizer='fused_adam' if cfg.fused_adam else 'original_adam'))

    summaries = []
    medians = []
    for idx, cfg in enumerate(STAGES):
        values = [r['wall_ms_per_step'] for r in samples if r['stage_order'] == idx]
        events = [r['event_ms_per_step'] for r in samples if r['stage_order'] == idx]
        medians.append(statistics.median(values))
        summaries.append(dict(order=idx, stage=cfg.name, change=cfg.detail,
                              median_wall_ms=statistics.median(values),
                              median_event_ms=statistics.median(events),
                              median_paired_speedup_vs_base=statistics.median(
                                  r['paired_speedup_vs_base'] for r in samples if r['stage_order']==idx),
                              stdev_wall_ms=statistics.stdev(values) if len(values)>1 else 0.0,
                              bn_cuda=int(cfg.bn), maxpool_fwd_cuda=int(cfg.max_fwd),
                              p1=int(cfg.p1), p2=int(cfg.p2), p3=int(cfg.p3),
                              p4b=int(cfg.p4b), p4c=int(cfg.p4c),
                              fused_adam=int(cfg.fused_adam)))

    base = medians[0]
    for i, row in enumerate(summaries):
        ms = medians[i]
        prev = medians[i-1] if i else ms
        row['incremental_saved_ms'] = prev - ms if i else 0.0
        row['incremental_speedup_x'] = prev/ms if i else 1.0
        row['total_saved_ms'] = base - ms
        row['total_speedup_x'] = base/ms
        row['images_per_s'] = args.batch*1000/ms
        if i:
            # Robust per-round paired deltas between adjacent stages.
            curr = {r['round']:r['wall_ms_per_step'] for r in samples if r['stage_order']==i}
            prior = {r['round']:r['wall_ms_per_step'] for r in samples if r['stage_order']==i-1}
            row['median_paired_incremental_saved_ms'] = statistics.median(
                prior[r]-curr[r] for r in sorted(curr))
        else:
            row['median_paired_incremental_saved_ms'] = 0.0

    print('\n=== CUMULATIVE ABLATION TABLE (medians, ms/step) ===')
    print(f'{"Stage":<6} {"ms/step":>10} {"saved prev":>12} {"total saved":>12} {"vs BASE":>10}  Change')
    for r in summaries:
        print(f'{r["stage"]:<6} {r["median_wall_ms"]:>10.4f} '
              f'{r["incremental_saved_ms"]:>12.4f} {r["total_saved_ms"]:>12.4f} '
              f'{r["total_speedup_x"]:>9.4f}x  {r["change"]}')
    print('\nPositive saved-prev means the newly added CUDA feature helped; '
          'negative indicates a performance regression under these conditions.')
    print(f'  FINAL total: BASE={base:.4f} ms -> ADAM={medians[-1]:.4f} ms; '
          f'speedup={base/medians[-1]:.4f}x; saving={base-medians[-1]:.4f} ms')
    print('  Do NOT add individual historical A/B speedups; use this one unified benchmark.')
    prefix = Path(args.out)
    save_csv(prefix.parent/(prefix.name+'_runs.csv'), samples)
    save_csv(prefix.parent/(prefix.name+'_summary.csv'), summaries)
    save_plots(prefix, summaries)
    print('[DONE] No production MyTorch source was changed.')


if __name__ == '__main__':
    main()
