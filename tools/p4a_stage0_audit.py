"""Stage-0 evidence collector. No production edits, optimization, or timing.

The optional native smoke test is NOT a replacement for missing regression tests.
Exit 2 means prerequisite files are absent; exit 1 means the GPU smoke failed.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
REQUIRED = ['P4A_Codex_执行任务书.md', 'mytorch/cuda/col2im_accum_p4a.cu',
            'mytorch/cuda/col2im_accum_p4a.py', 'tests/test_col2im_accum_p4a.py',
            'tests/test_resnet18_p4a_col2im_accum_ab.py',
            'tests/test_conv2d_backward_p4a_profile.py']


def command(argv):
    try:
        p = subprocess.run(argv, cwd=str(ROOT), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=60)
        return dict(argv=argv, exit_code=p.returncode,
                    output=p.stdout.decode('utf-8', 'replace'))
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(argv=argv, error=str(e))


def hashes():
    return {str(p.relative_to(ROOT)).replace('\\', '/'):
            hashlib.sha256(p.read_bytes()).hexdigest()
            for base in ('mytorch', 'model') for p in (ROOT/base).rglob('*')
            if p.suffix in ('.py', '.cu', '.dll')}


def smoke(batch, height, width):
    os.environ['CUPY_ACCELERATORS'] = ''
    import cupy as cp
    import numpy as np
    from mytorch import function as fn
    from mytorch.modules import Module, ReLU
    from mytorch.tensor import Tensor
    from mytorch.loss import MSELoss
    from mytorch.optim import SGD
    from model.resnet import ResNet18Original
    np.random.seed(2026)
    cp.random.seed(2026)
    model = ResNet18Original(num_classes=10, backend='cuda', gemm_backend='cupy',
                            fused_bn_add_relu=True).cuda().train()
    seen = set()
    def configure(obj):
        if isinstance(obj, Module):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, ReLU):
                obj.backward_backend = 'cuda'
            for v in vars(obj).values():
                configure(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                configure(v)
        elif isinstance(obj, dict):
            for v in obj.values():
                configure(v)
    configure(model)
    x = Tensor(cp.asarray(np.random.randn(batch, 3, height, width).astype('float32')),
               requires_grad=False)
    y = Tensor(cp.asarray(np.random.randn(batch, 10).astype('float32')))
    counts = Counter()
    layouts = []
    def counter(original, name):
        def wrapped(*a, **kw):
            counts[name] += 1
            return original(*a, **kw)
        return wrapped
    original_gemm = fn._gemm
    def gemm(a, b, xp, backend='cupy'):
        counts['gemm_' + backend] += 1
        return original_gemm(a, b, xp, backend=backend)
    original_linear = fn.MatMul.forward
    def linear(op, a, b, backend='cupy'):
        counts['linear_forward_' + backend] += 1
        return original_linear(op, a, b, backend=backend)
    original_back = fn.Conv2dOp._backward_conv
    def backward(op, dy):
        transposed = dy.transpose(0, 2, 3, 1)
        flat = transposed.reshape(-1, op.w.data.shape[0])
        layouts.append(dict(input_shape=list(op.x.data.shape), dy_shape=list(dy.shape),
                            dy_strides=list(dy.strides), flat_shape=list(flat.shape),
                            reshape_same_pointer=flat.data.ptr == dy.data.ptr,
                            flat_c_contiguous=bool(flat.flags.c_contiguous),
                            input_grad_required=op.x.requires_grad,
                            input_grad_preallocated=op.x.grad is not None))
        return original_back(op, dy)
    routes = [('col2im_cuda', 'col2im_cuda'), ('im2col_cuda', 'im2col_cuda'),
              ('global_avgpool_cuda', 'global_avgpool_forward_cuda'),
              ('global_avgpool_cuda', 'global_avgpool_backward_cuda'),
              ('maxpool_cuda', 'maxpool_cuda'), ('maxpool_backward_cuda', 'maxpool_backward_cuda'),
              ('relu_backward_cuda', 'relu_backward_cuda'),
              ('batchnorm_backward_v2', 'batchnorm_backward_train_cuda_v2')]
    with ExitStack() as stack:
        stack.enter_context(patch.object(fn, '_gemm', gemm))
        stack.enter_context(patch.object(fn.MatMul, 'forward', linear))
        stack.enter_context(patch.object(fn.Conv2dOp, '_backward_conv', backward))
        for mod, name in routes:
            owner = importlib.import_module('mytorch.cuda.' + mod)
            stack.enter_context(patch.object(owner, name, counter(getattr(owner, name), name)))
        fused = importlib.import_module('mytorch.cuda.bn_add_relu_p4c').FusedBNAddReLUP4COp
        for name in ('forward', 'backward'):
            stack.enter_context(patch.object(fused, name, counter(getattr(fused, name), 'p4c_' + name)))
        optimizer = SGD(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        prediction = model(x)
        loss = MSELoss()(prediction, y)
        loss.backward()
        params = list(model.parameters())
        finite = bool(cp.isfinite(prediction.data).all()) and all(
            p.grad is not None and bool(cp.isfinite(p.grad).all()) for p in params)
        optimizer.step()
        finite = finite and all(bool(cp.isfinite(p.data).all()) for p in params)
        cp.cuda.get_current_stream().synchronize()
    if not finite:
        raise AssertionError('Native smoke produced missing/nonfinite gradients or parameters')
    expected = dict(gemm_cupy=61, linear_forward_cupy=1, col2im_cuda=19, im2col_cuda=20,
                    global_avgpool_forward_cuda=1, global_avgpool_backward_cuda=1,
                    maxpool_cuda=1, maxpool_backward_cuda=1, relu_backward_cuda=9,
                    batchnorm_backward_train_cuda_v2=20, p4c_forward=8, p4c_backward=8)
    return dict(cupy=cp.__version__, numpy=np.__version__, input_shape=list(x.data.shape),
                loss=float(loss.data), finite=finite, parameter_count=len(params),
                counts=dict(counts), expected_counts=expected, routes_match=dict(counts) == expected,
                conv_layouts=layouts, note='Instrumented smoke only; no timing or numerical equivalence claim.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'profile_reports/p4a/stage0')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--height', type=int, default=66)
    parser.add_argument('--width', type=int, default=200)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(python=sys.version, executable=sys.executable,
                  files={p: (ROOT/p).is_file() for p in REQUIRED}, source_sha256=hashes())
    for label, argv in [('git_status', ['git', 'status', '--short']),
                        ('git_head', ['git', 'log', '-1', '--format=%H %s']),
                        ('source_diff', ['git', 'diff', '--', 'mytorch', 'model']),
                        ('staged_diff', ['git', 'diff', '--cached', '--', 'mytorch', 'model']),
                        ('gpu', ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,pstate,clocks.sm,power.draw', '--format=csv']),
                        ('nvcc', ['nvcc', '--version'])]:
        r = command(argv)
        (args.output/(label + '.txt')).write_text(r.get('output', r.get('error', '')), encoding='utf-8')
        result[label] = {k:v for k,v in r.items() if k != 'output'}
    result['test_files'] = sorted(str(p.relative_to(ROOT)) for p in (ROOT/'tests').rglob('*.py'))
    result['missing_files'] = [p for p, exists in result['files'].items() if not exists]
    code = 2 if result['missing_files'] else 0
    if args.smoke:
        try:
            result['smoke'] = smoke(args.batch, args.height, args.width)
            if not result['smoke']['routes_match']:
                code = 1
        except Exception:
            result['smoke_error'] = traceback.format_exc()
            code = 1
    result['source_unchanged'] = result['source_sha256'] == hashes()
    if not result['source_unchanged']:
        code = 1
    result['exit_code'] = code
    (args.output/'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256', 'smoke')}, indent=2, ensure_ascii=False))
    if 'smoke' in result:
        print(json.dumps({k:v for k,v in result['smoke'].items() if k != 'conv_layouts'}, indent=2))
    return code


if __name__ == '__main__':
    sys.exit(main())
