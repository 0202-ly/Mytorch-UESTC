"""Separate FP32 representation limits, forward-cache error and kernel error.

Run: python -m tools.diagnose_bn_pytorch
Uses exactly the case order and random draws of tests.test_bn_vs_pytorch.
Does not change kernels or the original pass criterion.
"""
import numpy as np
import argparse
import importlib
import cupy as cp
import torch
from tests.test_bn_vs_pytorch import (
    CASES, count_cuda_bn_calls, mytorch_bn_case, torch_bn_case,
    torch_fp64_cached_backward, compare,
)
from mytorch.cuda.batchnorm_backward_v2 import batchnorm_backward_train_cuda_v2, compilation_info
from tests.test_bn_resnet_trace import choose_cuda_forward


def error(a, b):
    return compare(a, b)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('original', 'precise'), default='precise')
    args = parser.parse_args()
    module = 'mytorch.cuda.batchnorm_cuda' + ('_precise' if args.backend == 'precise' else '')
    stats_forward = importlib.import_module(module).batchnorm_train_cuda
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(2026)
    print('DLL configuration:', compilation_info(), flush=True)
    with choose_cuda_forward(args.backend), count_cuda_bn_calls() as counts:
        for name, shape, variant in CASES:
            c = shape[1]
            x = rng.standard_normal(shape).astype(np.float32)
            if variant == 'constant':
                x.fill(3.75)
            elif variant == 'nearly_constant':
                x = (3.75 + 0.001 * x).astype(np.float32)
            dy = rng.standard_normal(shape).astype(np.float32)
            gamma = rng.uniform(0.5, 1.5, (1, c, 1, 1)).astype(np.float32)
            beta = rng.uniform(-0.3, 0.3, (1, c, 1, 1)).astype(np.float32)
            rm = rng.uniform(-0.2, 0.2, (1, c, 1, 1)).astype(np.float32)
            rv = rng.uniform(0.5, 1.5, (1, c, 1, 1)).astype(np.float32)
            if name not in ('stem', 'stage1', 'constant', 'nearly-constant', 'large-3kernel'):
                continue
            my, cache = mytorch_bn_case(x, dy, gamma, beta, rm, rv, counts)
            pt32 = torch_bn_case(x, dy, gamma, beta, rm, rv, torch.float32, 'cuda')
            pt64 = torch_bn_case(x, dy, gamma, beta, rm, rv, torch.float64, 'cpu')
            cached = torch_fp64_cached_backward(dy, gamma, cache)
            print('\nCASE', name, flush=True)
            # dbeta=sum(dy) is independent of the forward cache, so this is
            # an unconditional feasibility check for the two-reference gate.
            ref_gap = np.abs(pt32['dbeta'].astype(np.float64) - cached['dbeta'])
            idx_gap = np.unravel_index(np.argmax(ref_gap), ref_gap.shape)
            p32, p64 = float(pt32['dbeta'][idx_gap]), float(cached['dbeta'][idx_gap])
            print('STRICT feasibility dbeta index=%s: torch32=%.17g oracle64=%.17g gap=%.9e' % (
                idx_gap, p32, p64, ref_gap[idx_gap]), flush=True)
            if ref_gap[idx_gap] > 2e-5:
                print('  IMPOSSIBLE simultaneous atol=1e-5: intervals [%.17g, %.17g] and [%.17g, %.17g] are disjoint' % (
                    p32 - 1e-5, p32 + 1e-5, p64 - 1e-5, p64 + 1e-5), flush=True)
            print('key: actual_vs_cached64 / minimum_possible_FP32_error / actual_vs_rounded_cache64 / torch32_vs_full64', flush=True)
            for key in ('dx', 'dgamma', 'dbeta'):
                rounded = cached[key].astype(np.float32)
                print('%s: %.9e / %.9e / %.9e / %.9e' % (
                    key, error(my[key], cached[key]), error(rounded, cached[key]),
                    error(my[key], rounded), error(pt32[key], pt64[key])), flush=True)
                index = np.unravel_index(np.argmax(np.abs(rounded.astype(np.float64) - cached[key])), rounded.shape)
                print('  worst rounding: ref64=%.17g fp32=%.17g spacing=%.9e' % (
                    cached[key][index], rounded[index], abs(float(np.spacing(rounded[index])))), flush=True)
            if variant in ('constant', 'nearly_constant'):
                x64 = x.astype(np.float64)
                mean = x64.mean(axis=(0, 2, 3), keepdims=True)
                var = x64.var(axis=(0, 2, 3), keepdims=True)
                inv = 1.0 / np.sqrt(var + 1e-5)
                hat = (x64 - mean) * inv
                stats = stats_forward(*(cp.asarray(a) for a in (x, gamma, beta, rm, rv)))
                print('mean error CUDA=%.9e best_FP32=%.9e; xhat error from rounded mean alone=%.9e' % (
                    error(stats[2], mean), error(mean.astype(np.float32), mean),
                    error((x64 - mean.astype(np.float32).astype(np.float64)) * inv, hat)), flush=True)
                print('cache vs FP64: xhat=%.9e inv=%.9e; inv range=[%.6f, %.6f]' % (
                    error(cache['x_hat'], hat), error(cache['inv_std'], inv), inv.min(), inv.max()), flush=True)
                high_cache = {'x_hat': hat.astype(np.float32), 'inv_std': inv.astype(np.float32)}
                fixed = batchnorm_backward_train_cuda_v2(
                    cp.asarray(dy), cp.asarray(high_cache['x_hat']), cp.asarray(gamma), cp.asarray(high_cache['inv_std']))
                print('CUDA backward with FP64-computed, FP32-stored cache vs full torch64:', flush=True)
                for key, value in zip(('dx', 'dgamma', 'dbeta'), fixed):
                    print('  %s: %.9e -> %.9e' % (key, error(my[key], pt64[key]), error(value, pt64[key])), flush=True)
                print('forward y: CUDA_vs64=%.9e torch32_vs64=%.9e' % (
                    error(my['y'], pt64['y']), error(pt32['y'], pt64['y'])), flush=True)


if __name__ == '__main__':
    main()
