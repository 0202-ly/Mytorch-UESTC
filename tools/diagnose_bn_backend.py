"""Reproduce and isolate BN backend drift without changing production code.

Run from the CUDA-enabled project environment: python -m tools.diagnose_bn_backend
"""
from contextlib import contextmanager
import numpy as np
import cupy as cp
from mytorch.function import BatchNorm2dOp
from mytorch.tensor import Tensor
from model.resnet import ResNet18Original
from tests.test_bn_unified_backend_resnet import snapshot, run_sequence, worst, difference
from mytorch.cuda.batchnorm_backward_v2 import compilation_info
import mytorch.cuda.batchnorm_cuda as cuda_forward


@contextmanager
def split_backend(forward, backward):
    original_forward, original_backward = BatchNorm2dOp.forward, BatchNorm2dOp.backward

    def fwd(self, *args, **kwargs):
        self.backend = forward
        return original_forward(self, *args, **kwargs)

    def bwd(self, *args, **kwargs):
        self.backend = backward
        return original_backward(self, *args, **kwargs)

    BatchNorm2dOp.forward, BatchNorm2dOp.backward = fwd, bwd
    try:
        yield
    finally:
        BatchNorm2dOp.forward, BatchNorm2dOp.backward = original_forward, original_backward


def main():
    rng = np.random.default_rng(2026)
    np.random.seed(2026)
    cp.random.seed(2026)
    model = ResNet18Original(num_classes=1).cuda().train()
    initial = snapshot(model)
    x = Tensor(cp.asarray(rng.random((2, 3, 80, 160), dtype=np.float32)), requires_grad=False)
    target = Tensor(cp.asarray(rng.standard_normal((2, 1)).astype(np.float32)), requires_grad=False)
    counts = {'forward': 0, 'backward': 0}
    print('Backward DLL:', compilation_info(), flush=True)
    baseline = run_sequence(model, initial, x, target, 'cupy', 3, counts)
    for label, fwd, bwd in (
        ('repeat CuPy', 'cupy', 'cupy'),
        ('CUDA forward only', 'cuda', 'cupy'),
        ('CUDA backward only', 'cupy', 'cuda'),
        ('CUDA both', 'cuda', 'cuda'),
    ):
        with split_backend(fwd, bwd):
            result = run_sequence(model, initial, x, target, 'cupy', 3, counts)
        print('\n' + label, flush=True)
        for step, (a, b) in enumerate(zip(baseline, result), 1):
            grad, name = worst(a['grads'], b['grads'], 'grads')
            ref = a['grads'][name].astype(np.float64)
            delta = b['grads'][name].astype(np.float64) - ref
            rel_l2 = np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-30)
            index = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
            print('step=%d out=%.3e loss=%.3e grad=%.3e (%s) ref_at_max=%g rel_L2=%.3e state=%.3e' % (
                step, difference(a['output'], b['output'], 'out'),
                difference(a['loss'], b['loss'], 'loss'), grad, name, ref[index], rel_l2,
                worst(a['states'], b['states'], 'states')[0]), flush=True)
            if label == 'CUDA both':
                print('  output_ref=%s target=%s loss_ref=%s' % (
                    a['output'].ravel(), cp.asnumpy(target.data).ravel(), a['loss']), flush=True)

    # Replay every BN on the SAME input to remove upstream network drift.
    original = cuda_forward.batchnorm_train_cuda
    probes = []

    def probe(x, gamma, beta, running_mean, running_var, **kwargs):
        result = original(x, gamma, beta, running_mean, running_var, **kwargs)
        y, hat, mean, var, inv = result
        ref_mean = cp.mean(x, axis=(0, 2, 3), keepdims=True)
        ref_var = cp.var(x, axis=(0, 2, 3), keepdims=True)
        ref_inv = 1.0 / cp.sqrt(ref_var + kwargs['eps'])
        ref_y = gamma * ((x - ref_mean) * ref_inv) + beta
        same_stats_y = gamma * ((x - mean) * inv) + beta
        host_x = cp.asnumpy(x).astype(np.float64)
        oracle_mean = np.mean(host_x, axis=(0, 2, 3), keepdims=True)
        oracle_var = np.var(host_x, axis=(0, 2, 3), keepdims=True)
        def err(a, b):
            return difference(cp.asnumpy(a), cp.asnumpy(b), 'probe')
        probes.append((x.shape, err(mean, ref_mean), err(var, ref_var), err(y, ref_y),
                       err(y, same_stats_y), err(mean, oracle_mean), err(ref_mean, oracle_mean),
                       err(var, oracle_var), err(ref_var, oracle_var)))
        print('Probed BN %d shape=%s' % (len(probes), x.shape), flush=True)
        return result

    cuda_forward.batchnorm_train_cuda = probe
    try:
        run_sequence(model, initial, x, target, 'cuda', 1, counts)
    finally:
        cuda_forward.batchnorm_train_cuda = original
    print('\nSame-input forward probes (first training step; BN call order):')
    print('idx shape mean_diff var_diff y_diff same_stats_y_diff mean_err64_cuda/cupy var_err64_cuda/cupy')
    for i, row in enumerate(probes, 1):
        print('%2d %s ' % (i, row[0]) + ' '.join('%.3e' % v for v in row[1:]))


if __name__ == '__main__':
    main()
