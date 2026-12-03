"""P4-C experimental CUDA BN + Add(identity) + ReLU (NCHW FP32).

This is NOT a production patch. Exposes the fused Function without modifying
mytorch/function.py, modules.py or model/resnet.py. CUDA BN backward V2 is reused.
"""
from __future__ import annotations
import ctypes
import math
from pathlib import Path

import cupy as cp
from mytorch.function import Function
from mytorch.tensor import Tensor

_DLL = None
_FNS = {}


def _lib():
    global _DLL
    if _DLL is None:
        path = Path(__file__).with_name('bn_add_relu_p4c.dll')
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}. Compile bn_add_relu_p4c.cu with nvcc.')
        dll = ctypes.CDLL(str(path))
        sigs = {
            'train': ('mt_bn_add_relu_p4c_train_f32', [ctypes.c_void_p]*13 + [ctypes.c_int]*4 + [ctypes.c_double]*2 + [ctypes.c_void_p]),
            'eval': ('mt_bn_add_relu_p4c_eval_f32', [ctypes.c_void_p]*8 + [ctypes.c_int]*4 + [ctypes.c_double,ctypes.c_void_p]),
            'mask': ('mt_bn_add_relu_p4c_bwd_mask_f32', [ctypes.c_void_p]*3 + [ctypes.c_int64,ctypes.c_void_p]),
        }
        for key, (name, sig) in sigs.items():
            fn = getattr(dll,name)
            fn.argtypes = sig
            fn.restype = ctypes.c_int
            _FNS[key] = fn
        _DLL = dll
    return _DLL


def _check(name, a, dev, shape=None, *, require_contiguous=True):
    if not isinstance(a, cp.ndarray) or a.dtype != cp.float32:
        raise TypeError(f'{name} must be CuPy float32')
    if a.device.id != dev:
        raise ValueError(f'{name} must be on CUDA device {dev}, got {a.device.id}')
    if shape is not None and a.shape != shape:
        raise ValueError(f'{name}: expected shape {shape}, got {a.shape}')
    if require_contiguous and not a.flags.c_contiguous:
        raise ValueError(f'{name} must be C-contiguous CuPy array')


def _call(kind, arrays, scalars):
    _lib()
    fn = _FNS[kind]
    status = fn(*[ctypes.c_void_p(int(a.data.ptr)) for a in arrays],
                *scalars, ctypes.c_void_p(int(cp.cuda.get_current_stream().ptr)))
    if status:
        msg = cp.cuda.runtime.getErrorString(status)
        if isinstance(msg,bytes):msg=msg.decode(errors='replace')
        raise RuntimeError(f'P4-C {kind} CUDA launch failed ({status}): {msg}')


class FusedBNAddReLUP4COp(Function):
    """Training/eval fused op, preserving x/identity/affine gradients.

    Training forward is two kernels: precise BN statistics and fused BN-affine
    + identity add + ReLU. Training backward is one fused gate kernel followed
    by existing CUDA BN backward V2 (which performs channel reductions).

    IMPORTANT: For fair experiments, BN backward is *not* newly implemented.
    """
    def __init__(self, eps=1e-5, momentum=0.1, is_train=True):
        super().__init__()
        self.eps=float(eps)
        self.momentum=float(momentum)
        self.is_train=bool(is_train)

    def forward(self, x, identity, gamma, beta, running_mean, running_var):
        if not isinstance(x, Tensor) or not isinstance(identity,Tensor):
            raise TypeError('x and identity must be MyTorch Tensor')
        self.x,self.identity,self.gamma,self.beta = x,identity,gamma,beta
        self.running_mean,self.running_var = running_mean,running_var
        a=x.data; residual=identity.data
        if a.ndim != 4 or a.shape != residual.shape:
            raise ValueError(f'expected same NCHW x/identity, got {a.shape}/{residual.shape}')
        n,c,h,w=map(int,a.shape)
        if not min(n,c,h,w)>0 or n*h*w>2**31-1 or (n*c*h*w+255)//256>2**31-1:
            raise ValueError('invalid NCHW / grid range')
        if not (math.isfinite(self.eps) and self.eps>0 and
                math.isfinite(self.momentum) and 0<=self.momentum<=1):
            raise ValueError('eps/momentum invalid')
        dev=a.device.id if isinstance(a,cp.ndarray) else -1
        # Conv2d GEMM outputs may be non-contiguous views. The reference
        # CUDA BN path already uses cp.ascontiguousarray(x.data).
        _check('x',a,dev,require_contiguous=False)
        _check('identity',residual,dev,(n,c,h,w),require_contiguous=False)
        a=cp.ascontiguousarray(a)
        residual=cp.ascontiguousarray(residual)
        # External CUDA DLL launches asynchronously. Hold converted input
        # buffers until this autograd node is released (no Tensor.data rewrite).
        self._cuda_forward_inputs=(a,residual)
        for name, tensor in (('gamma',gamma),('beta',beta),('running_mean',running_mean),('running_var',running_var)):
            if not isinstance(tensor,Tensor):raise TypeError(f'{name} must be Tensor')
            z=tensor.data
            if z.shape not in ((c,), (1,c,1,1)):
                raise ValueError(f'{name} shape: {z.shape}, expected (C,) or (1,C,1,1)')
            _check(name,z,dev)

        self.x_hat=cp.empty_like(a)
        self.data=cp.empty_like(a)
        self.N,self.C,self.H,self.W=n,c,h,w
        if self.is_train:
            self.mean=cp.empty((1,c,1,1),dtype=cp.float32)
            self.var=cp.empty_like(self.mean)
            self.inv=cp.empty_like(self.mean)
            mean64=cp.empty((c,),dtype=cp.float64)
            inv64=cp.empty_like(mean64)
            arrays=(a,residual,gamma.data,beta.data,running_mean.data,running_var.data,
                    self.data,self.x_hat,self.mean,self.var,self.inv,mean64,inv64)
            _call('train',arrays,(n,c,h,w,self.eps,self.momentum))
            self._keepalive=(mean64,inv64)
        else:
            self.inv = 1.0/cp.sqrt(running_var.data + cp.float32(self.eps))
            arrays=(a,residual,gamma.data,beta.data,running_mean.data,running_var.data,
                    self.data,self.x_hat)
            _call('eval',arrays,(n,c,h,w,self.eps))

        needs = any(t.requires_grad for t in (x,identity,gamma,beta))
        return Tensor(self.data,requires_grad=needs,creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad.data if isinstance(grad,Tensor) else grad
        if self.grad is None:raise RuntimeError('missing fused BN+Add+ReLU upstream gradient')
        if not any(t.requires_grad for t in (self.x,self.identity,self.gamma,self.beta)):
            return
        dy=cp.ascontiguousarray(self.grad,dtype=cp.float32)
        if dy.shape != self.x.data.shape:
            if dy.size==1:
                dy=cp.full(self.x.data.shape,dy.reshape(()),dtype=cp.float32)
            else:
                raise ValueError(f'upstream dy shape {dy.shape} != x shape {self.x.data.shape}')
        dy_bn=cp.empty_like(self.data)
        _call('mask',(self.data,dy,dy_bn),(self.data.size,))
        # Identity and BN receive the same gated derivative from Add + ReLU.
        if self.identity.requires_grad:
            if self.identity.grad is None:
                self.identity.grad=cp.zeros_like(self.identity.data)
            self.identity.grad += dy_bn

        if not (self.x.requires_grad or self.gamma.requires_grad or self.beta.requires_grad):
            return
        if self.is_train:
            from mytorch.cuda.batchnorm_backward_v2 import batchnorm_backward_train_cuda_v2
            dx,dgamma,dbeta=batchnorm_backward_train_cuda_v2(
                dy_bn,self.x_hat,self.gamma.data,self.inv)
        else:
            scale=self.gamma.data*self.inv
            dx=dy_bn*scale
            dgamma=cp.sum(dy_bn*self.x_hat,axis=(0,2,3),keepdims=True)
            dbeta=cp.sum(dy_bn,axis=(0,2,3),keepdims=True)
        for tensor,delta in ((self.x,dx),(self.gamma,dgamma),(self.beta,dbeta)):
            if tensor.requires_grad:
                if tensor.grad is None:tensor.grad=cp.zeros_like(tensor.data)
                tensor.grad += delta

    def _get_inputs(self):
        return [self.x,self.identity,self.gamma,self.beta]


def fused_bn_add_relu_p4c(x, identity, bn):
    """Use the EXISTING BN module's train/eval and parameter/buffer tensors."""
    return FusedBNAddReLUP4COp(eps=bn.eps,momentum=bn.momentum,
                              is_train=bn.training)(
        x,identity,bn.weight,bn.bias,bn.running_mean,bn.running_var)
