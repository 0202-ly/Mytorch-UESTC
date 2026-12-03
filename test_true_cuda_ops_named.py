"""MyTorch native-operator benchmarks (no ResNet, MSE or autograd graph in timing).

CuPy is the *speed baseline*, never the numerical truth. Numerical truth is
independent NumPy float64 analytic/indexing math. Batch=2, image=3x80x160,
ResNet18-derived intermediate shapes.

Timing: preheated synchronized *host wall clock* / invocation, paired alternating
rounds, report mean/median and paired-median speedup. This is a Python-wrapper
microbenchmark, not GPU-only Nsight kernel time. Fused Adam measures step().

Run from MyTorch project root with the existing compiled CUDA DLLs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
from dataclasses import dataclass

os.environ.setdefault('CUPY_ACCELERATORS', '')
import numpy as np
import cupy as cp

from mytorch import function as fn
from mytorch.tensor import Tensor


def sync():
    cp.cuda.get_current_stream().synchronize()


def arr(x):
    return cp.asnumpy(x) if isinstance(x, cp.ndarray) else np.asarray(x)


def c32(x):
    return cp.asarray(np.asarray(x, dtype=np.float32))


def check(name, actual, reference, atol, rtol):
    a = np.asarray(arr(actual), dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError(f'{name}: shape {a.shape} != oracle {b.shape}')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError(f'{name}: NaN/Inf')
    diff = np.abs(a - b)
    worst = float(np.max(diff)) if diff.size else 0.0
    bad = int(np.count_nonzero(diff > atol + rtol * np.abs(b)))
    rel = float(np.max(diff / np.maximum(np.abs(b), 1e-8))) if diff.size else 0.0
    return dict(component=name, max_abs=worst, max_rel=rel,
                bad=bad, count=int(diff.size), status='PASS' if bad == 0 else 'OUTSIDE_TOL')


def aggregate(checks):
    return {'max_abs': max((r['max_abs'] for r in checks), default=0.0),
            'max_rel': max((r['max_rel'] for r in checks), default=0.0),
            'bad': sum(r['bad'] for r in checks),
            'status': 'PASS' if all(r['status'] == 'PASS' for r in checks) else 'OUTSIDE_TOL'}


def size_str(shape):
    return 'x'.join(map(str, shape))


def bn_np(x, g, b, rm, rv, eps=1e-5, momentum=.1):
    x = x.astype(np.float64)
    g = g.astype(np.float64); b = b.astype(np.float64)
    mean = x.mean((0, 2, 3), keepdims=True)
    xc = x - mean
    variance = (xc * xc).mean((0, 2, 3), keepdims=True)
    inv = 1. / np.sqrt(variance + eps)
    hat = xc * inv
    m = x.shape[0] * x.shape[2] * x.shape[3]
    new_rm = (1-momentum)*rm.astype(np.float64) + momentum*mean
    new_rv = (1-momentum)*rv.astype(np.float64) + momentum*variance*(m/(m-1) if m > 1 else 1.)
    return g*hat+b, hat, inv, new_rm, new_rv


def bn_bwd_np(dy, hat, inv, g):
    dy = dy.astype(np.float64)
    dxhat = dy * g.astype(np.float64)
    dx = inv*(dxhat - dxhat.mean((0,2,3),keepdims=True)
                    -hat*(dxhat*hat).mean((0,2,3),keepdims=True))
    return dx, (dy*hat).sum((0,2,3),keepdims=True), dy.sum((0,2,3),keepdims=True)


def im2col_np(x, kh, kw, stride, padding):
    n, c, h, w = x.shape
    oh=(h+2*padding-kh)//stride+1; ow=(w+2*padding-kw)//stride+1
    padded=np.pad(x.astype(np.float64),((0,0),(0,0),(padding,padding),(padding,padding)))
    col=np.empty((n,c,kh,kw,oh,ow),dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            col[:,:,i,j] = padded[:,:,i:i+stride*oh:stride,j:j+stride*ow:stride]
    return col.transpose(0,4,5,1,2,3).reshape(n*oh*ow,c*kh*kw)


def col2im_np(col, shape, kh, kw, stride, padding):
    n,c,h,w=shape
    oh=(h+2*padding-kh)//stride+1; ow=(w+2*padding-kw)//stride+1
    v=col.astype(np.float64).reshape(n,oh,ow,c,kh,kw).transpose(0,3,4,5,1,2)
    image=np.zeros((n,c,h+2*padding+stride-1,w+2*padding+stride-1),dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            image[:,:,i:i+stride*oh:stride,j:j+stride*ow:stride] += v[:,:,i,j]
    return image[:,:,padding:padding+h,padding:padding+w]


def maxpool_np(x, kh=3, stride=2, padding=1):
    n,c,h,w=x.shape
    oh=(h+2*padding-kh)//stride+1; ow=(w+2*padding-kh)//stride+1
    pad=np.pad(x.astype(np.float64), ((0,0),(0,0),(padding,padding),(padding,padding)))
    windows=np.empty((n,oh,ow,c,kh*kh),dtype=np.float64)
    for i in range(kh):
        for j in range(kh):
            windows[:,:,:,:,i*kh+j] = pad[:,:,i:i+stride*oh:stride,j:j+stride*ow:stride].transpose(0,2,3,1)
    mask=windows.argmax(-1).reshape(-1,c)
    out=windows.max(-1).transpose(0,3,1,2)
    return out,mask


def maxpool_grad_np(dy, mask, shape, kh=3, stride=2, padding=1):
    n,c,h,w=shape; _,_,oh,ow=dy.shape
    mask=mask.reshape(n,oh,ow,c)
    grad=np.zeros((n,c,h+2*padding+stride-1,w+2*padding+stride-1), dtype=np.float64)
    # Exact independent scatter; no CuPy reference used.
    for i in range(kh):
        for j in range(kh):
            selected=(mask==(i*kh+j)).transpose(0,3,1,2)
            grad[:,:,i:i+stride*oh:stride,j:j+stride*ow:stride] += dy.astype(np.float64)*selected
    return grad[:,:,padding:padding+h,padding:padding+w]


def pool_cupy(x):
    # Same window ordering and padding convention as original MyTorch MaxPoolOp.
    n,c,h,w=x.shape
    k=3;s=2;p=1
    col,_,_,oh,ow=fn._im2col_ext(x,k,k,stride=(s,s),padding=(p,p),xp=cp)
    v=col.reshape(-1,c,k*k)
    y=cp.max(v,axis=2).reshape(n,oh,ow,c).transpose(0,3,1,2)
    mask=cp.argmax(v,axis=2)
    return y,mask


def pool_bwd_cupy(dy,mask,shape):
    n,c,h,w=shape; _,_,oh,ow=dy.shape
    v=dy.transpose(0,2,3,1).reshape(-1,c)
    dcol=cp.zeros((v.shape[0],c,9),dtype=dy.dtype)
    dcol[cp.arange(v.shape[0])[:,None],cp.arange(c)[None,:],mask] = v
    return fn._col2im_ext(dcol.reshape(v.shape[0],-1),shape,3,3,
                          stride=(2,2),padding=(1,1),xp=cp)


@dataclass
class Case:
    name: str
    operation: str
    shape: tuple
    baseline: object
    optimized: object
    checks: list
    description: str


def rng_arrays(seed,shape,scale=1.0):
    return (np.random.default_rng(seed).standard_normal(shape)*scale).astype(np.float32)


def bn_cases(args):
    from mytorch.cuda.batchnorm_cuda_precise import batchnorm_train_cuda
    from mytorch.cuda.batchnorm_backward_v2 import batchnorm_backward_train_cuda_v2
    shape=(2,128,10,20)
    x_np=rng_arrays(args.seed+1,shape,.7)
    dy_np=rng_arrays(args.seed+2,shape,.06)
    g_np=rng_arrays(args.seed+3,(1,shape[1],1,1),.15)+1
    b_np=rng_arrays(args.seed+4,(1,shape[1],1,1),.2)
    rm_np=np.zeros_like(g_np); rv_np=np.ones_like(g_np)
    x=c32(x_np);dy=c32(dy_np);g=c32(g_np);b=c32(b_np)
    # Benchmark arms use separate persistent running buffers; training BN updates in place.
    rm0=c32(rm_np);rv0=c32(rv_np);rm1=c32(rm_np);rv1=c32(rv_np)
    def ref_fwd():
        mean=cp.mean(x,axis=(0,2,3),keepdims=True)
        var=cp.var(x,axis=(0,2,3),keepdims=True)
        m=x.shape[0]*x.shape[2]*x.shape[3]
        rm0[...] = .9*rm0 + .1*mean
        rv0[...] = .9*rv0 + .1*var*(m/(m-1))
        hat=(x-mean)/cp.sqrt(var+1e-5)
        return g*hat+b
    def cuda_fwd():
        return batchnorm_train_cuda(x,g,b,rm1,rv1,eps=1e-5,momentum=.1)[0]
    expected,hat,inv,expected_rm,expected_rv=bn_np(x_np,g_np,b_np,rm_np,rv_np)
    got_fwd=cuda_fwd();sync()
    checks_fwd=[check('BN.forward',got_fwd,expected,args.atol,args.rtol),
                check('BN.running_mean',rm1,expected_rm,args.atol,args.rtol),
                check('BN.running_var',rv1,expected_rv,args.atol,args.rtol)]
    # Precompute the same FP32 data to compare *only* backward routines.
    xhat=c32(hat.astype(np.float32)); inverse=c32(inv.astype(np.float32))
    def ref_bwd():
        dxhat=dy*g
        dx=inverse*(dxhat-cp.mean(dxhat,axis=(0,2,3),keepdims=True)
                     -xhat*cp.mean(dxhat*xhat,axis=(0,2,3),keepdims=True))
        dg=cp.sum(dy*xhat,axis=(0,2,3),keepdims=True)
        db=cp.sum(dy,axis=(0,2,3),keepdims=True)
        return dx,dg,db
    def cuda_bwd():
        return batchnorm_backward_train_cuda_v2(dy,xhat,g,inverse)
    actual=cuda_bwd();sync()
    dx,dg,db=bn_bwd_np(dy_np,hat,inv,g_np)
    checks_bwd=[check(k,v,r,args.atol,args.rtol) for k,v,r in
                zip(('BN.dx','BN.dgamma','BN.dbeta'),actual,(dx,dg,db))]
    return [Case('BN','forward',shape,ref_fwd,cuda_fwd,checks_fwd,'CuPy BN analytic ops vs native BN forward wrapper'),
            Case('BN','backward',shape,ref_bwd,cuda_bwd,checks_bwd,'CuPy analytic dx/dgamma/dbeta vs native BN backward V2')]


def pool_cases(args):
    from mytorch.cuda.maxpool_cuda import maxpool_cuda
    from mytorch.cuda.maxpool_backward_cuda import maxpool_backward_cuda
    shape=(2,64,40,80)
    x_np=rng_arrays(args.seed+10,shape)
    x=c32(x_np)
    def cuda_fwd(): return maxpool_cuda(x,(3,3),(2,2),(1,1))
    ref_y,ref_mask=maxpool_np(x_np)
    y,mask=cuda_fwd();sync()
    checks_fwd=[check('MFWD.output',y,ref_y,args.atol,args.rtol),
                check('MFWD.argmax',mask,ref_mask,0,0)]
    dy_np=rng_arrays(args.seed+11,y.shape,.05)
    dy=c32(dy_np)
    def cuda_bwd():return maxpool_backward_cuda(dy,mask,shape,(3,3),(2,2),(1,1))
    expected=maxpool_grad_np(dy_np,ref_mask,shape)
    checks_bwd=[check('P3.dx',cuda_bwd(),expected,args.atol,args.rtol)]
    return [Case('MFWD','forward',shape,lambda:pool_cupy(x),cuda_fwd,checks_fwd,
                 'CuPy equivalent maxpool forward (including argmax) vs direct CUDA wrapper'),
            Case('P3','backward',shape,lambda:pool_bwd_cupy(dy,mask,shape),cuda_bwd,checks_bwd,
                 'Exactly same precomputed CUDA mask; only maxpool backward')]


def imcol_cases(args):
    from mytorch.cuda.im2col_cuda import im2col_cuda
    from mytorch.cuda.col2im_cuda import col2im_cuda
    specs=[(2,64,20,40,3,1,1)]
    if args.all_shapes:
        specs += [(2,128,10,20,3,1,1),(2,256,5,10,3,1,1),
                  (2,512,3,5,3,1,1),(2,64,20,40,3,2,1),
                  (2,3,80,160,7,2,3)]
    cases=[]
    for idx,(n,c,h,w,k,s,p) in enumerate(specs):
        shape=(n,c,h,w)
        x_np=rng_arrays(args.seed+20+idx,shape)
        x=c32(x_np)
        base=lambda x=x,k=k,s=s,p=p:fn._im2col(x,k,k,s,p,xp=cp)[0]
        fast=lambda x=x,k=k,s=s,p=p:im2col_cuda(x,k,k,stride=s,padding=p)
        checks=[check('P1.im2col',fast(),im2col_np(x_np,k,k,s,p),args.atol,args.rtol)]
        cases.append(Case('P1','im2col',shape,base,fast,checks,f'K{k} S{s} P{p}; no GEMM'))
        oh=(h+2*p-k)//s+1;ow=(w+2*p-k)//s+1
        col_np=rng_arrays(args.seed+30+idx,(n*oh*ow,c*k*k),.05)
        col=c32(col_np)
        base_b=lambda col=col,shape=shape,k=k,s=s,p=p:fn._col2im(col,shape,k,k,s,p,xp=cp)
        fast_b=lambda col=col,shape=shape,k=k,s=s,p=p:col2im_cuda(col,shape,k,k,s,p,xp=cp)
        checks=[check('P1.col2im',fast_b(),col2im_np(col_np,shape,k,k,s,p),args.atol,args.rtol)]
        cases.append(Case('P1','col2im',shape,base_b,fast_b,checks,f'K{k} S{s} P{p}; no GEMM'))
    return cases


def gap_cases(args):
    from mytorch.cuda.global_avgpool_cuda import global_avgpool_forward_cuda, global_avgpool_backward_cuda
    specs=[(2,512,3,5)]
    if args.all_shapes:
        specs += [(2,256,5,10),(2,128,10,20),(2,64,20,40)]
    result=[]
    for idx,shape in enumerate(specs):
        x_np=rng_arrays(args.seed+40+idx,shape)
        x=c32(x_np)
        fwd=lambda x=x:global_avgpool_forward_cuda(x)
        # Compare against direct CuPy reduction; distinguish this from legacy AvgPoolOp.
        baseline=lambda x=x:cp.mean(x,axis=(2,3),keepdims=True)
        expected=x_np.astype(np.float64).mean((2,3),keepdims=True)
        result.append(Case('P2','forward',shape,baseline,fwd,
                           [check('P2.forward',fwd(),expected,args.atol,args.rtol)],
                           'Direct CuPy mean vs native GlobalAvgPool CUDA; not legacy AvgPoolOp'))
        dy_np=rng_arrays(args.seed+50+idx,(shape[0],shape[1],1,1),.02)
        dy=c32(dy_np)
        bwd=lambda dy=dy,shape=shape:global_avgpool_backward_cuda(dy,shape)
        bbase=lambda dy=dy,shape=shape:cp.broadcast_to(dy/(shape[2]*shape[3]),shape).copy()
        expected=np.broadcast_to(dy_np.astype(np.float64)/(shape[2]*shape[3]),shape)
        result.append(Case('P2','backward',shape,bbase,bwd,
                           [check('P2.backward',bwd(),expected,args.atol,args.rtol)],
                           'CuPy broadcast/copy vs native GlobalAvgPool CUDA'))
    return result


def relu_cases(args):
    from mytorch.cuda.relu_backward_cuda import relu_backward_cuda
    shapes=[(2,128,10,20)]
    if args.all_shapes:
        shapes=[(2,64,40,80),(2,64,20,40),(2,128,10,20),(2,512,3,5)]
    cases=[]
    for idx,shape in enumerate(shapes):
        x_np=rng_arrays(args.seed+60+idx,shape)
        dy_np=rng_arrays(args.seed+70+idx,shape,.05)
        x=c32(x_np);dy=c32(dy_np)
        # Original ReLU backward semantics: x>0 gate, zero otherwise.
        ref=lambda x=x,dy=dy:cp.where(x>0,dy,cp.float32(0))
        fast=lambda x=x,dy=dy:relu_backward_cuda(x,dy)
        oracle=np.where(x_np.astype(np.float64)>0,dy_np.astype(np.float64),0.)
        cases.append(Case('P4B','backward',shape,ref,fast,
                          [check('P4B.dx',fast(),oracle,args.atol,args.rtol)],
                          'Direct ReLU backward gate, no ReLU forward or autograd'))
    return cases


def fusion_cases(args):
    # P4C native op is already a discrete fused operator, NOT a BasicBlock.
    from mytorch.cuda.bn_add_relu_p4c import FusedBNAddReLUP4COp
    from mytorch.cuda.batchnorm_cuda_precise import batchnorm_train_cuda
    from mytorch.cuda.batchnorm_backward_v2 import batchnorm_backward_train_cuda_v2
    shape=(2,64,20,40)
    x_np=rng_arrays(args.seed+80,shape,.65)
    residual_np=rng_arrays(args.seed+81,shape,.4)
    g_np=rng_arrays(args.seed+82,(1,64,1,1),.08)+1
    b_np=rng_arrays(args.seed+83,(1,64,1,1),.1)
    rm=np.zeros((1,64,1,1),dtype=np.float32);rv=np.ones_like(rm)
    dy_np=rng_arrays(args.seed+84,shape,.03)
    x=c32(x_np);residual=c32(residual_np);g=c32(g_np);b=c32(b_np);dy=c32(dy_np)
    rr_m=c32(rm);rr_v=c32(rv)
    tx=Tensor(x,requires_grad=True)
    tr=Tensor(residual,requires_grad=True)
    tg=Tensor(g,requires_grad=True)
    tb=Tensor(b,requires_grad=True)
    tm=Tensor(c32(rm),requires_grad=False)
    tv=Tensor(c32(rv),requires_grad=False)
    def ref_fwd():
        y,*_=batchnorm_train_cuda(x,g,b,rr_m,rr_v,eps=1e-5,momentum=.1)
        return cp.maximum(y+residual,cp.float32(0))
    def fused_fwd():
        op=FusedBNAddReLUP4COp(eps=1e-5,momentum=.1,is_train=True)
        return op(tx,tr,tg,tb,tm,tv)
    y,hat,inv,_,_=bn_np(x_np,g_np,b_np,rm,rv)
    pre=y+residual_np.astype(np.float64)
    expected=np.maximum(pre,0)
    result_f=fused_fwd();sync()
    checks_f=[check('P4C.forward',result_f.data,expected,args.atol,args.rtol)]
    # Backward compares only BN2+Add+ReLU2; no convolutions or BasicBlock.
    # Cached input, mask and BN forward are created before timing starts.
    cache_op=FusedBNAddReLUP4COp(eps=1e-5,momentum=.1,is_train=True)
    cache_op(tx,tr,tg,tb,tm,tv);sync()
    output_gate=(cache_op.data > cp.float32(0))
    cached_hat = cache_op.x_hat
    cached_inv = cache_op.inv
    def ref_bwd():
        for param in (tx,tr,tg,tb):param.grad=None
        dy_bn=dy*output_gate
        dx,dg,db= batchnorm_backward_train_cuda_v2(dy_bn,cached_hat,g,cached_inv)
        # Both paths perform four gradient-buffer allocations/accumulations.
        for param,delta in ((tx,dx),(tr,dy_bn),(tg,dg),(tb,db)):
            param.grad=cp.zeros_like(param.data)
            param.grad += delta
        return tx.grad,tr.grad,tg.grad,tb.grad
    def fused_bwd():
        for param in (tx,tr,tg,tb):param.grad=None
        cache_op.backward(dy)
        return tx.grad,tr.grad,tg.grad,tb.grad
    dx_ref, dg_ref, db_ref=bn_bwd_np(dy_np*(pre>0),hat,inv,g_np)
    checks_b=[check(k,v,r,args.atol,args.rtol) for k,v,r in zip(
        ('P4C.dx','P4C.didentity','P4C.dgamma','P4C.dbeta'),fused_bwd(),
        (dx_ref,dy_np.astype(np.float64)*(pre>0),dg_ref,db_ref))]
    return [Case('P4C','forward',shape,ref_fwd,fused_fwd,checks_f,
                 'Only fused BN2+Add+ReLU2; CUDA BN baseline; no conv/BasicBlock'),
            Case('P4C','backward',shape,ref_bwd,fused_bwd,checks_b,
                 'Only fused BN2+Add+ReLU2 backward; CUDA BN backward shared')]


def adam_cases(args):
    # Adam is intentionally a multi-tensor optimizer *operator*, not single .cu launch.
    from mytorch.optim import Adam
    try:
        from mytorch.optim import MultiTensorFusedAdam
    except ImportError:
        from mytorch.optim_cuda_adam import MultiTensorFusedAdam
    elements=args.adam_elements
    tensors=args.adam_tensors
    rng=np.random.default_rng(args.seed+90)
    weights=[(rng.standard_normal(elements)*.04).astype(np.float32) for _ in range(tensors)]
    grads=[(rng.standard_normal(elements)*.015).astype(np.float32) for _ in range(tensors)]
    def make(which):
        ps=[Tensor(c32(w),requires_grad=True) for w in weights]
        for p,g in zip(ps,grads):p.grad=c32(g)
        obj=(Adam if which=='baseline' else MultiTensorFusedAdam)(ps,lr=.001,eps=1e-10,
                    weight_decay=0,betas=(.9,.999))
        return obj,ps
    # Correctness: FP64 first-step reference, including FP64 Adam moment states.
    o,ps=make('cuda');o.step();sync()
    checks=[]
    for i in (0,tensors//2,tensors-1):
        w=weights[i].astype(np.float64);g=grads[i].astype(np.float64)
        m=.1*g;v=.001*g*g
        step_size=.001*math.sqrt(1.-.999)/(1.-.9)
        expected=w-step_size*m/(np.sqrt(v)+1e-10)
        checks.append(check(f'ADAM.param[{i}]',ps[i].data,expected,args.atol,args.rtol))
        st=o.state[ps[i]]
        checks.append(check(f'ADAM.m[{i}]',st['v'].data,m,args.atol,args.rtol))
        checks.append(check(f'ADAM.v[{i}]',st['sum'].data,v,args.atol,args.rtol))
    # fresh optimizers for timings (each run's optimizer state advances normally)
    ref_o,_=make('baseline');opt_o,_=make('cuda')
    return [Case('ADAM','step',(tensors,elements),ref_o.step,opt_o.step,checks,
                 'optimizer.step() only, 64x4096 historical benchmark; no zero_grad/FWD/BWD')]


def benchmark(func,warmup,iters):
    for _ in range(warmup):func()
    sync()
    t0=time.perf_counter()
    for _ in range(iters):func()
    sync()
    return (time.perf_counter()-t0)*1000.0/iters


def save_csv(path,rows,headers):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


# Human-readable operator labels; internal short IDs remain for --only filtering.
OPERATOR_NAMES = {
    'BN': 'BatchNorm2d',
    'MFWD': 'MaxPool2d',
    'P3': 'MaxPool2d',
    'P1': 'Im2Col/Col2Im',
    'P2': 'GlobalAvgPool2d',
    'P4B': 'ReLU',
    'P4C': 'FusedBNAddReLU',
    'ADAM': 'FusedAdam',
}


def operator_name(case):
    if case.name == 'P1':
        return 'Im2Col' if case.operation == 'im2col' else 'Col2Im'
    return OPERATOR_NAMES.get(case.name, case.name)


def component_name(component):
    # Numerical detail names also use readable names instead of P1/P2/etc.
    prefix, dot, rest = component.partition('.')
    if prefix == 'P1':
        label = 'Im2Col' if rest.startswith('im2col') else 'Col2Im'
    elif prefix == 'MFWD':
        label = 'MaxPool2d'
    elif prefix == 'P3':
        label = 'MaxPool2d'
    else:
        label = OPERATOR_NAMES.get(prefix, prefix)
    return label + (dot + rest if dot else '')


def measure_case(case,args):
    rows=[]
    for idx in range(args.repeats):
        values={}
        for arm in (('reference','cuda') if idx%2==0 else ('cuda','reference')):
            fncall=case.baseline if arm=='reference' else case.optimized
            values[arm]=benchmark(fncall,args.warmup,args.iters)
        rows.append(dict(operator=operator_name(case),phase=case.operation,shape=size_str(case.shape),
                        description=case.description,round=idx+1,
                        baseline_ms=values['reference'],cuda_ms=values['cuda'],
                        paired_speedup=values['reference']/values['cuda']))
    return rows


def main():
    parser=argparse.ArgumentParser(description='True single-operator MyTorch CUDA benchmark; no ResNet')
    parser.add_argument('--only',default='',help='Comma separated: BN,MFWD,P1,P2,P3,P4B,P4C,ADAM')
    parser.add_argument('--warmup',type=int,default=15)
    parser.add_argument('--iters',type=int,default=40)
    parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--all-shapes',action='store_true',help='Extra ResNet18 shapes')
    parser.add_argument('--atol',type=float,default=1e-4)
    parser.add_argument('--rtol',type=float,default=1e-3)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--adam-tensors',type=int,default=64)
    parser.add_argument('--adam-elements',type=int,default=4096)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--strict',action='store_true',help='Fail if any FP64 check fails')
    parser.add_argument('--outdir',default='profile_reports/true_cuda_operator_b2')
    args=parser.parse_args()
    if min(args.warmup+1,args.iters,args.repeats,args.adam_tensors,args.adam_elements)<1:
        parser.error('Invalid warmup/iters/repeats/Adam sizes')
    known={'BN','MFWD','P1','P2','P3','P4B','P4C','ADAM'}
    selected={t.strip().upper() for t in args.only.split(',') if t.strip()} or known
    if unknown:=selected-known:parser.error('Unknown operators: '+str(unknown))
    output=Path(args.outdir);output.mkdir(parents=True,exist_ok=True)
    gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    gpu=gpu.decode(errors='replace') if isinstance(gpu,bytes) else str(gpu)
    print('GPU:',gpu)
    print('Workload: batch=2; source input=3x80x160; intermediate tensors use ResNet18 shapes')
    print('Time: synchronized Python+GPU wall ms/operation; NOT pure .cu kernel time')
    print('Numerics: independently implemented NumPy float64 oracle, NOT CuPy result')
    raw=[];summary=[];numeric=[];skipped=[]
    factories=[(('BN',),bn_cases),(('MFWD','P3'),pool_cases),
               (('P1',),imcol_cases),(('P2',),gap_cases),
               (('P4B',),relu_cases),(('P4C',),fusion_cases),(('ADAM',),adam_cases)]
    for keys,factory in factories:
        if not selected.intersection(keys):continue
        try:
            cases=[c for c in factory(args) if c.name in selected]
        except Exception as exc:
            print('[ERROR] Could not initialize',keys,':',repr(exc))
            traceback.print_exc()
            skipped.append({'groups':','.join(keys),'error':repr(exc)})
            continue
        for case in cases:
            for detail in case.checks:
                numeric.append(dict(operator=operator_name(case),phase=case.operation,
                                    shape=size_str(case.shape),oracle='NumPy float64 analytic/indexing',
                                    **{**detail, 'component': component_name(detail['component'])}))
            verify=aggregate(case.checks)
            if verify['status'] != 'PASS':
                print('[FAIL] numeric:',operator_name(case),case.operation,verify)
                if args.strict:raise AssertionError(f'{operator_name(case)}/{case.operation} failed FP64 numeric check')
            if args.check_only:
                print(f'[CHECK] {operator_name(case):18s} {case.operation:10s} FP64={verify["max_abs"]:.3e} {verify["status"]}')
                continue
            trials=measure_case(case,args)
            raw.extend(trials)
            r=[t['baseline_ms'] for t in trials]
            c=[t['cuda_ms'] for t in trials]
            speeds=[t['paired_speedup'] for t in trials]
            row=dict(operator=operator_name(case),phase=case.operation,shape=size_str(case.shape),
                     baseline_mean_ms=statistics.mean(r),cuda_mean_ms=statistics.mean(c),
                     baseline_median_ms=statistics.median(r),cuda_median_ms=statistics.median(c),
                     speedup_ratio_of_means=statistics.mean(r)/statistics.mean(c),
                     speedup_paired_median=statistics.median(speeds),
                     speedup_ratio_of_medians=statistics.median(r)/statistics.median(c),
                     numerical_method='NumPy float64 analytic/indexing',
                     max_abs_error=verify['max_abs'],max_rel_error=verify['max_rel'],
                     bad_elements=verify['bad'],status=verify['status'],
                     scope=case.description)
            summary.append(row)
            print(f'{operator_name(case):18s} {case.operation:10s} {size_str(case.shape):17s} '
                  f'baseline={row["baseline_median_ms"]:.4f}ms '
                  f'CUDA={row["cuda_median_ms"]:.4f}ms '
                  f'paired={row["speedup_paired_median"]:.3f}x '
                  f'FP64 max_abs={verify["max_abs"]:.3e} {verify["status"]}')
    # Always write headers, including check-only runs and partial success.
    save_csv(output/'operator_trials.csv',raw,
             ['operator','phase','shape','description','round','baseline_ms','cuda_ms','paired_speedup'])
    save_csv(output/'operator_summary.csv',summary,
             ['operator','phase','shape','baseline_mean_ms','cuda_mean_ms',
              'baseline_median_ms','cuda_median_ms','speedup_ratio_of_means',
              'speedup_paired_median','speedup_ratio_of_medians',
              'numerical_method','max_abs_error','max_rel_error','bad_elements','status','scope'])
    save_csv(output/'operator_numerical.csv',numeric,
             ['operator','phase','shape','oracle','component','max_abs','max_rel','bad','count','status'])
    with (output/'manifest.json').open('w',encoding='utf-8') as f:
        json.dump({'gpu':gpu,'args':vars(args),'benchmark_scope':'direct operator wrappers; host sync wall',
                   'baseline_scope':'direct equivalent CuPy math; not necessarily legacy MyTorch op',
                   'input_shape':[2,3,80,160], 'errors':skipped,
                   'note':'P4C forward includes Fused Function wrapper; Adam is optimizer.step(); neither is a single physical kernel'},
                  f,indent=2,ensure_ascii=False)
    if skipped:
        print('Incomplete groups:',skipped)
    print('[DONE]',output.resolve())
    if skipped:
        raise SystemExit(2)


if __name__=='__main__':
    main()
