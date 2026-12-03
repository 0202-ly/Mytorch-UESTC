"""Independent NumPy float64 mathematical oracles for MyTorch operators.

Not an alternative CuPy implementation: these routines operate on CPU float64
and compute forward/backward from mathematical definitions. Untimed.
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def as64(x):
    return np.asarray(x, dtype=np.float64)


def mse_value_and_grad(y, target):
    y, target = as64(y), as64(target)
    if y.shape != target.shape:
        raise ValueError(f'Numerical oracle: MSE shape mismatch {y.shape} / {target.shape}')
    delta = y - target
    return float(np.mean(delta * delta, dtype=np.float64)), (2.0 / delta.size) * delta


def bn_forward(x, gamma, beta, run_mean, run_var, *, eps, momentum):
    x, gamma, beta = as64(x), as64(gamma), as64(beta)
    mean = np.mean(x, axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    centered = x - mean
    variance = np.mean(centered * centered, axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    inv = 1.0 / np.sqrt(variance + float(eps))
    xhat = centered * inv
    y = gamma * xhat + beta
    m = x.shape[0] * x.shape[2] * x.shape[3]
    unbiased = variance * (m / (m-1)) if m > 1 else variance
    next_mean = (1.0-float(momentum))*as64(run_mean) + float(momentum)*mean
    next_var = (1.0-float(momentum))*as64(run_var) + float(momentum)*unbiased
    return y, (xhat, inv, gamma), next_mean, next_var


def bn_backward(dy, cache):
    xhat, inv, gamma = cache
    dy = as64(dy)
    m = dy.shape[0] * dy.shape[2] * dy.shape[3]
    dgamma = np.sum(dy*xhat, axis=(0,2,3), keepdims=True, dtype=np.float64)
    dbeta = np.sum(dy, axis=(0,2,3), keepdims=True, dtype=np.float64)
    dxhat = dy*gamma
    dx = inv*(dxhat - np.mean(dxhat,axis=(0,2,3),keepdims=True)
                  -xhat*np.mean(dxhat*xhat,axis=(0,2,3),keepdims=True))
    return dx, dgamma, dbeta


def relu_forward_backward(x, target):
    y = np.maximum(as64(x), 0.0)
    loss, dy = mse_value_and_grad(y, target)
    return {'output':y,'loss':np.asarray(loss),'input_grad':dy*(as64(x)>0)}


def gap_forward_backward(x, target):
    x = as64(x)
    # AdaptiveAvgPool2d((1, 1)) is spatial mean for any positive H,W.
    y = np.mean(x, axis=(2,3), keepdims=True, dtype=np.float64)
    loss, dy = mse_value_and_grad(y, target)
    dx = np.broadcast_to(dy/(x.shape[2]*x.shape[3]),x.shape).copy()
    return {'output':y,'loss':np.asarray(loss),'input_grad':dx}


def maxpool_forward_backward(x, target, kernel_size, stride, padding):
    x = as64(x)
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    # Match this MyTorch implementation: im2col zero-pads BEFORE max pooling.
    # This differs from frameworks using -inf for padding; explicit by design.
    padded = np.pad(x,((0,0),(0,0),(ph,ph),(pw,pw)),mode='constant',constant_values=0.)
    windows = sliding_window_view(padded, (kh,kw), axis=(2,3))[:,:,::sh,::sw,:,:]
    n,c,oh,ow,_,_ = windows.shape
    flat=windows.reshape(n,c,oh,ow,kh*kw)
    positions=np.argmax(flat,axis=-1)
    y=np.max(flat,axis=-1)
    loss,dy=mse_value_and_grad(y,target)
    dxpad=np.zeros_like(padded,dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            dxpad[:,:,i:i+oh*sh:sh,j:j+ow*sw:sw] += dy*(positions==(i*kw+j))
    dx=dxpad[:,:,ph:ph+x.shape[2],pw:pw+x.shape[3]]
    return {'output':y,'loss':np.asarray(loss),'input_grad':dx}


def conv_forward(x, weight, bias, stride, padding, dilation=(1,1)):
    x,w,b=as64(x),as64(weight),as64(bias)
    sh,sw=stride; ph,pw=padding; dh,dw=dilation
    n,cin,h,ww=x.shape; cout,cinw,kh,kw=w.shape
    if cin!=cinw: raise ValueError('This FP64 oracle supports ordinary (groups=1) ResNet conv only')
    xp=np.pad(x,((0,0),(0,0),(ph,ph),(pw,pw)),mode='constant')
    eff_h=(kh-1)*dh+1;eff_w=(kw-1)*dw+1
    win=sliding_window_view(xp,(eff_h,eff_w),axis=(2,3))[:,:,::sh,::sw,::dh,::dw]
    oh,ow=win.shape[2:4]
    col=np.ascontiguousarray(win.transpose(0,2,3,1,4,5)).reshape(n*oh*ow,-1)
    out=(col @ w.reshape(cout,-1).T + b.reshape(1,cout))
    y=out.reshape(n,oh,ow,cout).transpose(0,3,1,2)
    cache=(x.shape,w,stride,padding,dilation,col,oh,ow)
    return y,cache


def conv_backward(dy,cache):
    xshape,w,stride,padding,dilation,col,oh,ow=cache
    dy=as64(dy)
    n,cin,h,wi=xshape
    cout,_,kh,kw=w.shape
    sh,sw=stride;ph,pw=padding;dh,dw=dilation
    g=dy.transpose(0,2,3,1).reshape(n*oh*ow,cout)
    dweight=(g.T @ col).reshape(w.shape)
    db=np.sum(g,axis=0,keepdims=True,dtype=np.float64)
    dcol=(g @ w.reshape(cout,-1)).reshape(n,oh,ow,cin,kh,kw)
    dxpad=np.zeros((n,cin,h+2*ph,wi+2*pw),dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            di=i*dh;dj=j*dw
            dxpad[:,:,di:di+oh*sh:sh,dj:dj+ow*sw:sw] += dcol[:,:,:,:,i,j].transpose(0,3,1,2)
    dx=dxpad[:,:,ph:ph+h,pw:pw+wi]
    return dx,dweight,db


def bn_module_inputs(bn, to_cpu):
    return tuple(to_cpu(t.data) for t in (bn.weight,bn.bias,bn.running_mean,bn.running_var))


def oracle_bn(mod,x,target,to_cpu):
    y,cache,m,v=bn_forward(x,*bn_module_inputs(mod,to_cpu),eps=mod.eps,momentum=mod.momentum)
    loss,dy=mse_value_and_grad(y,target)
    dx,dg,db=bn_backward(dy,cache)
    return {'output':y,'loss':np.asarray(loss),'input_grad':dx,'grad/weight':dg,
            'grad/bias':db,'buffer/running_mean':m,'buffer/running_var':v}


def oracle_conv(mod,x,target,to_cpu):
    w=to_cpu(mod.weight.data);b=to_cpu(mod.bias.data)
    y,cache=conv_forward(x,w,b,mod.stride,mod.padding,mod.dilation)
    loss,dy=mse_value_and_grad(y,target)
    dx,dw,db=conv_backward(dy,cache)
    return {'output':y,'loss':np.asarray(loss),'input_grad':dx,'grad/weight':dw,'grad/bias':db}


def oracle_block(mod,x,target,to_cpu):
    if mod.downsample is not None:
        raise NotImplementedError('FP64 BasicBlock oracle targets layer1[0] with identity residual only')
    x=as64(x)
    b1=mod.bn1;b2=mod.bn2
    y1,c1=conv_forward(x,to_cpu(mod.conv1.weight.data),to_cpu(mod.conv1.bias.data),
                       mod.conv1.stride,mod.conv1.padding,mod.conv1.dilation)
    z1,cbn1,m1,v1=bn_forward(y1,*bn_module_inputs(b1,to_cpu),eps=b1.eps,momentum=b1.momentum)
    a1=np.maximum(z1,0.0)
    y2,c2=conv_forward(a1,to_cpu(mod.conv2.weight.data),to_cpu(mod.conv2.bias.data),
                       mod.conv2.stride,mod.conv2.padding,mod.conv2.dilation)
    z2,cbn2,m2,v2=bn_forward(y2,*bn_module_inputs(b2,to_cpu),eps=b2.eps,momentum=b2.momentum)
    added=z2+x
    y=np.maximum(added,0.0)
    loss,dy=mse_value_and_grad(y,target)
    ga=dy*(added>0)
    gy2,dg2,dbn2=bn_backward(ga,cbn2)
    ga1,dw2,db2=conv_backward(gy2,c2)
    gy1,dg1,dbn1=bn_backward(ga1*(z1>0),cbn1)
    gx,dw1,db1=conv_backward(gy1,c1)
    return {
        'output':y,'loss':np.asarray(loss),'input_grad':gx+ga,
        'grad/conv1.weight':dw1,'grad/conv1.bias':db1,
        'grad/bn1.weight':dg1,'grad/bn1.bias':dbn1,
        'grad/conv2.weight':dw2,'grad/conv2.bias':db2,
        'grad/bn2.weight':dg2,'grad/bn2.bias':dbn2,
        'buffer/bn1.running_mean':m1,'buffer/bn1.running_var':v1,
        'buffer/bn2.running_mean':m2,'buffer/bn2.running_var':v2,
    }


def first_step_adam_numpy64(parameter,gradient,*,lr,eps=1e-10,beta1=0.9,beta2=0.999):
    """Independent first-step Adam definition, compatible with project's eps placement."""
    p=as64(parameter);g=as64(gradient)
    first_moment=(1.0-beta1)*g
    second_moment=(1.0-beta2)*(g*g)
    step_size=float(lr)*(np.sqrt(1.0-beta2)/(1.0-beta1))
    new_p=p-step_size*first_moment/(np.sqrt(second_moment)+float(eps))
    return new_p,first_moment,second_moment
