"""Record actual ResNet GEMMs during one forward/backward pass; no weight update."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ['CUPY_ACCELERATORS'] = ''
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
import cupy as cp
import numpy as np
from mytorch import Dataloader, split_driving_log
from mytorch import function as fn
from mytorch.modules import Module
from mytorch.loss import MSELoss
from model.resnet import ResNet18Original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--height', type=int, default=66)
    parser.add_argument('--width', type=int, default=200)
    parser.add_argument('--output', type=Path, default=ROOT/'output/resnet_shapes')
    args = parser.parse_args()
    if min(args.batch,args.height,args.width)<=0:
        parser.error('All dimensions must be positive')
    np.random.seed(2026)
    cp.random.seed(2026)
    model = ResNet18Original(num_classes=1,backend='cupy',gemm_backend='cupy').cuda().train()
    train, _ = split_driving_log(ROOT/'data',height=args.height,width=args.width,augment=False)
    x,y = next(iter(Dataloader(train,batch_size=args.batch,shuffle=False)))
    x,y = x.cuda(),y.cuda()
    names = {}
    def walk(obj, name):
        if isinstance(obj, Module):
            names[id(obj)] = name
            for key,value in vars(obj).items():
                if not key.startswith('_'):
                    walk(value, (name+'.' if name else '')+key)
        elif isinstance(obj,(list,tuple)):
            for i,value in enumerate(obj):walk(value,f'{name}[{i}]')
    walk(model,'')
    layers, contexts, rows = [], [], []
    module_call, conv_f, conv_b = Module.__call__, fn.Conv2dOp.forward, fn.Conv2dOp.backward
    linear_f, linear_b, gemm = fn.MatMul.forward, fn.MatMul.backward, fn._gemm
    def record(a,b,kind):
        layer = contexts[-1]['layer'] if contexts else layers[-1]
        rows.append(dict(layer=layer,kind=kind,M=int(a.shape[0]),K=int(a.shape[1]),N=int(b.shape[1]),
                         a_shape=str(tuple(a.shape)),b_shape=str(tuple(b.shape))))
    def call(module,*a,**kw):
        layers.append(names.get(id(module), type(module).__name__))
        try:return module_call(module,*a,**kw)
        finally:layers.pop()
    def forward(original, is_linear):
        def wrapped(op,*a,**kw):
            op._shape_probe_layer = layers[-1]
            contexts.append(dict(layer=layers[-1], kinds=['forward']))
            try:
                if is_linear:record(a[0].data,a[1].data,'forward')
                return original(op,*a,**kw)
            finally:contexts.pop()
        return wrapped
    def backward(original,is_linear):
        def wrapped(op,*a,**kw):
            if is_linear:
                kinds = (['input_grad'] if op.a.requires_grad else []) + (['weight_grad'] if op.b.requires_grad else [])
            else:
                kinds = (['weight_grad'] if op.w.requires_grad else []) + (['input_grad'] if op.x.requires_grad else [])
            contexts.append(dict(layer=op._shape_probe_layer,kinds=kinds))
            try:return original(op,*a,**kw)
            finally:contexts.pop()
        return wrapped
    def counted(a,b,xp,backend='cupy'):
        context=contexts[-1]
        kind=context['kinds'][0]
        if kind!='forward':context['kinds'].pop(0)
        record(a,b,kind)
        return gemm(a,b,xp,backend=backend)
    with ExitStack() as stack:
        for owner,key,value in [(Module,'__call__',call),(fn.Conv2dOp,'forward',forward(conv_f,False)),
            (fn.Conv2dOp,'backward',backward(conv_b,False)),(fn.MatMul,'forward',forward(linear_f,True)),
            (fn.MatMul,'backward',backward(linear_b,True)),(fn,'_gemm',counted)]:
            stack.enter_context(patch.object(owner,key,value))
        prediction=model(x)
        MSELoss()(prediction,y).backward()
        cp.cuda.get_current_stream().synchronize()
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    def write(path,values):
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    write(output/'calls.csv',rows)
    counts=Counter((r['kind'],r['M'],r['K'],r['N']) for r in rows)
    unique=[dict(kind=k[0],M=k[1],K=k[2],N=k[3],calls=v) for k,v in counts.items()]
    write(output/'unique_shapes.csv',unique)
    print('Input:',x.data.shape,'Output:',prediction.data.shape,'GEMMs:',len(rows))
    print('Counts:',Counter(r['kind'] for r in rows))
    for r in unique:
        if r['kind']=='forward':print(r)
    print('Saved:',output)


if __name__=='__main__':main()
