"""Read-only checkpoint diagnosis. Recalibrated BN exists only in memory.
python -m tools.diagnose_driving_validation --run output/driving_cuda_ab/RUN
"""
import os
os.environ['CUPY_ACCELERATORS'] = ''
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cupy as cp
from mytorch import Dataloader, split_driving_log
from mytorch.modules import BatchNorm2d
from model.resnet import ResNet18Original
from compare_driving_cuda import configure, STAGES, module_walk
from train_driving import load_checkpoint, validate, write_json
from profile_driving import table


def evaluate(model, dataset, batch, args):
    metrics, rows = validate(model, Dataloader(dataset,batch_size=batch,shuffle=False),cp,args)
    pred=np.array([r['prediction'] for r in rows]); target=np.array([r['target'] for r in rows])
    error=pred-target
    metrics.update(bias=float(error.mean()), prediction_mean=float(pred.mean()),
                   target_mean=float(target.mean()), target_std=float(target.std()),
                   prediction_std=float(pred.std()), bias_squared=float(error.mean()**2),
                   mse_after_oracle_bias_removal=float(np.mean((error-error.mean())**2)))
    for name,mask in [('straight',abs(target)<=.05),('turn',abs(target)>.05)]:
        metrics[name+'_mse']=float(np.mean(error[mask]**2)) if mask.any() else None
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(args.run); out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((root/'manifest.json').read_text())['config']
    train,val=split_driving_log(config['data_root'],val_fraction=config['val_fraction'],gap=config['gap'],
        height=config['height'],width=config['width'],seed=config['seed'],augment=False)
    va=SimpleNamespace(turn_threshold=.05,max_val_steps=0)
    results=[]
    for arm in ['BASE','CUDA']:
        folder=root/'round_01'/'performance'/arm
        model=ResNet18Original(num_classes=1,backend='cuda',gemm_backend='cupy').cuda()
        cfg=next(s for s in STAGES if s.name==arm)
        for checkpoint in ['best','last']:
            configure(model,cfg)
            metadata=load_checkpoint(folder/(checkpoint+'.npz'),model)
            before={k:v.copy() for k,v in model.state_dict().items() if 'running_' in k}
            base=evaluate(model,val,config['batch_size'],va)
            after=model.state_dict()
            assert all(np.array_equal(v,after[k]) for k,v in before.items()), 'Validation mutated BN buffers'
            results.append(dict(arm=arm,checkpoint=checkpoint,epoch=metadata['epoch'],
                                variant='saved_eval',**base))
            # Same trained weights and BN stats, alternate implementation only.
            configure(model,STAGES[-1] if arm=='BASE' else STAGES[0])
            swapped=evaluate(model,val,config['batch_size'],va)
            results.append(dict(arm=arm,checkpoint=checkpoint,epoch=metadata['epoch'],
                                variant='swapped_backend_eval',**swapped))
            configure(model,cfg)
            train_eval=evaluate(model,train,config['batch_size'],va)
            results.append(dict(arm=arm,checkpoint=checkpoint,epoch=metadata['epoch'],
                                variant='train_center_eval',**train_eval))
            # Controlled BN-only intervention: no optimizer, no validation images.
            params=list(model.parameters()); flags=[p.requires_grad for p in params]
            bn=[m for m in module_walk(model) if isinstance(m,BatchNorm2d)]
            momenta=[m.momentum for m in bn]
            for p in params:p.requires_grad=False
            for m in bn:
                m.running_mean.data.fill(0); m.running_var.data.fill(1)
            model.train(); np.random.seed(config['seed'])
            seen=0
            for images,_ in Dataloader(train,batch_size=32,shuffle=True):
                count=images.data.shape[0]; seen+=count
                for m in bn:m.momentum=count/seen
                pred=model(images.cuda())
                del pred,images
            cp.cuda.get_current_stream().synchronize()
            for p,f in zip(params,flags):p.requires_grad=f
            for m,mom in zip(bn,momenta):m.momentum=mom
            recal=evaluate(model,val,config['batch_size'],va)
            results.append(dict(arm=arm,checkpoint=checkpoint,epoch=metadata['epoch'],
                                variant='train_only_BN_recalibration',**recal))
            table(out/'diagnostics.csv',results)
            print(arm,checkpoint,'saved',base['mse'],'bias',base['bias'],
                  'swapped',swapped['mse'],'train_eval',train_eval['mse'],
                  'BN_recal',recal['mse'],flush=True)
        del model
    write_json(out/'results.json',dict(results=results,config=config,
        boundary='BN calibration changes running statistics only in memory, uses training center images only. No original checkpoint modified. Single calibration protocol; not a generalization guarantee.'))


if __name__=='__main__':main()
