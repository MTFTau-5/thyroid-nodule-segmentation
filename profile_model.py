"""Batch-one latency and peak memory; EDT timing includes device synchronization."""
import argparse
import json
from pathlib import Path
import time
import torch
from models import ThyroidSegmentation
from engine import write_json
from models.region_geometry import predicted_signed_distance

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config');p.add_argument('--out')
    p.add_argument('--device',default='cpu'); p.add_argument('--size',type=int)
    p.add_argument('--base',type=int);p.add_argument('--rounds',type=int,default=10)
    args=p.parse_args()
    if args.rounds<1: raise ValueError('rounds must be positive')
    torch.set_num_threads(4)
    config=json.loads(Path(args.config).read_text()) if args.config else {'size':512,'model':{'base':64}}
    size=args.size or config['size']
    if args.base: config['model']['base']=args.base
    device=torch.device(args.device)
    model=ThyroidSegmentation(**config['model']).to(device).eval()
    x=torch.rand(1,1,size,size,device=device)
    with torch.inference_mode():
        for _ in range(2): model(x)
        if device.type=='cuda': torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for _ in range(args.rounds): output=model(x)
        if device.type=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        low=torch.rand(1,1,(size+3)//4,(size+3)//4,device=device)
        valid=torch.ones_like(low,dtype=torch.bool)
        start=time.perf_counter()
        for _ in range(args.rounds): predicted_signed_distance(low,valid)
        if device.type=='cuda': torch.cuda.synchronize()
        edt=time.perf_counter()-start
    report=dict(parameters=sum(p.numel() for p in model.parameters()),device=str(device),input_size=size,
        mean_ms=elapsed/args.rounds*1000,synthetic_edt_ms=edt/args.rounds*1000,
        synthetic_edt_fraction=edt/elapsed,edt_note='separate random mixed mask microbenchmark, not in-model fraction',
        peak_cuda_mb=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None,
        output_shapes={k:list(v.shape) for k,v in output.items() if isinstance(v,torch.Tensor)})
    print(json.dumps(report,indent=2))
    if args.out: write_json(args.out,report)
