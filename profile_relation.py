"""Benchmark forward/backward of relation layers or the full model, without updating weights."""
import argparse
from copy import deepcopy
import gc
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from engine import seed_everything, write_json
from losses import SegmentationLoss
from models import ThyroidSegmentation
from models.region_geometry import build_roles, predicted_signed_distance
from models.region_tokens import build_token_metadata, pool_global_by_role
from models.relation_attention import RegionCrossAttentionBlock


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def reference_class():
    path = Path(__file__).parent/'tests/relation_attention_reference.py'
    spec = importlib.util.spec_from_file_location('relation_attention_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ReferenceRegionCrossAttentionBlock


def benchmark(config, args, chunk, implementation):
    seed_everything(42)
    device = torch.device(args.device)
    amp = args.amp and device.type == 'cuda'
    size, batch = config['size'], config['batch_size']
    settings = deepcopy(config['model']['relation'])
    if args.scope == 'relation':
        dim = settings.get('dim',64)
        h = (size+3)//4
        cls = reference_class() if implementation == 'reference' else RegionCrossAttentionBlock
        options = {k:settings[k] for k in ('dim','heads','ffn_dim','window_size','checkpoint_attention',
                   'relative_bias_hidden','use_roles','use_distance') if k in settings}
        options['window_chunk_size'] = chunk
        model = nn.ModuleList([cls(shift=shift, **options) for shift in settings.get('shifts',[0,4])]).to(device)
        # Typical AMP decoder dtype; geometry remains float32.
        feature_dtype = torch.float16 if amp else torch.float32
        query = torch.randn(batch,dim,h,h,device=device,dtype=feature_dtype,requires_grad=True)
        context = torch.randn_like(query,requires_grad=True)
        logits = torch.randn(batch,1,h,h,device=device)
        valid = torch.ones_like(logits,dtype=torch.bool)
        roles = build_roles(logits,valid,settings.get('role_radius',2))
        distance,reliable = predicted_signed_distance(logits.sigmoid(),valid,settings.get('distance_clip',16))
        meta = build_token_metadata(roles,distance,reliable,valid)

        def forward():
            g,gm,_ = pool_global_by_role(context,meta,settings.get('global_grid',(4,4)),
                                        settings.get('global_min_mass',1),settings.get('use_roles',True))
            if not settings.get('use_global',True):g,gm=g[:,:0],gm[:,:0]
            out = query
            for layer in model:
                out = layer(out,context,meta,(g,gm))
            return out.float().square().mean()

        def zero():
            query.grad = context.grad = None
            model.zero_grad(set_to_none=True)
    else:
        if implementation != 'optimized':
            raise ValueError('reference implementation is available for --scope relation only')
        model_config=deepcopy(config['model'])
        model_config['relation']['window_chunk_size']=chunk
        model=ThyroidSegmentation(**model_config).to(device)
        if args.checkpoint:
            state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model'],strict=True)
            del state
        # Always benchmark the full branch, even if the checkpoint was warm-up.
        model.relation_alpha=1.
        image=torch.rand(batch,1,size,size,device=device)
        valid=torch.ones_like(image)
        target=(image>.7).float()
        criterion=SegmentationLoss(**config['loss'])

        def forward():
            return criterion(model(image,valid=valid),target,valid)[0]

        def zero():
            model.zero_grad(set_to_none=True)

    model.train()
    scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=128.)
    forward_times,backward_times=[],[]
    peak=0
    for i in range(args.warmup+args.rounds):
        zero()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        start=time.perf_counter()
        with torch.autocast(device.type,enabled=amp):loss=forward()
        synchronize(device)
        forward_end=time.perf_counter()
        scaler.scale(loss).backward()
        synchronize(device)
        backward_end=time.perf_counter()
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('nonfinite gradients; reduce benchmark scaler init_scale')
        if i>=args.warmup:
            forward_times.append(forward_end-start)
            backward_times.append(backward_end-forward_end)
            if device.type=='cuda':peak=max(peak,torch.cuda.max_memory_allocated(device))
        del loss
    return dict(implementation=implementation,window_chunk_size=chunk,
                forward_ms=statistics.median(forward_times)*1000,
                backward_ms=statistics.median(backward_times)*1000,
                step_ms=statistics.median([f+b for f,b in zip(forward_times,backward_times)])*1000,
                peak_cuda_allocated_gb=peak/1024**3 if device.type=='cuda' else None,
                parameters=sum(p.numel() for p in model.parameters()),status='ok')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/relation_v1.json')
    p.add_argument('--device',default='cpu')
    p.add_argument('--scope',choices=('relation','model'),default='relation')
    p.add_argument('--chunks',type=int,nargs='+',default=[64])
    p.add_argument('--include-reference',action='store_true',help='also time the old chunk=4 implementation; can be slow')
    p.add_argument('--batch-size',type=int);p.add_argument('--size',type=int)
    p.add_argument('--rounds',type=int,default=3);p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--checkpoint',help='optional model weights, only used with --scope model')
    p.add_argument('--out',default='artifacts/relation_performance/profile.json')
    args=p.parse_args()
    if args.rounds<1 or args.warmup<0 or min(args.chunks)<1:raise ValueError('invalid rounds/warmup/chunks')
    if args.include_reference and args.scope!='relation':raise ValueError('reference requires --scope relation')
    if args.checkpoint and args.scope!='model':raise ValueError('--checkpoint requires --scope model')
    config=json.loads(Path(args.config).read_text())
    if args.batch_size is not None:config['batch_size']=args.batch_size
    if args.size is not None:config['size']=args.size
    if config['batch_size']<1 or config['size']<32:raise ValueError('invalid input size/batch')
    if config['model'].get('model_version')!='relation_v1':raise ValueError('use a relation_v1 config')
    torch.set_num_threads(config.get('cpu_threads',4))
    jobs=([('reference',4)] if args.include_reference else [])+[('optimized',c) for c in args.chunks]
    results=[]
    for implementation,chunk in jobs:
        print(f'Benchmark {implementation} chunk={chunk} scope={args.scope}',flush=True)
        try:
            result=benchmark(config,args,chunk,implementation)
        except torch.OutOfMemoryError:
            result=dict(implementation=implementation,window_chunk_size=chunk,status='out_of_memory')
        results.append(result)
        print(json.dumps(result),flush=True)
        gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    report=dict(torch=torch.__version__,device=args.device,
        gpu=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else None,
        scope=args.scope,size=config['size'],batch_size=config['batch_size'],rounds=args.rounds,warmup=args.warmup,
        amp=args.amp and args.device.startswith('cuda'),results=results,
        note='synthetic full-valid input; forward + backward only, no loader/optimizer; relation scope excludes backbone and EDT')
    write_json(args.out,report)

if __name__=='__main__':main()
