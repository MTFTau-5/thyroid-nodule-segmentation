"""Run from repository root with: PYTHONPATH=. python scripts/check_relation_overfit.py"""
import json,time
from pathlib import Path
import torch
from engine import loader,seed_everything,write_json
from models import ThyroidSegmentation
from losses import SegmentationLoss

torch.set_num_threads(4);seed_everything(42)
cfg=json.loads(Path('configs/relation_v1.json').read_text())
cfg['size']=128
cfg['model']['base']=8
cfg['model']['relation'].update(dim=16,heads=2,ffn_dim=32,kernel_size=3)
batches=loader(cfg,'train',False)
samples=[batches.dataset[i] for i in range(4)]
x,y,v=(torch.stack([sample[key] for sample in samples]) for key in ('image','mask','valid'))
model=ThyroidSegmentation(**cfg['model'])
opt=torch.optim.AdamW(model.parameters(),lr=.002)
criterion=SegmentationLoss()
records=[];start=time.perf_counter()
for step in range(100):
    opt.zero_grad(set_to_none=True)
    out=model(x,v)
    loss,_=criterion(out,y,v)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if step in (0,24,49,74,99):
        p=(out['segmentation'].detach().sigmoid()>=.5)*v
        dice=(2*(p*y).sum((1,2,3))+1e-6)/(p.sum((1,2,3))+(y*v).sum((1,2,3))+1e-6)
        record=dict(step=step+1,loss=float(loss.detach()),training_dice=float(dice.mean()))
        records.append(record);print(record,flush=True)
write_json('artifacts/relation_v1_validation/overfit.json',dict(samples=[s['image_path'] for s in samples],
    size=cfg['size'],base=cfg['model']['base'],seconds=time.perf_counter()-start,records=records,
    scope='four training samples, augmentation disabled; optimization check only, not generalization'))
