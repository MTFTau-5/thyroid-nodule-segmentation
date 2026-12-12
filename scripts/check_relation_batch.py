"""Run from repository root with: PYTHONPATH=. python scripts/check_relation_batch.py"""
import json,time
from pathlib import Path
import torch
from engine import loader,seed_everything,write_json,geometry_diagnostics
from models import ThyroidSegmentation
from losses import SegmentationLoss

torch.set_num_threads(4);seed_everything(42)
cfg=json.loads(Path('configs/relation_v1.json').read_text())
cfg['batch_size']=1
batch=next(iter(loader(cfg,'train',False)))
x,y,v=(batch[k] for k in ('image','mask','valid'))
model=ThyroidSegmentation(**cfg['model'])
optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
start=time.perf_counter()
out=model(x,v,debug=True)
loss,_=SegmentationLoss()(out,y,v)
loss.backward()
grads={name:float(p.grad.abs().sum()) for name,p in model.named_parameters() if p.grad is not None}
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
optimizer.step()
report=dict(image=batch['image_path'][0],size=512,base=32,loss=float(loss.detach()),
    update_seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()),
    nonzero_gradient_parameters=sum(value>0 for value in grads.values()),
    geometry=geometry_diagnostics(out),device='cpu')
model.eval()
with torch.no_grad(): expected=model(x,v)['segmentation']
path=Path('artifacts/relation_v1_validation/real_batch.pt')
path.parent.mkdir(parents=True,exist_ok=True)
torch.save(dict(model=model.state_dict(),config=cfg),path)
from engine import checkpoint_model
loaded,_=checkpoint_model(path,torch.device('cpu'))
with torch.no_grad():torch.testing.assert_close(loaded(x,v)['segmentation'],expected)
report['checkpoint_roundtrip']='passed'
write_json('artifacts/relation_v1_validation/real_batch.json',report)
print(json.dumps(report,indent=2))
