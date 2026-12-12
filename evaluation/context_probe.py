"""Offline GT-defined interventions. This module is never imported by inference."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_erosion
import torch
from data.dataset import restore
from engine import checkpoint_model, loader, write_json
from evaluation.metrics import segmentation_metrics


def intervention_masks(target, valid, rng):
    target, valid = target.astype(bool), valid.astype(bool)
    if not target.any():
        return {}
    distance = distance_transform_edt(~target)
    result = {'inside':target & valid}
    for lo, hi in ((0,8),(8,24),(24,48)):
        ring = (distance>lo) & (distance<=hi) & ~target & valid
        result[f'outside_{lo}_{hi}'] = ring
        candidates = np.flatnonzero((distance>48) & ~target & valid)
        count = int(ring.sum())
        if len(candidates) >= count and count:
            control = np.zeros_like(target)
            # A random far-away centre with its nearest available pixels forms a compact control.
            centre = rng.choice(candidates)
            y,x=np.unravel_index(candidates,target.shape)
            cy,cx=np.unravel_index(centre,target.shape)
            selected=candidates[np.argsort((y-cy)**2+(x-cx)**2)[:count]]
            control.flat[selected]=True
            result[f'control_{lo}_{hi}']=control
    return result


def perturb(image, region, method, rng):
    result=image.copy()
    if not region.any(): return result
    if method=='blur':
        replacement=gaussian_filter(image,2.)
    elif method=='noise':
        values=image[region]
        replacement=rng.normal(float(values.mean()), max(float(values.std()),1e-6), image.shape).clip(0,1)
    else:
        raise ValueError('unknown perturbation')
    result[region]=replacement[region]
    return result


def boundary_displacement(a,b):
    a,b=a.astype(bool),b.astype(bool)
    if not a.any() or not b.any(): return None
    ea,eb=a & ~binary_erosion(a),b & ~binary_erosion(b)
    return float(np.concatenate((distance_transform_edt(~eb)[ea],distance_transform_edt(~ea)[eb])).mean())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--split',choices=('val','test'),default='val')
    parser.add_argument('--out',default='artifacts/context_probe')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--limit',type=int,default=8)
    args=parser.parse_args()
    torch.set_num_threads(4)
    device=torch.device(args.device)
    model,ckpt=checkpoint_model(args.checkpoint,device)
    batches=loader(ckpt['config'],args.split)
    rng=np.random.default_rng(42)
    rows=[]
    with torch.inference_mode():
        for i,batch in enumerate(batches):
            if i>=args.limit: break
            x,v=batch['image'].to(device),batch['valid'].to(device)
            y=batch['mask'][0,0].numpy()>0
            field=v[0,0].cpu().numpy()>0
            image=x[0,0].cpu().numpy()
            geometry=json.loads(batch['geometry'][0])
            from PIL import Image
            sample=batches.dataset.rows[int(batch['index'][0])]
            with Image.open(batches.dataset.root/sample['mask']) as im:
                truth=np.asarray(im.convert('L'))>0
            output=model(x,valid=v,debug=True)
            base=restore(output['segmentation'][0,0].sigmoid().cpu().numpy(),geometry)>=.5
            baseline=segmentation_metrics(base,truth)
            artifact=Path(args.out)/f'case_{i:04d}.npz'
            artifact.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(artifact,image=image,target=y,
                coarse=output['coarse'][0,0].sigmoid().cpu().numpy(),
                final=output['segmentation'][0,0].sigmoid().cpu().numpy(),
                **{k:t.float().cpu().numpy() for k,t in output.get('debug',{}).items()})
            for region_name,region in intervention_masks(y,field,rng).items():
                for method in ('blur','noise'):
                    modified=perturb(image,region,method,rng)
                    tensor=torch.as_tensor(modified,dtype=x.dtype,device=device)[None,None]
                    pred=restore(model(tensor,valid=v)['segmentation'][0,0].sigmoid().cpu().numpy(),geometry)>=.5
                    metrics=segmentation_metrics(pred,truth)
                    rows.append(dict(image=sample['image'],patient_id=sample['patient_id'],region=region_name,
                        method=method,intervened_input_pixels=int(region.sum()),baseline=baseline,metrics=metrics,
                        delta_dice=metrics['dice']-baseline['dice'],
                        delta_boundary_f1=metrics['boundary_f1']-baseline['boundary_f1'],
                        prediction_boundary_shift_px=boundary_displacement(base,pred)))
    write_json(Path(args.out)/'results.json',dict(split=args.split,partial_evaluation=True,
        ring_unit='model input pixels',metric_unit='original image pixels',rows=rows))

if __name__=='__main__': main()
