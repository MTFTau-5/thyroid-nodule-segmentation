"""Export binary/probability masks and overlays; never attribute labels or prose."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from data.dataset import letterbox, restore
from engine import checkpoint_model, write_json
from inference import predict_probability, validate_scales


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--input',required=True,help='one image or directory of images')
    p.add_argument('--out',default='artifacts/predictions')
    p.add_argument('--valid', help='field-of-view mask, or matching directory; never a lesion mask')
    p.add_argument('--debug-limit', type=int, default=0, help='save geometry/gate/offset arrays for first N images')
    p.add_argument('--device',default='cpu'); p.add_argument('--threshold',type=float)
    p.add_argument('--tta-flip',action='store_true',help='average original and horizontal-flip probabilities')
    p.add_argument('--tta-scales',type=float,nargs='+',default=[1.],help='scale factors, e.g. 0.75 1 1.25')
    args=p.parse_args()
    args.tta_scales = validate_scales(args.tta_scales)

    torch.set_num_threads(4)
    device=torch.device(args.device)
    model,ckpt=checkpoint_model(args.checkpoint,device)
    if args.threshold is None: args.threshold=ckpt['config'].get('inference',{}).get('threshold',.5)
    if not 0<=args.threshold<=1: raise ValueError('threshold must be in [0,1]')
    source=Path(args.input)
    paths=sorted(p for p in source.rglob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')) if source.is_dir() else [source]
    if not paths: raise ValueError('no images found')
    root=source if source.is_dir() else source.parent
    output=Path(args.out).resolve()
    if source.is_dir() and (output==source.resolve() or source.resolve() in output.parents):
        raise ValueError('output directory must be outside input tree')
    summary=[]
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as im: image=im.convert('L')
            prepared,_,valid,geometry=letterbox(image,size=ckpt['config']['size'],
                upscale=ckpt['config'].get('upscale',True),
                resize_filter=ckpt['config'].get('resize_filter','bilinear'))
            x=torch.from_numpy(np.asarray(prepared,dtype=np.float32).copy()[None,None]/255.).to(device)
            if args.valid:
                field_path=Path(args.valid)/path.relative_to(root) if Path(args.valid).is_dir() else Path(args.valid)
                with Image.open(field_path) as im:
                    field=im.convert('L')
                if field.size != image.size:
                    raise ValueError('image/valid size mismatch')
                _,field_canvas,_,_=letterbox(image, field, size=ckpt['config']['size'],
                    upscale=ckpt['config'].get('upscale',True), resize_filter=ckpt['config'].get('resize_filter','bilinear'))
                valid *= np.asarray(field_canvas)>0
            v=torch.from_numpy(valid[None,None]).to(device)
            prediction=model(x, valid=v, debug=len(summary)<args.debug_limit)
            prob=predict_probability(model,x,args.tta_scales,args.tta_flip,output=prediction,valid=v)[0,0].cpu().numpy()
            boundary=predict_probability(model,x,args.tta_scales,args.tta_flip,output=prediction,valid=v,key='boundary')[0,0].cpu().numpy()
            boundary=restore(boundary,geometry)
            prob=restore(prob,geometry)
            original_valid=restore(valid.astype('uint8'),geometry,mask=True)>0
            mask=(prob>=args.threshold) & original_valid
            # Preserve full basename (including extension) to avoid jpg/png stem collisions.
            destination=output/path.relative_to(root)
            destination.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(original_valid.astype('uint8')*255).save(str(destination)+'.valid.png')
            Image.fromarray(mask.astype('uint8')*255).save(str(destination)+'.mask.png')
            Image.fromarray((boundary*65535).round().astype('uint16')).save(str(destination)+'.boundary.png')
            if prediction.get('debug'):
                np.savez_compressed(str(destination)+'.debug.npz', **{
                    key:value.detach().float().cpu().numpy() for key,value in prediction['debug'].items()})
            Image.fromarray((prob*65535).round().astype('uint16')).save(str(destination)+'.prob.png')
            overlay=np.asarray(image.convert('RGB')).copy()
            overlay[mask]=(overlay[mask]*.6+np.array([255,0,0])*.4).astype('uint8')
            Image.fromarray(overlay).save(str(destination)+'.overlay.png')
            summary.append(dict(image=str(path),geometry=geometry,foreground_pixels=int(mask.sum()),
                segmentation_status='empty_prediction' if not mask.any() else 'predicted',
                mean_probability=float(prob.mean()), max_probability=float(prob.max()),
                valid_source=args.valid or 'full image rectangle; UI/fan exclusions not inferred'))
    write_json(output/'prediction_metadata.json',dict(checkpoint=str(Path(args.checkpoint).resolve()),
        threshold=args.threshold,checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        tta={'scales':list(args.tta_scales),'horizontal_flip':args.tta_flip}, outputs=summary))
    print(f'Wrote {len(paths)} image masks at original resolution to {output}')


if __name__=='__main__': main()
