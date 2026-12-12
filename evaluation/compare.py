"""Paired patient bootstrap for fixed, matched evaluation exports."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from engine import write_json


def paired_bootstrap(baseline, candidate, metric='dice', seed=42, repeats=2000):
    left = {(r['patient_id'],r['image']):r for r in baseline}
    right = {(r['patient_id'],r['image']):r for r in candidate}
    if len(left)!=len(baseline) or len(right)!=len(candidate) or left.keys()!=right.keys():
        raise ValueError('exports must contain unique, identical patient/image pairs')
    differences=defaultdict(list)
    for key,row in left.items():
        if row[metric] is None or right[key][metric] is None:
            raise ValueError('undefined metrics require explicit failure analysis, not silent exclusion')
        differences[key[0]].append(right[key][metric]-row[metric])
    values=np.asarray([np.mean(v) for v in differences.values()])
    if not len(values):raise ValueError('empty comparison')
    rng=np.random.default_rng(seed)
    samples=np.array([rng.choice(values,len(values),replace=True).mean() for _ in range(repeats)])
    low,high=np.percentile(samples,[2.5,97.5])
    return dict(metric=metric,mean_difference=float(values.mean()),ci95=[float(low),float(high)],
                patients=len(values),seed=seed,repeats=repeats)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True)
    p.add_argument('--out',default='artifacts/comparison.json')
    args=p.parse_args()
    left,right=(json.loads(Path(path).read_text()) for path in (args.baseline,args.candidate))
    write_json(args.out,{metric:paired_bootstrap(left,right,metric) for metric in ('dice','iou','boundary_f1')})
