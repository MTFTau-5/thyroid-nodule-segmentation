import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from data.dataset import SegmentationDataset, load_manifest, assert_disjoint
from engine import loader, split_hash
from evaluation.metrics import segmentation_metrics, mean_metrics
from evaluation.context_probe import intervention_masks, perturb
from evaluation.compare import paired_bootstrap
from models import ThyroidSegmentation
from losses import SegmentationLoss


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_csv_valid_rotation_and_patient_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            Image.fromarray(np.full((64,64),128,np.uint8)).save(root/'im.png')
            Image.fromarray(np.ones((64,64),np.uint8)*255).save(root/'mask.png')
            field=np.ones((64,64),np.uint8)*255;field[:8]=0
            Image.fromarray(field).save(root/'valid.png')
            row=dict(image_path='im.png',mask_path='mask.png',patient_id='P1',lesion_id='L1',
                     image_id='I1',split='train',valid_path='valid.png')
            with (root/'manifest.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
            cfg=dict(data_root=folder,manifest=str(root/'manifest.csv'),size=64,batch_size=1,seed=42)
            batch=next(iter(loader(cfg,'train')))
            self.assertEqual(batch['valid'][0,0,:8].sum(),0)
            dataset=SegmentationDataset(root,root/'manifest.csv',64,True)
            with patch('data.dataset.random.uniform',side_effect=[10.,1.,1.]),patch('data.dataset.random.random',return_value=1.):
                sample=dataset[0]
            self.assertEqual(sample['valid'][0,0,0],0)
            self.assertEqual(sample['mask'][0,0,0],0)
            self.assertLess(sample['valid'].sum(),torch.count_nonzero(batch['valid']))
            rows=load_manifest(root/'manifest.csv')
            with self.assertRaises(ValueError):assert_disjoint(rows,rows)
            before=split_hash(cfg)
            with (root/'manifest.csv').open('a') as f:f.write('\n')
            self.assertNotEqual(before,split_hash(cfg))

    def test_all_ablation_configs_forward_backward(self):
        root=Path(__file__).resolve().parents[1]
        for name in ('a0','a1','a2','a3','a4','a5','a6','a7','a8'):
            cfg=json.loads((root/f'configs/relation_v1_{name}.json').read_text())
            settings=cfg['model'];settings['base']=8
            settings['relation'].update(dim=16,heads=2,ffn_dim=32,kernel_size=3)
            model=ThyroidSegmentation(**settings)
            x=torch.rand(1,1,64,64);valid=torch.ones_like(x)
            out=model(x,valid)
            loss,_=SegmentationLoss()(out,(x>.5).float(),valid)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(model.refine.gate.weight.grad).all())

    def test_hd95_failure_and_paired_bootstrap(self):
        empty=np.zeros((8,8),bool);full=~empty
        rows=[segmentation_metrics(empty,empty),segmentation_metrics(empty,full)]
        self.assertIsNone(rows[0]['hd95_px']);self.assertFalse(rows[0]['hd95_failure'])
        self.assertTrue(rows[1]['hd95_failure'])
        self.assertEqual(mean_metrics(rows)['hd95_failure_rate'],.5)
        baseline=[dict(image='a',patient_id='p',dice=.4),dict(image='b',patient_id='q',dice=.5)]
        candidate=[dict(r,dice=r['dice']+.1) for r in baseline]
        self.assertAlmostEqual(paired_bootstrap(baseline,candidate)['mean_difference'],.1)
        with self.assertRaises(ValueError):paired_bootstrap(baseline,candidate[:1])

    def test_interventions_preserve_inside_and_match_control_area(self):
        target=np.zeros((160,160),bool);target[65:95,65:95]=True
        rng=np.random.default_rng(42)
        masks=intervention_masks(target,np.ones_like(target),rng)
        image=np.random.default_rng(7).random(target.shape)
        for name,region in masks.items():
            if name=='inside':continue
            self.assertFalse((region & target).any())
            for method in ('blur','noise'):
                result=perturb(image,region,method,rng)
                np.testing.assert_array_equal(result[~region],image[~region])
            if name.startswith('control'):
                self.assertEqual(region.sum(),masks[name.replace('control','outside')].sum())

if __name__=='__main__':unittest.main()
