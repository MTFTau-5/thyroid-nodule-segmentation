"""Optimized batching must retain the old operator and checkpoint state layout."""
from copy import deepcopy
import unittest
import torch
from models.relation_attention import RegionCrossAttentionBlock
from models.region_geometry import build_roles, predicted_signed_distance
from models.region_tokens import build_token_metadata, pool_global_by_role
from engine import resume_model_config
from relation_attention_reference import ReferenceRegionCrossAttentionBlock


class RelationPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def inputs(self, masked, dtype=torch.float32):
        generator = torch.Generator().manual_seed(185)
        q = torch.randn(2, 16, 17, 19, generator=generator, dtype=dtype)
        c = torch.randn(q.shape, generator=generator, dtype=dtype)
        logits = torch.randn(2, 1, 17, 19, generator=generator)
        valid = torch.ones_like(logits, dtype=torch.bool)
        if masked:
            valid[0, :, :8] = False
            valid[1, :, :9, :8] = False
        roles = build_roles(logits, valid)
        distance, reliable = predicted_signed_distance(logits.sigmoid(), valid)
        m = build_token_metadata(roles, distance, reliable, valid)
        return q, c, m

    def run_operator(self, op, tensors, amp=False, global_keys=True):
        q, c, meta = tensors
        q, c = q.clone().requires_grad_(), c.clone().requires_grad_()
        with torch.autocast(q.device.type, dtype=torch.float16 if q.is_cuda else torch.bfloat16, enabled=amp):
            g, gm, _ = pool_global_by_role(c, meta, grid=(2, 2))
            if not global_keys:
                g, gm = g[:, :0], gm[:, :0]
            result = op(q, c, meta, (g, gm), debug=True)
            probe = torch.linspace(-1, 1, result.numel(),device=result.device).reshape_as(result)
            loss = (result.float() * probe).square().mean()
        scale = 128. if q.is_cuda and amp else 1.
        (loss*scale).backward()
        grads = {name:p.grad.clone()/scale for name,p in op.named_parameters() if p.grad is not None}
        return result.detach(), q.grad/scale, c.grad/scale, grads, op.sampled_attention

    def test_original_forward_backward_and_debug_match(self):
        for masked, shift, cp, chunk, global_keys in (
                (False,0,False,64,True), (True,4,True,7,True),
                (True,0,True,64,False), (False,4,False,5,True)):
            with self.subTest(masked=masked,shift=shift,checkpoint=cp,chunk=chunk):
                torch.manual_seed(31)
                before = ReferenceRegionCrossAttentionBlock(16,4,32,8,shift,4,cp)
                after = RegionCrossAttentionBlock(16,4,32,8,shift,chunk,cp)
                after.load_state_dict(before.state_dict(), strict=True)
                self.assertEqual(list(before.state_dict()), list(after.state_dict()))
                inputs = self.inputs(masked)
                old = self.run_operator(before, inputs, global_keys=global_keys)
                new = self.run_operator(after, inputs, global_keys=global_keys)
                for a,b in zip(old[:3],new[:3]):
                    torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
                self.assertEqual(old[3].keys(),new[3].keys())
                for key in old[3]:
                    torch.testing.assert_close(old[3][key],new[3][key],atol=2e-6,rtol=2e-5,msg=key)
                torch.testing.assert_close(old[4],new[4],atol=2e-6,rtol=2e-5)

    def test_bfloat16_checkpoint_grouping(self):
        torch.manual_seed(37)
        before = ReferenceRegionCrossAttentionBlock(16,4,32,8,4,4,True)
        after = RegionCrossAttentionBlock(16,4,32,8,4,64,True)
        after.load_state_dict(before.state_dict())
        old = self.run_operator(before, self.inputs(True), amp=True)
        new = self.run_operator(after, self.inputs(True), amp=True)
        torch.testing.assert_close(old[0],new[0],atol=.025,rtol=.025)
        for key in old[3]:
            self.assertTrue(torch.isfinite(new[3][key]).all(),key)
            torch.testing.assert_close(old[3][key],new[3][key],atol=.003,rtol=.1,msg=key)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_fp16_checkpoint_numerical_parity(self):
        torch.manual_seed(37)
        before = ReferenceRegionCrossAttentionBlock(16,4,32,8,4,4,True).cuda()
        after = RegionCrossAttentionBlock(16,4,32,8,4,64,True).cuda()
        after.load_state_dict(before.state_dict())
        inputs = tuple(t.cuda().half() if i < 2 else t.cuda() for i,t in enumerate(self.inputs(True)))
        old = self.run_operator(before, inputs, amp=True)
        new = self.run_operator(after, inputs, amp=True)
        torch.testing.assert_close(old[0],new[0],atol=.005,rtol=.01)
        for key in old[3]:
            self.assertTrue(torch.isfinite(new[3][key]).all(),key)
            torch.testing.assert_close(old[3][key],new[3][key],atol=.0005,rtol=.03,msg=key)

    def test_all_invalid_gradient_and_no_context_calls(self):
        q,c,m=self.inputs(True)
        q.requires_grad_();m[:,8]=0
        op=RegionCrossAttentionBlock(16,4,32)
        from unittest.mock import patch
        with patch.object(op,'attend_group',side_effect=AssertionError('empty field should skip')):
            out=op(q,c,m,(c.new_zeros(2,64,16),m.new_zeros(2,64,9)))
        self.assertEqual(out.count_nonzero(),0)
        out.sum().backward()
        self.assertEqual(q.grad.count_nonzero(),0)

    def test_training_resume_restores_optimizer_with_new_chunk(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from models import ThyroidSegmentation
        from engine import split_hash

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root/'configs/relation_v1.json').read_text())
        config.update(size=64, batch_size=1, workers=0, cpu_threads=2, epochs=16,
                      warmup_epochs=15, accumulate_steps=1, amp=False)
        config['model']['base'] = 8
        config['model']['relation'].update(dim=16, heads=2, ffn_dim=32, kernel_size=3, window_chunk_size=4)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config.update(data_root=directory, splits=directory, out=str(folder/'run'))
            for i,split in enumerate(('train','val','test')):
                pixels = np.random.default_rng(i).integers(0,256,(64,64),dtype=np.uint8)
                mask = np.zeros((64,64),np.uint8);mask[18:45,20:42]=255
                Image.fromarray(pixels).save(folder/f'{split}.png')
                Image.fromarray(mask).save(folder/f'{split}_mask.png')
                row = dict(image=f'{split}.png',mask=f'{split}_mask.png',patient_id=split,
                           group_id=split,centre='synthetic')
                (folder/f'{split}.jsonl').write_text(json.dumps(row)+'\n')
            model = ThyroidSegmentation(**config['model'])
            model.relation_alpha = 0.
            optimizer = torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,16,eta_min=config['min_lr'])
            output = model(torch.rand(1,1,64,64))
            (output['segmentation'].square().mean()+output['coarse'].square().mean()).backward()
            optimizer.step();scheduler.step()
            scaler = torch.amp.GradScaler('cuda',enabled=False)
            saved = folder/'epoch15.pt'
            torch.save(dict(model=model.state_dict(),config=config,optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=14,best_dice=-1.,
                split_hash=split_hash(config),relation_alpha=0.),saved)
            config_path = folder/'config.json';config_path.write_text(json.dumps(config))
            result = subprocess.run([sys.executable,'train.py','--config',str(config_path),
                '--resume',str(saved),'--device','cpu','--window-chunk-size','64','--no-progress'],
                cwd=root,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            checkpoint = torch.load(folder/'run/last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(checkpoint['epoch'],15)
            self.assertEqual(checkpoint['relation_alpha'],.1)
            self.assertEqual(checkpoint['config']['model']['relation']['window_chunk_size'],64)
            self.assertEqual(max(int(v['step']) for v in checkpoint['optimizer']['state'].values()),2)
            self.assertFalse(torch.equal(checkpoint['model']['heads.segmentation.weight'],model.heads.segmentation.weight))
            self.assertIn('resume_next_epoch=16',result.stdout)

    def test_resume_changes_runtime_group_only(self):
        old={'model_version':'relation_v1','base':32,'relation':{'window_chunk_size':4,'dim':64,'shifts':[0,4]}}
        new=deepcopy(old);new['relation']['window_chunk_size']=64
        self.assertEqual(resume_model_config(old),resume_model_config(new))
        self.assertEqual(old['relation']['window_chunk_size'],4)
        for key,value in (('dim',32),('shifts',[0,0])):
            changed=deepcopy(new);changed['relation'][key]=value
            self.assertNotEqual(resume_model_config(old),resume_model_config(changed))

if __name__=='__main__':unittest.main()
