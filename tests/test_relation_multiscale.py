"""Verify multi-scale relation refinement, recurrent steps and checkpoint gradients."""
import unittest
from unittest.mock import patch
import torch
from models import ThyroidSegmentation
from models.context_refinement import RelationV1Refinement
from losses import SegmentationLoss, dice_bce


class RelationMultiscaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self, enabled=True, checkpoint=False):
        return dict(base=8, heads=2, depth=3, model_version='relation_v1',
                    multiscale_context=True, refinement_steps=3,
                    relation=dict(dim=16, heads=2, ffn_dim=32, kernel_size=3,
                                  window_chunk_size=32, checkpoint_attention=True,
                                  checkpoint_refinement=checkpoint, enabled=enabled))

    def test_both_scales_run_three_steps_and_receive_gradients(self):
        for enabled in (True, False):
            with self.subTest(attention=enabled):
                model = ThyroidSegmentation(**self.settings(enabled))
                grids = {'mid': [], 'final': []}
                handles = []
                for name, module in [('mid', model.mid_refine), ('final', model.refine)]:
                    handles.append(module.region_conv.register_forward_pre_hook(
                        lambda m, args, n=name: grids[n].append(tuple(args[0].shape[-2:]))))
                image = torch.rand(1, 1, 65, 97)
                valid = torch.ones_like(image);valid[..., :8, :] = 0
                target = (image > .6).float()
                output = model(image, valid, debug=True)
                for h in handles:h.remove()
                self.assertEqual(grids, {'mid': [(9, 13)]*3, 'final': [(17, 25)]*3})
                for key in ('segmentation', 'coarse', 'boundary', 'intermediate_coarse'):
                    self.assertEqual(output[key].shape, image.shape)
                loss, parts = SegmentationLoss()(output, target, valid)
                expected = sum(dice_bce(output[k],target,valid) for k in ('coarse','intermediate_coarse'))/2
                torch.testing.assert_close(parts['coarse'], expected.detach())
                loss.backward()
                active = [model.mid_head.weight, model.heads.coarse.weight,
                          model.mid_refine.ds_x.offset.weight, model.refine.ds_x.offset.weight]
                for module in (model.mid_refine, model.refine):
                    active.append(module.layers[0].q.weight if enabled else module.spatial_mix[0].weight)
                for p in active:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad.abs().sum(), 0)

    def test_shared_steps_match_explicit_recurrence(self):
        for enabled in (True,False):
            torch.manual_seed(54)
            common = dict(channels=8,dim=16,heads=2,ffn_dim=32,kernel_size=3,
                          window_chunk_size=32,enabled=enabled,checkpoint_attention=False)
            recurrent = RelationV1Refinement(**common, steps=3)
            single = RelationV1Refinement(**common)
            single.load_state_dict(recurrent.state_dict(),strict=True)
            self.assertEqual(list(single.state_dict()),list(recurrent.state_dict()))
            x=torch.rand(1,8,9,13);coarse=torch.randn(1,1,9,13);valid=torch.ones_like(coarse,dtype=torch.bool)
            valid[..., :2, :]=False
            expected=x
            for _ in range(3):expected,edge,_=single(expected,coarse,valid,alpha=.4)
            actual,actual_edge,_=recurrent(x,coarse,valid,alpha=.4)
            torch.testing.assert_close(actual,expected)
            torch.testing.assert_close(actual_edge,edge)

    def check_checkpoint(self, device, amp):
        for enabled in (True,False):
            torch.manual_seed(55)
            direct=ThyroidSegmentation(**self.settings(enabled)).to(device)
            checked=ThyroidSegmentation(**self.settings(enabled,True)).to(device)
            checked.load_state_dict(direct.state_dict(),strict=True)
            image=torch.rand(1,1,64,64,device=device);valid=torch.ones_like(image);valid[..., :8, :]=0
            results=[]
            for model in (direct,checked):
                with torch.autocast(device.type,enabled=amp):
                    output=model(image,valid,debug=True)
                    loss,_=SegmentationLoss()(output,(image>.6).float(),valid)
                (loss*128 if amp else loss).backward()
                results.append((output,{n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}))
            tol=dict(atol=5e-4,rtol=.03) if amp else dict(atol=2e-6,rtol=2e-5)
            for key in ('segmentation','boundary','coarse','intermediate_coarse'):
                torch.testing.assert_close(results[0][0][key],results[1][0][key],**tol)
            torch.testing.assert_close(results[0][0]['debug']['gate'],results[1][0]['debug']['gate'],**tol)
            self.assertEqual(results[0][1].keys(),results[1][1].keys())
            for key,grad in results[0][1].items():
                self.assertTrue(torch.isfinite(results[1][1][key]).all(),key)
                torch.testing.assert_close(grad,results[1][1][key],msg=key,**tol)

    def test_nested_checkpoint_forward_backward_parity(self):
        self.check_checkpoint(torch.device('cpu'),False)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA not available')
    def test_cuda_fp16_nested_checkpoint_parity(self):
        self.check_checkpoint(torch.device('cuda'),True)

    def test_warmup_skips_both_refinements_but_keeps_coarse_supervision(self):
        model=ThyroidSegmentation(**self.settings());model.relation_alpha=0
        with patch.object(model.mid_refine,'forward',side_effect=AssertionError('mid ran')), \
             patch.object(model.refine,'forward',side_effect=AssertionError('final ran')):
            image=torch.rand(1,1,64,64);output=model(image)
        self.assertEqual(output['boundary'].count_nonzero(),0)
        criterion=SegmentationLoss();criterion.boundary_scale=0
        loss,_=criterion(output,(image>.6).float(),torch.ones_like(image));loss.backward()
        self.assertGreater(model.mid_head.weight.grad.abs().sum(),0)

    def test_default_single_scale_matches_explicit_one_step(self):
        kwargs=self.settings();kwargs.pop('multiscale_context');kwargs.pop('refinement_steps')
        a=ThyroidSegmentation(**kwargs);b=ThyroidSegmentation(**kwargs,refinement_steps=1,multiscale_context=False)
        b.load_state_dict(a.state_dict(),strict=True)
        with torch.no_grad():
            image=torch.rand(1,1,64,64)
            torch.testing.assert_close(a(image)['segmentation'],b(image)['segmentation'])
        self.assertIsNone(a.mid_refine)

    def test_invalid_steps_rejected(self):
        for steps in (0,-1,1.5,True):
            with self.assertRaises(ValueError):ThyroidSegmentation(base=8,model_version='relation_v1',refinement_steps=steps)
            with self.assertRaises(ValueError):RelationV1Refinement(8,steps=steps)

if __name__=='__main__':unittest.main()
