import inspect
import tempfile
from pathlib import Path
import unittest
import torch
from models import ThyroidSegmentation
from models.region_geometry import build_roles, predicted_signed_distance
from models.region_tokens import build_token_metadata, pool_global_by_role
from models.relation_attention import RegionCrossAttentionBlock
from losses import SegmentationLoss, dice_bce, boundary_target, erode_valid
from engine import checkpoint_model, relation_schedule, load_matching_weights


class RelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def fixture(self):
        q=torch.randn(1,16,9,13,requires_grad=True)
        r=torch.randn_like(q,requires_grad=True)
        valid=torch.ones(1,1,9,13,dtype=torch.bool);valid[:,:,:2,:]=False
        logits=torch.randn(1,1,9,13)
        roles=build_roles(logits,valid)
        d,dv=predicted_signed_distance(logits.sigmoid(),valid)
        meta=build_token_metadata(roles,d,dv,valid)
        g,gm,_=pool_global_by_role(r,meta,grid=(2,2))
        return q,r,meta,(g,gm)

    def test_shift_padding_mask_and_gradients(self):
        for shift in (0,4):
            q,r,meta,global_=self.fixture()
            layer=RegionCrossAttentionBlock(16,4,32,8,shift,2,True)
            out=layer(q,r,meta,global_)
            r2=r.detach().clone();r2[:,:,:2]=1e5
            q2=q.detach().clone();q2[:,:,:2]=-1e5
            g2=global_[0].detach().clone();g2[~global_[1][...,8].bool()]=1e5
            torch.testing.assert_close(out,layer(q2,r2,meta,(g2,global_[1])))
            self.assertEqual(out[:,:,:2].abs().sum(),0)
            out.square().mean().backward()
            for name in ('q','k','v','role'):
                grad=getattr(layer,name).weight.grad
                self.assertTrue(torch.isfinite(grad).all());self.assertGreater(grad.abs().sum(),0)
            self.assertGreater(layer.relative_bias[0].weight.grad.abs().sum(),0)
            self.assertGreater(r.grad.abs().sum(),0)

    def test_all_masked_and_sentinel(self):
        q,r,m,g=self.fixture();m[:,8]=0
        layer=RegionCrossAttentionBlock(16,4,32)
        out=layer(q,r,m,g)
        self.assertTrue(torch.isfinite(out).all());self.assertEqual(out.abs().sum(),0)
        # Exercise exceptional valid query/no valid key path directly.
        qm=torch.zeros(1,2,9);qm[...,8]=1
        km=torch.zeros(1,3,9)
        out=layer.attend(torch.randn(1,2,16),torch.randn(1,3,16),qm,km,torch.zeros(1,1,3,1))
        self.assertTrue(torch.isfinite(out).all());self.assertEqual(out.abs().sum(),0)

    def model(self):
        return ThyroidSegmentation(base=8,heads=2,model_version='relation_v1',relation={
            'dim':16,'heads':2,'ffn_dim':32,'kernel_size':3,'window_chunk_size':2})

    def test_model_outputs_detached_geometry_and_full_gradients(self):
        model=self.model()
        image=torch.rand(2,1,64,96)
        valid=torch.ones_like(image);valid[:,:,:8]=0
        output=model(image,valid,debug=True)
        for key in ('segmentation','boundary','coarse'):
            self.assertEqual(output[key].shape,image.shape)
        self.assertIsNone(output['intermediate_coarse'])
        self.assertEqual(output['attributes'],{})
        self.assertNotIn('mask',inspect.signature(model.forward).parameters)
        output['boundary'].square().mean().backward()
        self.assertIsNone(model.heads.coarse.weight.grad)
        for path in (model.refine.region_conv[0],model.refine.ds_x.offset,model.refine.ds_y.offset,
                     model.refine.layers[0].q,model.refine.layers[1].relative_bias[0]):
            self.assertTrue(torch.isfinite(path.weight.grad).all())
            self.assertGreater(path.weight.grad.abs().sum(),0)
        model.zero_grad()
        output=model(image,valid)
        loss,_=SegmentationLoss()(output,(image>.6).float(),valid)
        loss.backward()
        for parameter in (model.heads.coarse.weight,model.refine.gate.weight):
            self.assertGreater(parameter.grad.abs().sum(),0)

    def test_warmup_and_schedule(self):
        model=self.model();model.relation_alpha=0
        hook=model.refine.register_forward_pre_hook(lambda *args: self.fail('warmup ran relation'))
        output=model(torch.rand(1,1,64,64));hook.remove()
        self.assertEqual(output['boundary'].abs().sum(),0)
        self.assertEqual([relation_schedule(e) for e in (0,14,15,24,25)],[0.,0.,.1,1.,1.])

    def test_checkpoint_roundtrip_and_shape_migration(self):
        model=self.model().eval();x=torch.rand(1,1,64,64)
        config=dict(model=dict(base=8,heads=2,model_version='relation_v1',relation={
            'dim':16,'heads':2,'ffn_dim':32,'kernel_size':3,'window_chunk_size':2}))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            torch.save(dict(config=config,model=model.state_dict()),path)
            loaded,_=checkpoint_model(path,torch.device('cpu'))
            with torch.no_grad():
                torch.testing.assert_close(model(x)['segmentation'],loaded(x)['segmentation'])
            different=ThyroidSegmentation(base=16)
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                report=load_matching_weights(different,path)
            self.assertTrue(report['skipped']);self.assertTrue(report['initialized'])

    def test_losses_equal_sample_weight_and_invalid_pixels(self):
        logits=torch.randn(2,1,8,8,requires_grad=True);target=torch.zeros_like(logits)
        valid=torch.ones_like(logits);valid[0,:,:4]=0
        actual=dice_bce(logits,target,valid)
        expected=sum(dice_bce(logits[i:i+1],target[i:i+1],valid[i:i+1]) for i in range(2))/2
        torch.testing.assert_close(actual,expected)
        actual.backward();self.assertEqual(logits.grad[0,:,:4].abs().sum(),0)
        torch.testing.assert_close(dice_bce(logits,target,valid*0),logits.sum()*0)
        target.fill_(1)
        self.assertEqual(boundary_target(target,2,valid).sum(),0)
        self.assertEqual(erode_valid(torch.ones(1,1,8,8),2).sum(),16)

    def test_cpu_bfloat16(self):
        model=self.model();x=torch.rand(1,1,64,64)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            out=model(x)
            loss,_=SegmentationLoss()(out,(x>.6).float(),torch.ones_like(x))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

if __name__=='__main__': unittest.main()
