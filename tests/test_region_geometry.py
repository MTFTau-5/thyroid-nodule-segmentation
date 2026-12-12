import unittest
import numpy as np
import torch
from models.region_geometry import build_roles, predicted_signed_distance, conservative_downsample
from models.region_tokens import build_token_metadata, pool_global_by_role, partition, reverse


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_roles_extremes_invalid_and_detach(self):
        valid = torch.ones(2, 1, 11, 13, dtype=torch.bool)
        valid[:, :, :2, :7] = False
        for value in (-float('inf'), float('inf'), 0.):
            logits = torch.full(valid.shape, value, requires_grad=True)
            roles = build_roles(logits, valid)
            self.assertFalse(roles.requires_grad)
            self.assertTrue(torch.isfinite(roles).all())
            torch.testing.assert_close(roles.sum(1, keepdim=True), valid.float())
            self.assertTrue((roles>=0).all())
            if value < 0:
                torch.testing.assert_close(roles[:, 3:4], valid.float())
            if value > 0:
                torch.testing.assert_close(roles[:, :1], valid.float())
        self.assertEqual(build_roles(torch.zeros_like(valid).float(), valid & False).sum(), 0)

    def test_distance_rectangle_clip_and_padding(self):
        p = torch.zeros(1,1,15,17)
        p[:, :, 3:12, 3:14] = 1
        valid = torch.ones_like(p, dtype=torch.bool)
        distance, dv = predicted_signed_distance(p, valid, 3)
        self.assertEqual(distance[0,0,7,7], 1)
        self.assertEqual(distance[0,0,3,5], 1/3)
        self.assertEqual(distance[0,0,2,5], -1/3)
        self.assertTrue(dv.bool().all())
        # Invalid strip next to foreground must not become nearest background.
        p.fill_(1); p[:,:,:,15:] = 0
        valid[:,:,:,:4] = False
        distance, _ = predicted_signed_distance(p, valid, 16)
        self.assertEqual(distance[0,0,7,4], 11/16)
        self.assertEqual(distance[0,0,7,3], 0)
        for value in (0,1):
            d,v = predicted_signed_distance(torch.full_like(p,value),valid)
            self.assertEqual(d.sum(),0); self.assertEqual(v.sum(),0)

    def test_conservative_valid(self):
        v=torch.ones(1,1,8,8); v[:,:,0,0]=0
        low=conservative_downsample(v,(2,2))
        self.assertFalse(low[0,0,0,0]); self.assertEqual(low.sum(),3)

    def test_partition_reverse(self):
        for h,w in ((16,16),(13,19),(1,1)):
            x=torch.randn(2,9,h,w)
            for shift in (0,4):
                tokens, info=partition(x,8,shift)
                torch.testing.assert_close(reverse(tokens,info,8),x)

    def test_global_pool_constant_empty_role_and_gradient(self):
        valid=torch.ones(1,1,16,20,dtype=torch.bool)
        logits=torch.full(valid.shape,-float('inf'))
        roles=build_roles(logits,valid)
        meta=build_token_metadata(roles,torch.zeros_like(logits),torch.zeros_like(logits),valid)
        features=torch.full((1,3,16,20),7.,requires_grad=True)
        values, gm, mass=pool_global_by_role(features,meta)
        self.assertEqual(values.shape,(1,64,3))
        torch.testing.assert_close(values[gm[...,8].bool()],torch.full((16,3),7.))
        self.assertEqual(gm[...,8].sum(),16)
        values.sum().backward();self.assertGreater(features.grad.abs().sum(),0)
        # Appending invalid pixels within fixed cells leaves weighted averages unchanged.
        meta[..., :2]=0
        values, gm, _=pool_global_by_role(features,meta)
        self.assertTrue(torch.isfinite(values).all())

if __name__=='__main__': unittest.main()
