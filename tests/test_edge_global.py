import unittest

import torch

from models import ThyroidSegmentation
from models.edge_global import EdgeGlobalRefinement


class EdgeGlobalTests(unittest.TestCase):
    def test_coarse_heads_cannot_steer_the_correction(self):
        model = ThyroidSegmentation(base=8, model_version='edge_global')
        image = torch.rand(1, 1, 65, 97)
        valid = torch.ones_like(image)
        valid[..., :8, :] = 0
        model.relation_alpha = 0.
        with torch.no_grad():
            baseline = model(image, valid)['segmentation']
        model.relation_alpha = .4
        output = model(image, valid)
        delta = output['segmentation'] - baseline
        self.assertLessEqual(delta.abs().max().item(), .400001)
        self.assertGreater(delta.abs().max().item(), 0.)
        output['segmentation'].square().mean().backward()
        self.assertIsNone(model.mid_head.weight.grad)
        self.assertIsNone(model.heads.coarse.weight.grad)
        for layer in (model.refine.boundary, model.refine.detail, model.refine.query,
                      model.refine.key_value, model.refine.semantic):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)

    def test_invalid_keys_and_empty_field(self):
        module = EdgeGlobalRefinement(base=8, grid=2)
        valid = torch.ones(2, 1, 128, 128)
        valid[0, :, :64] = 0
        valid[1] = 0
        shallow = torch.randn(2, 8, 32, 32)
        decoder = torch.randn_like(shallow)
        deep = torch.randn(2, 32, 4, 4)
        delta, edge = module(shallow, decoder, deep, valid, 1.)
        deep[0, :, :2] = float('nan')
        deep[1] = float('nan')
        masked = module(shallow, decoder, deep, valid, 1.)
        for actual, expected in zip(masked, (delta, edge)):
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual[1].count_nonzero(), 0)
            self.assertEqual(actual[0, :, :16].count_nonzero(), 0)
