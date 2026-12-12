from torch import nn
from torch.nn import functional as F
from .encoder import Encoder, Decoder
from .global_attention import GlobalAttention
from .context_refinement import BoundaryRefinement, RelationV1Refinement
from .edge_global import EdgeGlobalRefinement
from .heads import SegmentationHeads


class ThyroidSegmentation(nn.Module):
    def __init__(self, base=64, global_attention=True, heads=4, depth=1,
                 refinement='context', snake_kernel=9, window=9, radius=2, detach_roles=True,
                 multiscale_context=False, refinement_steps=1, model_version="legacy", relation=None,
                 edge_global=None):
        super().__init__()
        if base < 8 or base % 8:
            raise ValueError('base channels must be a positive multiple of 8')
        if multiscale_context and refinement != 'context':
            raise ValueError('multiscale_context requires context refinement')
        if not isinstance(refinement_steps, int) or isinstance(refinement_steps, bool) or refinement_steps < 1:
            raise ValueError('refinement steps must be a positive integer')
        if model_version not in ('legacy', 'relation_v1', 'edge_global'):
            raise ValueError('unknown model_version')
        if model_version == 'edge_global' and (refinement_steps != 1 or relation is not None or multiscale_context):
            raise ValueError('edge_global uses one final correction and no intermediate refinement')
        if edge_global is not None and model_version != 'edge_global':
            raise ValueError('edge_global options require the edge_global model')
        self.model_version = model_version
        self.uses_refinement_schedule = model_version in ('relation_v1', 'edge_global')
        self.relation_alpha = 1.
        self.encoder = Encoder(base)
        self.global_context = (GlobalAttention(8*base, 4*base, heads, depth)
                               if global_attention else nn.Conv2d(8*base, 4*base, 1))
        self.decoder = Decoder(base)
        if model_version == 'edge_global':
            self.mid_head = nn.Conv2d(2*base, 1, 1)
            self.mid_refine = None
            self.heads = SegmentationHeads(base)
            self.heads.boundary = nn.Identity()
            self.refine = EdgeGlobalRefinement(base, heads=heads, **(edge_global or {}))
            return
        self.refine = (RelationV1Refinement(base, steps=refinement_steps, **(relation or {})) if model_version == 'relation_v1'
                       else BoundaryRefinement(base, refinement, snake_kernel, window, heads,
                                               radius, detach_roles, refinement_steps))
        self.mid_head = nn.Conv2d(2*base, 1, 1) if multiscale_context else None
        self.mid_refine = None
        if multiscale_context:
            if model_version == 'relation_v1':
                # Match the decoder's doubled width at /8; weights are shared
                # across refinement steps, but independent between scales.
                mid_relation = dict(relation or {})
                mid_relation['dim'] = 2 * mid_relation.get('dim', 64)
                mid_relation['ffn_dim'] = 2 * mid_relation.get('ffn_dim', 256)
                self.mid_refine = RelationV1Refinement(2*base, steps=refinement_steps, **mid_relation)
            else:
                self.mid_refine = BoundaryRefinement(2*base, refinement, snake_kernel, window, heads,
                                                    radius, detach_roles, refinement_steps)
        self.heads = SegmentationHeads(base)
        if model_version == "relation_v1":
            self.heads.boundary = nn.Identity()

    def forward(self, image, valid=None, debug=False):
        shape = image.shape[-2:]
        if min(shape) < 32:
            raise ValueError('input sides must be >=32')
        if self.uses_refinement_schedule:
            if valid is None:
                valid = image.new_ones(image.shape)
            if valid.shape != image.shape:
                raise ValueError('valid must have the image shape')
        features = self.encoder(image)
        deep = (self.global_context(features[-1], valid) if self.uses_refinement_schedule
                and isinstance(self.global_context, GlobalAttention) else self.global_context(features[-1]))
        u, intermediate_coarse = self.decoder(deep, features[:-1],
                                               self.mid_refine, self.mid_head, return_coarse=True,
                                               valid=valid if self.uses_refinement_schedule else None,
                                               relation_alpha=self.relation_alpha)
        coarse = self.heads.coarse(u)
        if self.uses_refinement_schedule:
            info = {}
            if self.relation_alpha == 0:
                segmentation = self.heads.segmentation(u)
                boundary = coarse * 0
            elif self.model_version == 'edge_global':
                correction, boundary = self.refine(features[0], u, deep, valid, self.relation_alpha)
                segmentation = self.heads.segmentation(u) + correction
            else:
                from .region_geometry import conservative_downsample
                valid_low = conservative_downsample(valid, u.shape[-2:])
                refined, boundary, info = self.refine(u, coarse, valid_low, self.relation_alpha, debug)
                segmentation = self.heads.segmentation(refined)
            resize = lambda t: F.interpolate(t, shape, mode='bilinear', align_corners=False)
            output = dict(segmentation=resize(segmentation), boundary=resize(boundary),
                          coarse=resize(coarse), attributes={},
                          intermediate_coarse=resize(intermediate_coarse) if intermediate_coarse is not None else None)
            if debug:
                output['debug'] = info
            return output
        refined, boundary = self.refine(u, coarse)
        resize = lambda t: F.interpolate(t, shape, mode='bilinear', align_corners=False)
        output = {'segmentation': resize(self.heads.segmentation(refined)),
                  'coarse': resize(coarse), 'boundary': resize(self.heads.boundary(boundary))}
        if intermediate_coarse is not None:
            output['intermediate_coarse'] = resize(intermediate_coarse)
        return output
