"""One bounded correction from local contours and pooled global features."""
import torch
from torch import nn
from torch.nn import functional as F

from .encoder import ConvBlock
from .region_geometry import conservative_downsample


class EdgeGlobalRefinement(nn.Module):
    """Read bottleneck context at /8 and refine the logits once at /4."""

    def __init__(self, base, heads=4, dim=32, grid=4, use_context=True):
        super().__init__()
        if heads < 1 or dim < 1 or dim % heads or grid < 1:
            raise ValueError('invalid attention dimensions or pooling grid')
        self.grid = grid
        self.local = ConvBlock(2 * base, dim)
        self.boundary = nn.Conv2d(dim, 1, 1)
        self.detail = nn.Conv2d(dim, 1, 1)
        self.use_context = use_context
        if use_context:
            self.query = nn.Conv2d(dim, dim, 1)
            self.key_value = nn.Conv2d(4 * base, 2 * dim, 1, bias=False)
            self.semantic = nn.Conv2d(dim, 1, 1, bias=False)
            self.heads = heads

    def read_context(self, local, deep, valid):
        # Average only valid bottleneck locations in each spatial bin.
        field = conservative_downsample(valid, deep.shape[-2:])
        mass = F.adaptive_avg_pool2d(field.float(), self.grid)
        pooled = F.adaptive_avg_pool2d(deep.masked_fill(~field, 0).float(), self.grid)
        tokens = pooled / mass.clamp_min(1e-6)
        key, value = self.key_value(tokens.to(deep.dtype)).chunk(2, dim=1)
        # For an empty canvas allow one zero key/value, keeping softmax finite.
        allowed = (mass > 0).flatten(2)
        allowed[..., 0] |= ~allowed.any(-1)
        query = self.query(F.avg_pool2d(local, 2, ceil_mode=True))

        def split_heads(feature):
            batch, channels, _, _ = feature.shape
            return feature.reshape(batch, self.heads, channels // self.heads, -1).transpose(2, 3)

        context = F.scaled_dot_product_attention(
            split_heads(query), split_heads(key), split_heads(value),
            attn_mask=allowed.unsqueeze(1))
        context = context.transpose(2, 3).reshape_as(query)
        return F.interpolate(context, size=local.shape[-2:], mode='bilinear', align_corners=False)

    def forward(self, shallow, decoder, deep, valid, alpha):
        field = conservative_downsample(valid, decoder.shape[-2:])
        features = torch.cat((shallow, decoder), dim=1).masked_fill(~field, 0)
        local = self.local(features).masked_fill(~field, 0)
        fused = local
        semantic = 0.
        if self.use_context:
            context = self.read_context(local, deep, valid)
            fused = local + context
            semantic = self.semantic(context)
        boundary = self.boundary(fused)
        # Global evidence can revise interiors even when the edge score is low.
        correction = alpha * torch.tanh(semantic + boundary.sigmoid() * self.detail(local))
        return correction.masked_fill(~field, 0), boundary.masked_fill(~field, 0)
