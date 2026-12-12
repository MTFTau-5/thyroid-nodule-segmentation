import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .encoder import ConvBlock
from .dsconv import DSConv


def roles(probability, radius=2):
    """Overlapping soft geometric roles, not anatomical tissue categories."""
    k = 2*radius + 1
    outer = F.max_pool2d(probability, k, 1, radius)
    inner = -F.max_pool2d(-probability, k, 1, radius)
    return torch.cat([inner, outer-inner, outer-probability], 1).clamp(0, 1)


class LocalCrossAttention(nn.Module):
    """Non-overlapping local windows, padded keys masked; no H*W global attention.

    A query reads the surrounding tissue in its shared window (not a sliding
    window centred separately on every pixel). Window size is at feature scale.
    """
    def __init__(self, channels, heads=4, window=9):
        super().__init__()
        if channels % heads or window < 1:
            raise ValueError('invalid local attention heads/window')
        self.heads, self.window = heads, window
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.role_embed = nn.Conv2d(3, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.relative_bias = nn.Parameter(torch.zeros(heads, (2*window-1)**2))
        yy, xx = torch.meshgrid(torch.arange(window), torch.arange(window), indexing='ij')
        positions = torch.stack([yy.flatten(), xx.flatten()], -1)
        relative = positions[:, None] - positions[None, :] + window-1
        self.register_buffer('relative_index', relative[..., 0]*(2*window-1)+relative[..., 1], persistent=False)

    def partition(self, x):
        b, c, h, w = x.shape
        s = self.window
        return x.reshape(b, c, h//s, s, w//s, s).permute(0, 2, 4, 3, 5, 1).reshape(-1, s*s, c)

    def forward(self, boundary, tissue, role):
        b, c, h, w = tissue.shape
        s = self.window
        ph, pw = (-h) % s, (-w) % s
        def split(x):
            return self.partition(F.pad(x, (0, pw, 0, ph))).reshape(-1, s*s, self.heads, c//self.heads).transpose(1, 2)
        q = split(self.q(boundary))
        k = split(self.k(tissue) + self.role_embed(role))
        v = split(self.v(tissue))
        valid = self.partition(F.pad(tissue.new_ones(b, 1, h, w), (0, pw, 0, ph))).squeeze(-1)
        bias = self.relative_bias[:, self.relative_index].unsqueeze(0).expand(q.shape[0], -1, -1, -1)
        bias = bias.masked_fill(~valid[:, None, None, :].bool(), float('-inf'))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        out = out.transpose(1, 2).reshape(-1, s*s, c)
        out = out.reshape(b, (h+ph)//s, (w+pw)//s, s, s, c).permute(0, 5, 1, 3, 2, 4)
        out = out.reshape(b, c, h+ph, w+pw)[:, :, :h, :w]
        return boundary + self.proj(out)


class BoundaryRefinement(nn.Module):
    def __init__(self, channels, mode='context', kernel=9, window=9, heads=4,
                 radius=2, detach_roles=True, steps=1):
        super().__init__()
        if mode not in ('none', 'cnn', 'snake', 'context'):
            raise ValueError('refinement must be none/cnn/snake/context')
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError('refinement steps must be a positive integer')
        self.mode, self.radius, self.detach_roles = mode, radius, detach_roles
        self.steps = steps if mode in ('snake', 'context') else 1
        if mode == 'none':
            return
        self.regular = ConvBlock(channels, channels)
        if mode == 'cnn':
            self.x = ConvBlock(channels, channels)
            self.y = ConvBlock(channels, channels)
        else:
            self.x = DSConv(channels, channels, kernel, 'x')
            self.y = DSConv(channels, channels, kernel, 'y')
        self.fuse = nn.Conv2d(3*channels, channels, 1)
        if mode == 'context':
            self.context = LocalCrossAttention(channels, heads, window)
        self.gate = nn.Conv2d(2*channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x, coarse):
        if self.mode == 'none':
            return x, x
        for _ in range(self.steps):
            x, boundary = self.refine_once(x, coarse)
        return x, boundary

    def refine_once(self, x, coarse):
        boundary = self.fuse(torch.cat([self.regular(x), self.x(x), self.y(x)], 1))
        if self.mode == 'context':
            p = coarse.sigmoid()
            if self.detach_roles:
                p = p.detach()
            boundary = self.context(boundary, x, roles(p, self.radius))
        gate = self.gate(torch.cat([x, boundary], 1)).sigmoid()
        return x + gate*self.proj(boundary), boundary


class RelationV1Refinement(nn.Module):
    """Relation refinement at one scale; repeated steps share module weights."""
    def __init__(self, channels, dim=64, heads=4, ffn_dim=256, window_size=8,
                 shifts=(0, 4), global_grid=(4, 4), role_radius=2, distance_clip=16,
                 global_min_mass=1., gate_bias=-2., snake_enabled=True, kernel_size=9,
                 offset_step_scale=1., enabled=True, use_roles=True, use_distance=True,
                 use_global=True, steps=1, checkpoint_refinement=False, **attention_options):
        super().__init__()
        from .relation_attention import RegionCrossAttentionBlock
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError('refinement steps must be a positive integer')
        self.steps, self.checkpoint_refinement = steps, checkpoint_refinement
        self.radius, self.distance_clip = role_radius, distance_clip
        self.grid, self.min_mass = global_grid, global_min_mass
        self.enabled, self.use_roles, self.use_distance, self.use_global = enabled, use_roles, use_distance, use_global
        self.region_conv = ConvBlock(channels, channels)
        self.ds_x = DSConv(channels, channels, kernel_size, 'x', offset_step_scale) if snake_enabled else ConvBlock(channels, channels)
        self.ds_y = DSConv(channels, channels, kernel_size, 'y', offset_step_scale) if snake_enabled else ConvBlock(channels, channels)
        self.boundary_proj = nn.Conv2d(channels*3, dim, 1)
        self.context_proj = nn.Conv2d(channels, dim, 1)
        self.layers = nn.ModuleList([RegionCrossAttentionBlock(dim, heads, ffn_dim, window_size, shift,
            use_roles=use_roles, use_distance=use_distance, **attention_options) for shift in shifts] if enabled else [])
        self.spatial_mix = ConvBlock(dim, dim) if not enabled else None
        self.proj = nn.Conv2d(dim, channels, 1)
        self.gate = nn.Conv2d(channels*2, channels, 1)
        nn.init.constant_(self.gate.bias, gate_bias)
        self.edge_head = nn.Conv2d(dim, 1, 1)

    def forward(self, u, coarse, valid, alpha=1., debug=False):
        from .region_geometry import build_roles, predicted_signed_distance
        from .region_tokens import build_token_metadata
        roles = build_roles(coarse, valid, self.radius)
        distance, dv = predicted_signed_distance(coarse.detach().sigmoid(), valid, self.distance_clip)
        meta = build_token_metadata(roles, distance, dv, valid)
        # Coarse geometry stays fixed within one scale, as in legacy refinement.
        # Feature extraction and the residual update consume the previous step.
        for step in range(self.steps):
            capture = debug and step == self.steps - 1
            args = (u, valid, roles, distance, dv, meta, alpha, capture)
            if self.checkpoint_refinement and self.training and torch.is_grad_enabled():
                u, boundary, info = checkpoint(self.refine_once, *args, use_reentrant=False,
                                               preserve_rng_state=False)
            else:
                u, boundary, info = self.refine_once(*args)
        return u, boundary, info

    def refine_once(self, u, valid, roles, distance, dv, meta, alpha, debug):
        from .region_tokens import pool_global_by_role
        region = self.region_conv(u)
        boundary = self.boundary_proj(torch.cat((region, self.ds_x(u), self.ds_y(u)), 1)) * valid
        context = self.context_proj(region)
        global_values, global_meta, mass = pool_global_by_role(context, meta, self.grid, self.min_mass, self.use_roles)
        if not self.use_global:
            global_values, global_meta = global_values[:, :0], global_meta[:, :0]
        if self.enabled:
            for layer in self.layers:
                boundary = layer(boundary, context, meta, (global_values, global_meta), debug=debug)
        else:
            boundary = self.spatial_mix(boundary) * valid
        z = self.proj(boundary) * valid
        gate = self.gate(torch.cat((u, z), 1)).sigmoid()
        info = {}
        if debug:
            info = dict(roles=roles, distance=distance, distance_valid=dv, valid_low=valid,
                        gate=gate, global_mass=mass, global_valid=global_meta[..., 8])
            for i,layer in enumerate(self.layers):
                if layer.sampled_attention is not None:
                    info[f'attention_layer_{i}'] = layer.sampled_attention
            if isinstance(self.ds_x, DSConv):
                info['offset_x'] = self.ds_x.cumulative_offsets(u)
                info['offset_y'] = self.ds_y.cumulative_offsets(u)
        return u + alpha * gate * z, self.edge_head(boundary), info
