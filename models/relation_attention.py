"""Chunked non-cyclic window cross attention with 64 global summaries."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .region_tokens import partition, reverse


class RegionCrossAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=4, ffn_dim=256, window_size=8, shift=0,
                 window_chunk_size=64, checkpoint_attention=True, relative_bias_hidden=32,
                 use_roles=True, use_distance=True):
        super().__init__()
        if dim % heads or window_size < 1 or not 0 <= shift < window_size or window_chunk_size < 1:
            raise ValueError('invalid relation attention dimensions/window/chunk')
        self.capture_attention = False
        self.sampled_attention = None
        self.dim, self.heads, self.window, self.shift = dim, heads, window_size, shift
        self.chunk, self.checkpoint_attention = window_chunk_size, checkpoint_attention
        self.use_roles, self.use_distance = use_roles, use_distance
        self.role = nn.Linear(4, dim, bias=False)
        self.position = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.distance = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.qnorm, self.knorm, self.vnorm, self.fnorm = [nn.LayerNorm(dim) for _ in range(4)]
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]
        self.relative_bias = nn.Sequential(nn.Linear(7, relative_bias_hidden), nn.SiLU(), nn.Linear(relative_bias_hidden, heads))
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))

    def embedding(self, meta):
        return (self.position(meta[..., :2]) + self.role(meta[..., 2:6]) * self.use_roles
                + self.distance(meta[..., 6:8]) * self.use_distance)

    def attend(self, query, context, qm, km, global_flag):
        n, nq, _ = query.shape
        nk, hd = context.shape[1], self.dim // self.heads
        valid_q, valid_k = qm[..., 8].bool(), km[..., 8].bool()
        # Do not allow arbitrary invalid values into projections (including NaN).
        query = query.masked_fill(~valid_q[..., None], 0)
        context = context.masked_fill(~valid_k[..., None], 0)
        qm = qm.masked_fill(~valid_q[..., None], 0)
        km = km.masked_fill(~valid_k[..., None], 0)
        q = self.q(self.qnorm(query + self.embedding(qm))).reshape(n, nq, self.heads, hd).transpose(1, 2)
        k = self.k(self.knorm(context + self.embedding(km))).reshape(n, nk, self.heads, hd).transpose(1, 2)
        v = self.v(self.vnorm(context)).reshape(n, nk, self.heads, hd).transpose(1, 2)
        bias = self.relative_position_bias(qm, km, global_flag)
        empty = ~valid_k.any(-1)
        safe = valid_k.clone()
        safe[:, 0] |= empty
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-1, -2) / hd**.5 + bias.float()
            attention = scores.masked_fill(~safe[:, None, None, :], -torch.inf).softmax(-1)
            if self.capture_attention:
                self.sampled_attention = attention[:1, :, :4].detach()
                self.capture_attention = False
            update = (attention @ v.float()).transpose(1, 2).reshape(n, nq, self.dim)
        update = self.out(update.to(query.dtype)).masked_fill(empty[:, None, None], 0)
        result = query + update
        result = result + self.ffn(self.fnorm(result))
        return result.masked_fill(~valid_q[..., None] | empty[:, None, None], 0)

    def relative_position_bias(self, qm, km, global_flag):
        # The seven inputs are [xq-xk, yq-yk, dq, dk, vq, vk, global].
        # Factor the FIRST linear layer into query-only and key-only terms.
        # The nonlinear MLP is unchanged; parameters and their checkpoint keys
        # stay identical. This avoids a [windows,Q,K,7] input and repeats the
        # 7->hidden projection per token instead of per pair.
        first, activation, last = self.relative_bias
        qmeta = torch.cat((qm[..., :2], qm[..., 6:8] * self.use_distance), -1)
        kmeta = torch.cat((km[..., :2], km[..., 6:8] * self.use_distance,
                           global_flag[:, 0].expand(km.shape[0], -1, -1)), -1)
        qw = first.weight[:, [0, 1, 2, 4]]
        kw = torch.cat((-first.weight[:, :2], first.weight[:, 3:4], first.weight[:, 5:7]), 1)
        qterm = F.linear(qmeta, qw, first.bias)
        kterm = F.linear(kmeta, kw)
        hidden = qterm[:, :, None, :] + kterm[:, None, :, :]
        return last(activation(hidden)).permute(0, 3, 1, 2)

    def attend_group(self, query, local, meta, globals_, global_meta, batch_ids):
        # Build repeated global K/V inside the checkpoint, not in its saved inputs.
        # Each checkpoint holds views of shared active tensors and global summaries.
        keys = torch.cat((local, globals_.index_select(0, batch_ids)), 1)
        km = torch.cat((meta, global_meta.index_select(0, batch_ids)), 1)
        flag = meta.new_zeros(1, 1, keys.shape[1], 1)
        flag[:, :, local.shape[1]:] = 1
        return self.attend(query, keys, meta, km, flag)

    def forward(self, query, context, meta, global_context, debug=False):
        self.capture_attention = debug
        self.sampled_attention = None
        qw, info = partition(query, self.window, self.shift)
        cw, _ = partition(context, self.window, self.shift)
        mw, _ = partition(meta, self.window, self.shift)
        globals_, gm = global_context
        b, nw, nt, d = qw.shape
        qflat, cflat, mflat = qw.flatten(0, 1), cw.flatten(0, 1), mw.flatten(0, 1)
        indices = torch.nonzero(mflat[..., 8].bool().any(-1)).flatten()
        if not len(indices):
            # Preserve a finite zero derivative without evaluating NaN/Inf * 0.
            output = qflat.masked_fill(torch.ones_like(qflat, dtype=torch.bool), 0)
            return reverse(output.reshape(b, nw, nt, d), info, self.window)

        all_active = len(indices) == len(qflat)
        # A separate gather/slice per group would allocate full-image gradients
        # repeatedly. Gather once and use one split node per differentiable input.
        active_q = qflat if all_active else qflat.index_select(0, indices)
        active_c = cflat if all_active else cflat.index_select(0, indices)
        active_m = mflat if all_active else mflat.index_select(0, indices)
        groups = zip(active_q.split(self.chunk), active_c.split(self.chunk),
                     active_m.split(self.chunk), (indices // nw).split(self.chunk))
        results = []
        for q, c, m, batch_ids in groups:
            args = (q, c, m, globals_, gm, batch_ids)
            if self.checkpoint_attention and self.training and torch.is_grad_enabled():
                # Attention/FFN contain no dropout or other random operations.
                result = checkpoint(self.attend_group, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                result = self.attend_group(*args)
            results.append(result)
        active_output = torch.cat(results, 0)
        # One scatter instead of copying the complete feature map for every group.
        output = active_output if all_active else torch.zeros_like(qflat).index_copy(0, indices, active_output)
        return reverse(output.reshape(b, nw, nt, d), info, self.window)
