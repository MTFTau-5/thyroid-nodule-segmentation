"""Frozen pre-optimization implementation, for numerical/performance regression only."""
"""Chunked non-cyclic window cross attention with 64 global summaries."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from models.region_tokens import partition, reverse


class ReferenceRegionCrossAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=4, ffn_dim=256, window_size=8, shift=0,
                 window_chunk_size=4, checkpoint_attention=True, relative_bias_hidden=32,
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
        dx = qm[:, :, None, :2] - km[:, None, :, :2]
        qd = qm[:, :, None, 6:8].expand(-1, -1, nk, -1) * self.use_distance
        kd = km[:, None, :, 6:8].expand(-1, nq, -1, -1) * self.use_distance
        relative = torch.cat((dx, qd[..., :1], kd[..., :1], qd[..., 1:], kd[..., 1:],
                              global_flag.expand(n, nq, nk, 1)), -1)
        bias = self.relative_bias(relative).permute(0, 3, 1, 2)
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
        output = torch.zeros_like(qflat)
        for start in range(0, len(indices), self.chunk):
            ids = indices[start:start+self.chunk]
            bi = ids // nw
            keys = torch.cat((cflat[ids], globals_[bi]), 1)
            km = torch.cat((mflat[ids], gm[bi]), 1)
            flag = meta.new_zeros(1, 1, keys.shape[1], 1)
            flag[:, :, nt:] = 1
            args = (qflat[ids], keys, mflat[ids], km, flag)
            if self.checkpoint_attention and self.training and torch.is_grad_enabled():
                result = checkpoint(self.attend, *args, use_reentrant=False)
            else:
                result = self.attend(*args)
            output = output.index_copy(0, ids, result)
        # Empty fields have a finite zero update, with a zero derivative to inputs.
        output = output + qflat.masked_fill(torch.ones_like(qflat, dtype=torch.bool), 0) * 0
        return reverse(output.reshape(b, nw, nt, d), info, self.window)
