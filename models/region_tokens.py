"""Spatial metadata: xy(2), roles(4), distance(1), reliability(1), valid(1)."""
import torch
from torch.nn import functional as F


def build_token_metadata(roles, distance, distance_valid, valid):
    b, _, h, w = roles.shape
    y, x = torch.meshgrid((torch.arange(h, device=roles.device)+.5)*2/h-1,
                          (torch.arange(w, device=roles.device)+.5)*2/w-1, indexing='ij')
    xy = torch.stack((x, y))[None].expand(b, -1, -1, -1)
    return torch.cat((xy, roles, distance, distance_valid, valid.float()), 1)


def partition(x, window=8, shift=0):
    b, c, h, w = x.shape
    bottom, right = (-(h+shift)) % window, (-(w+shift)) % window
    padded = F.pad(x, (shift, right, shift, bottom))
    ph, pw = padded.shape[-2:]
    tokens = padded.reshape(b, c, ph//window, window, pw//window, window)
    tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(b, -1, window*window, c)
    return tokens, (h, w, ph, pw, shift)


def reverse(tokens, info, window=8):
    h, w, ph, pw, shift = info
    b, _, _, c = tokens.shape
    x = tokens.reshape(b, ph//window, pw//window, window, window, c)
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, c, ph, pw)
    return x[:, :, shift:shift+h, shift:shift+w]


def pool_global_by_role(features, meta, grid=(4, 4), min_mass=1., use_roles=True):
    """Disjoint integer cells, retaining differentiable image content."""
    b, c, h, w = features.shape
    values, metadata, masses = [], [], []
    gh, gw = grid if use_roles else (8, 8)
    for iy in range(gh):
        for ix in range(gw):
            ys, xs = slice(iy*h//gh, (iy+1)*h//gh), slice(ix*w//gw, (ix+1)*w//gw)
            f, m = features[:, :, ys, xs].flatten(2), meta[:, :, ys, xs].flatten(2)
            weights = m[:, 2:6] if use_roles else m[:, 8:9]
            weights = weights * m[:, 8:9]
            mass = weights.sum(-1)
            pooled = torch.einsum('bkn,bcn->bkc', weights.to(f.dtype), f) / mass.clamp_min(1e-6)[..., None]
            coords = torch.einsum('bkn,bcn->bkc', weights, m) / mass.clamp_min(1e-6)[..., None]
            roles = torch.eye(4, device=f.device)[None].expand(b, -1, -1) if use_roles else coords.new_zeros(b, 1, 4)
            coords = torch.cat((coords[..., :2], roles, coords[..., 6:8], (mass >= min_mass)[..., None]), -1)
            values.append(pooled); metadata.append(coords); masses.append(mass)
    return torch.cat(values, 1), torch.cat(metadata, 1), torch.cat(masses, 1)
