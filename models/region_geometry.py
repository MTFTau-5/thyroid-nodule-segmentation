"""Detached geometry from predictions only; padding is never background evidence."""
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F


def conservative_downsample(valid, shape):
    return F.adaptive_avg_pool2d(valid.float(), shape) >= 1 - 1e-6


@torch.no_grad()
def build_roles(coarse_logits, valid_low, radius=2):
    if radius < 0:
        raise ValueError('role radius must be nonnegative')
    p, valid = coarse_logits.float().sigmoid(), valid_low.bool()
    k = 2 * radius + 1
    hi = F.max_pool2d(F.pad(p.masked_fill(~valid, -1), (radius,)*4, value=-1), k, 1)
    lo = -F.max_pool2d(F.pad(-p.masked_fill(~valid, 1), (radius,)*4, value=-1), k, 1)
    roles = torch.cat((lo, p-lo, hi-p, 1-hi), 1).clamp(0, 1) * valid
    return roles / roles.sum(1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def predicted_signed_distance(probability, valid, clip=16):
    if clip <= 0:
        raise ValueError('distance clip must be positive')
    masks = (probability.detach().float().cpu().numpy() >= .5)[:, 0]
    fields = valid.detach().bool().cpu().numpy()[:, 0]
    result, reliable = np.zeros_like(masks, dtype=np.float32), np.zeros_like(masks, dtype=np.float32)
    for i, (mask, field) in enumerate(zip(masks, fields)):
        foreground, background = mask & field, ~mask & field
        if not foreground.any() or not background.any():
            continue
        inside = distance_transform_edt(np.pad(~background, 1, constant_values=True))[1:-1, 1:-1]
        outside = distance_transform_edt(np.pad(~foreground, 1, constant_values=True))[1:-1, 1:-1]
        result[i] = np.clip(np.where(mask, inside, -outside), -clip, clip) / clip * field
        reliable[i] = field
    return (torch.from_numpy(result[:, None]).to(probability.device),
            torch.from_numpy(reliable[:, None]).to(probability.device))
