import torch
from torch import nn
from torch.nn import functional as F


def boundary_target(mask, radius=2, valid=None):
    k = 2*radius+1
    if valid is None:
        valid = torch.ones_like(mask, dtype=torch.bool)
    valid = valid.bool()
    dilated = F.max_pool2d(F.pad(mask.masked_fill(~valid, -1), (radius,)*4, value=-1), k, 1)
    eroded = -F.max_pool2d(F.pad(-mask.masked_fill(~valid, 1), (radius,)*4, value=-1), k, 1)
    return (dilated-eroded).clamp(0, 1) * valid


def erode_valid(valid, radius):
    return -F.max_pool2d(F.pad(-valid.float(), (radius,)*4, value=0), 2*radius+1, 1)


def dice_bce(logits, target, valid, balance=False):
    logits, target, valid = logits.float(), target.float(), valid.float()
    dims = (1, 2, 3)
    counts = valid.sum(dims)
    active = counts > 0
    if not active.any():
        return logits.sum() * 0
    weight = None
    if balance:
        positives = (target*valid).sum().detach()
        negatives = ((1-target)*valid).sum().detach()
        weight = torch.where(positives > 0, (negatives/positives.clamp_min(1)).clamp(1, 20), 1.)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none', pos_weight=weight)
    bce = ((bce*valid).sum(dims)/counts.clamp_min(1))[active].mean()
    p, y = logits.sigmoid()*valid, target*valid
    dice_loss = 1 - (2*(p*y).sum(dims)+1e-6)/(p.sum(dims)+y.sum(dims)+1e-6)
    dice_active = active & (y.sum(dims)>0) if balance else active
    dice = dice_loss[dice_active].mean() if dice_active.any() else logits.sum()*0
    return bce + dice


class SegmentationLoss(nn.Module):
    def __init__(self, coarse_weight=.4, boundary_weight=.2, boundary_radius=2):
        super().__init__()
        self.coarse_weight, self.boundary_weight = coarse_weight, boundary_weight
        self.boundary_radius = boundary_radius
        self.boundary_scale = 1.

    def forward(self, output, target, valid):
        seg = dice_bce(output['segmentation'], target, valid)
        coarse = dice_bce(output['coarse'], target, valid)
        if output.get('intermediate_coarse') is not None:
            coarse = (coarse + dice_bce(output['intermediate_coarse'], target, valid)) / 2
        edge = boundary_target(target, self.boundary_radius, valid)
        edge_valid = erode_valid(valid, self.boundary_radius)
        boundary = dice_bce(output['boundary'], edge, edge_valid, balance=True) if self.boundary_scale else seg*0
        total = seg+self.coarse_weight*coarse+self.boundary_weight*self.boundary_scale*boundary
        return total, {'segmentation':seg.detach(), 'coarse':coarse.detach(), 'boundary':boundary.detach()}
