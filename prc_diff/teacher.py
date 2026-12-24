"""Teacher-only trainable modules and regional representation objectives."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import math
from .roi import RoiSet

class PIOCProjectionHead(nn.Module):
    def __init__(self, in_channels=256, roi_size=7, hidden_dim=1024, embedding_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_channels*roi_size*roi_size, hidden_dim),
                                 nn.ReLU(inplace=True), nn.Linear(hidden_dim, embedding_dim))
    def forward(self, roi_features): return F.normalize(self.net(roi_features), dim=-1, eps=1e-8)

def uniformity_loss(sim, rois: RoiSet, t=1.):
    """Average per-image log means of separately balanced negative categories.

    The positive kernel is exp(-t * squared distance) on unit embeddings.
    """
    if t <= 0:
        raise ValueError("uniformity temperature t must be positive")
    zero = sim.sum() * 0
    n = len(sim)
    if not n:
        return zero
    upper = torch.ones_like(sim, dtype=torch.bool).triu(diagonal=1)
    same_image = rois.image_index[:, None] == rois.image_index[None, :]
    fg = rois.is_foreground.bool()
    ff = fg[:, None] & fg[None, :] & (rois.labels[:, None] != rois.labels[None, :])
    fb = fg[:, None] != fg[None, :]
    log_kernel = -2 * float(t) * (1 - sim.clamp(-1, 1))
    per_image = []
    for image_id in torch.unique(rois.image_index):
        pairs = upper & same_image & (rois.image_index[:, None] == image_id)
        category_means = []
        for category in (ff, fb):
            values = log_kernel[pairs & category]
            if values.numel():
                category_means.append(torch.logsumexp(values, dim=0) - math.log(values.numel()))
        if category_means:
            per_image.append(torch.logsumexp(torch.stack(category_means), dim=0)
                             - math.log(len(category_means)))
    return torch.stack(per_image).mean() if per_image else zero


def pioc_loss(embeddings, rois: RoiSet, lambda_class=1., lambda_uniformity=1.,
              lambda_prototype=1., uniformity_t=1., prototypes=None, lambda_object=1.):
    """Object/class alignment, balanced uniformity and prototype alignment."""
    z = F.normalize(embeddings, dim=-1, eps=1e-8)
    sim = z @ z.T; n = len(z)
    # Give each object equal weight within an image, regardless of its
    # number of proposals or views. Class pairs are balanced by image.
    obj_by_image = {}
    cls_by_image = {}
    for i in range(n):
        for j in range(i+1, n):
            if rois.image_index[i] != rois.image_index[j]: continue
            if rois.is_foreground[i] and rois.is_foreground[j]:
                image_id = int(rois.image_index[i])
                if rois.gt_indices[i] == rois.gt_indices[j]:
                    object_id = int(rois.gt_indices[i])
                    obj_by_image.setdefault(image_id, {}).setdefault(object_id, []).append(1-sim[i,j])
                elif rois.labels[i] == rois.labels[j]:
                    cls_by_image.setdefault(image_id, []).append(1-sim[i,j])
    zero = embeddings.sum() * 0
    obj_images = [
        torch.stack([torch.stack(pairs).mean() for pairs in objects.values()]).mean()
        for objects in obj_by_image.values()
    ]
    cls_images = [torch.stack(pairs).mean() for pairs in cls_by_image.values()]
    obj_loss = torch.stack(obj_images).mean() if obj_images else zero
    cls_loss = torch.stack(cls_images).mean() if cls_images else zero
    uni_loss = uniformity_loss(sim, rois, uniformity_t)
    proto_loss = zero
    if prototypes is not None and rois.is_foreground.any():
        valid = rois.is_foreground & prototypes.initialized[rois.labels.clamp_min(0)]
        if valid.any(): proto_loss = (1 - (z[valid] * prototypes.values[rois.labels[valid]]).sum(-1)).mean()
    total = lambda_object*obj_loss + lambda_class*cls_loss + lambda_uniformity*uni_loss + lambda_prototype*proto_loss
    return {"total": total, "object": obj_loss, "class": cls_loss,
            "uniformity": uni_loss, "prototype": proto_loss}
