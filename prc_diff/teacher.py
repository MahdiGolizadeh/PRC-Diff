"""Teacher-only trainable modules and regional representation objectives."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .roi import RoiSet

class PIOCProjectionHead(nn.Module):
    def __init__(self, in_channels=256, roi_size=7, hidden_dim=1024, embedding_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_channels*roi_size*roi_size, hidden_dim),
                                 nn.ReLU(inplace=True), nn.Linear(hidden_dim, embedding_dim))
    def forward(self, roi_features): return F.normalize(self.net(roi_features), dim=-1, eps=1e-8)

def pioc_loss(embeddings, rois: RoiSet, lambda_class=1., lambda_uniformity=1.,
              lambda_prototype=1., uniformity_margin=.2, prototypes=None):
    """Configurable pair loss; equation is underspecified in the method document.

    Object/class alignment use cosine distance. Uniformity uses a configurable
    cosine hinge margin. This is an explicit initial formulation, not a claim
    that the paper finalized these equations.
    """
    z = F.normalize(embeddings, dim=-1, eps=1e-8)
    sim = z @ z.T; n = len(z)
    obj, cls, uni = [], [], []
    for i in range(n):
        for j in range(i+1, n):
            if rois.image_index[i] != rois.image_index[j]: continue
            if rois.is_foreground[i] and rois.is_foreground[j]:
                if rois.gt_indices[i] == rois.gt_indices[j]: obj.append(1-sim[i,j])
                elif rois.labels[i] == rois.labels[j]: cls.append(1-sim[i,j])
                else: uni.append(F.relu(sim[i,j] - uniformity_margin))
            elif rois.is_foreground[i] != rois.is_foreground[j]: uni.append(F.relu(sim[i,j] - uniformity_margin))
    zero = embeddings.sum() * 0
    obj_loss = torch.stack(obj).mean() if obj else zero
    cls_loss = torch.stack(cls).mean() if cls else zero
    uni_loss = torch.stack(uni).mean() if uni else zero
    proto_loss = zero
    if prototypes is not None and rois.is_foreground.any():
        valid = rois.is_foreground & prototypes.initialized[rois.labels.clamp_min(0)]
        if valid.any(): proto_loss = (1 - (z[valid] * prototypes.values[rois.labels[valid]]).sum(-1)).mean()
    total = obj_loss + lambda_class*cls_loss + lambda_uniformity*uni_loss + lambda_prototype*proto_loss
    return {"total": total, "object": obj_loss, "class": cls_loss,
            "uniformity": uni_loss, "prototype": proto_loss}
