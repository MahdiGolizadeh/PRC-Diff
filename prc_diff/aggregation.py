"""Trainable four-level diffusion feature aggregation to P2-P5."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class FeatureAggregation(nn.Module):
    """Projects distinct decoder maps to 256 channels and fuses a top-down pyramid."""
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        if len(in_channels) != 4: raise ValueError("exactly four decoder levels are required")
        self.projections = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.smoothing = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in range(4)])
        self.fusion = nn.Parameter(torch.ones(3, 2))
    def forward(self, features):
        values = list(features.values()) if isinstance(features, dict) else list(features)
        if len(values) != 4: raise ValueError("exactly four feature maps are required")
        for index,(value,projection) in enumerate(zip(values,self.projections)):
            if value.ndim!=4 or value.shape[1]!=projection.in_channels:
                raise ValueError(f"decoder level {index} expected BCHW with {projection.in_channels} channels, got {tuple(value.shape)}")
        # Frozen Diffusers taps are half precision on CUDA; trainable MMDet
        # components stay float32 unless the caller explicitly autocasts them.
        xs = [proj(x.to(dtype=proj.weight.dtype)) for proj, x in zip(self.projections, values)]
        # Normalize level order by spatial area (coarse to fine), independent of hook order.
        # P2 is the finest/highest-resolution level and P5 the coarsest.
        xs.sort(key=lambda x: x.shape[-2] * x.shape[-1], reverse=True)
        top = [None] * 4
        top[-1] = xs[-1]
        for i in range(2, -1, -1):
            up = F.interpolate(top[i+1], size=xs[i].shape[-2:], mode="nearest")
            weights = F.softplus(self.fusion[i]); weights = weights / weights.sum()
            top[i] = weights[0] * xs[i] + weights[1] * up
        return {f"P{i+2}": smooth(x) for i, (smooth, x) in enumerate(zip(self.smoothing, top))}
