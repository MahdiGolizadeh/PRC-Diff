"""Trainable four-level diffusion feature aggregation to P2-P5."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class FeatureAggregation(nn.Module):
    """Fuse decoder maps and learn a stride-4 level for ResNet FPN alignment."""
    def __init__(self, in_channels, out_channels=256, bottleneck_channels=512):
        super().__init__()
        if len(in_channels) != 4: raise ValueError("exactly four decoder levels are required")
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, bottleneck_channels, 1),
                          nn.GroupNorm(1, bottleneck_channels), nn.SiLU(),
                          nn.Conv2d(bottleneck_channels, out_channels, 1))
            for c in in_channels])
        self.smoothing = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in range(4)])
        self.fusion = nn.Parameter(torch.ones(3, 2))
        self.upsample = nn.ConvTranspose2d(out_channels, out_channels, 2, stride=2)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(1, out_channels), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(1, out_channels))
        self.downsample = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1) for _ in range(3)])
        self.bottom_up = nn.ModuleList([
            nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, padding=1),
                          nn.GroupNorm(1, out_channels), nn.SiLU()) for _ in range(3)])
    def forward(self, features):
        values = list(features.values()) if isinstance(features, dict) else list(features)
        if len(values) != 4: raise ValueError("exactly four feature maps are required")
        for index,(value,projection) in enumerate(zip(values,self.projections)):
            if value.ndim!=4 or value.shape[1]!=projection[0].in_channels:
                raise ValueError(f"decoder level {index} expected BCHW with {projection[0].in_channels} channels, got {tuple(value.shape)}")
        # Frozen Diffusers taps are half precision on CUDA; trainable MMDet
        # components stay float32 unless the caller explicitly autocasts them.
        xs = [proj(x.to(dtype=proj[0].weight.dtype)) for proj, x in zip(self.projections, values)]
        # Normalize level order by spatial area (coarse to fine), independent of hook order.
        # P2 is the finest/highest-resolution level and P5 the coarsest.
        xs.sort(key=lambda x: x.shape[-2] * x.shape[-1], reverse=True)
        top = [None] * 4
        top[-1] = xs[-1]
        for i in range(2, -1, -1):
            up = F.interpolate(top[i+1], size=xs[i].shape[-2:], mode="nearest")
            weights = F.softplus(self.fusion[i]); weights = weights / weights.sum()
            top[i] = weights[0] * xs[i] + weights[1] * up
        levels = [smooth(x) for smooth, x in zip(self.smoothing, top)]
        fine = self.upsample(levels[0])
        fine = F.relu(fine + self.refine(fine))
        # Return strides 4, 8, 16, 32. The stride-64 map contributes
        # through top-down fusion.
        pyramid = [fine, *levels[:3]]
        # PANet-style bottom-up path before the detector FPN.
        for i in range(3):
            down = self.downsample[i](pyramid[i])
            if down.shape[-2:] != pyramid[i+1].shape[-2:]:
                down = F.interpolate(down, size=pyramid[i+1].shape[-2:], mode="nearest")
            pyramid[i+1] = pyramid[i+1] + self.bottom_up[i](down)
        return dict(zip(("P2", "P3", "P4", "P5"), pyramid))
