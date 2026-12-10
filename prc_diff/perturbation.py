"""Saliency, object-aware masks, residual injection and strength curriculum."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

def spectral_residual_saliency(image: torch.Tensor) -> torch.Tensor:
    """Return single-channel spectral-residual saliency, shape [H,W]."""
    x = image.float()
    if x.ndim == 3 and x.shape[0] in (1, 3, 4): x = x[:3].mean(0)
    elif x.ndim == 3: x = x.mean(-1)
    if x.ndim != 2: raise ValueError("image must be HxW, CxHxW, or HxWxC")
    spectrum = torch.fft.fft2(x)
    log_amp = torch.log(torch.abs(spectrum).clamp_min(1e-8))
    avg = F.avg_pool2d(log_amp[None, None], 3, 1, 1)[0, 0]
    residual = log_amp - avg
    sal = torch.abs(torch.fft.ifft2(torch.exp(residual + 1j * torch.angle(spectrum)))) ** 2
    return F.avg_pool2d(sal.real[None, None], 3, 1, 1)[0, 0]

def percentile_normalize(saliency: torch.Tensor, p5: float | None = None, p95: float | None = None, eps=1e-6):
    s = saliency.float()
    lo = torch.quantile(s, .05) if p5 is None else torch.as_tensor(p5, device=s.device, dtype=s.dtype)
    hi = torch.quantile(s, .95) if p95 is None else torch.as_tensor(p95, device=s.device, dtype=s.dtype)
    if (hi - lo).abs() < eps: return torch.zeros_like(s)
    return ((s - lo) / (hi - lo)).clamp(0, 1)

@torch.no_grad()
def estimate_saliency_percentiles(images, sample_limit=1_000_000, seed=0):
    """Estimate global SIM10K training-set p5/p95 with bounded deterministic sampling."""
    generator=torch.Generator().manual_seed(seed); samples=[]; collected=0
    for image in images:
        sal=spectral_residual_saliency(image).flatten().float().cpu()
        remaining=sample_limit-collected
        if remaining<=0: break
        if sal.numel()>remaining:
            idx=torch.randperm(sal.numel(),generator=generator)[:remaining]
            sal=sal[idx]
        samples.append(sal); collected+=sal.numel()
    if not samples: raise ValueError("cannot estimate saliency percentiles from an empty dataset")
    values=torch.cat(samples)
    return float(torch.quantile(values,.05)),float(torch.quantile(values,.95))

def object_aware_mask(saliency: torch.Tensor, boxes: torch.Tensor, p5=None, p95=None,
                      min_value=.3, max_value=1.):
    s = percentile_normalize(saliency, p5, p95)
    if not 0 <= min_value <= max_value <= 1: raise ValueError("mask bounds must be within [0,1]")
    h, w = s.shape
    mask = torch.ones_like(s)
    for box in boxes:
        x1, y1, x2, y2 = box.round().long().tolist()
        x1, x2 = max(0, x1), min(w, x2); y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            # Low saliency is protected (low residual multiplier); combine overlaps by minimum.
            local = min_value + s[y1:y2, x1:x2] * (max_value - min_value)
            mask[y1:y2, x1:x2] = torch.minimum(mask[y1:y2, x1:x2], local)
    return mask

def resize_mask(mask: torch.Tensor, sizes):
    return {key: F.interpolate(mask[None, None].float(), size=tuple(size), mode="area") for key, size in sizes.items()}

def inject_prompt_residual(neutral, prompted, mask, strength: float):
    if neutral.keys() != prompted.keys(): raise ValueError("neutral and prompted feature keys differ")
    out = {}
    for key, base in neutral.items():
        other = prompted[key]
        if base.shape != other.shape: raise ValueError(f"feature shape mismatch at {key}")
        m = mask[key] if isinstance(mask, dict) else mask
        out[key] = base + float(strength) * m.to(base) * (other - base)
    return out

class InjectionStrengthScheduler:
    def __init__(self, warmup_epochs=1, start=.1, maximum=.5, ramp_epochs=10):
        self.warmup_epochs, self.start, self.maximum, self.ramp_epochs = warmup_epochs, start, maximum, max(1, ramp_epochs)
    def __call__(self, epoch):
        if epoch < self.warmup_epochs: return self.start
        q = min(1., (epoch - self.warmup_epochs + 1) / self.ramp_epochs)
        return self.start + q * (self.maximum - self.start)
