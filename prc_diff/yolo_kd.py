"""Single-stage distillation components. Ultralytics is imported only by the runner."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .roi import RoiSet, box_iou
from .mmdet_adapter import pack_rois
from .losses import spatial_correlation_loss


class YoloAdapter(nn.Module):
    def __init__(self, channels, embedding_dim=128):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("Expected YOLO P3, P4, P5 channels")
        self.channels = tuple(channels)
        self.projections = nn.ModuleList(nn.Conv2d(c, 256, 1) for c in channels)
        self.p2 = nn.Conv2d(256, 256, 3, padding=1)
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(256*7*7, 1024),
                                        nn.ReLU(), nn.Linear(1024, embedding_dim))

    def forward(self, features, rois, image_shapes):
        if len(features) != 3:
            raise ValueError("Expected three YOLO neck features")
        for i, (x, channels) in enumerate(zip(features, self.channels)):
            if x.ndim != 4 or x.shape[1] != channels:
                raise ValueError(f"YOLO P{i+3}: expected BCHW with C={channels}, got {tuple(x.shape)}")
        p = [layer(x) for layer, x in zip(self.projections, features)]
        p.insert(0, self.p2(F.interpolate(p[0], scale_factor=2, mode="nearest")))
        validate_pyramid(p, image_shapes, "student")
        roi = aligned_roi_features(p, rois)
        return p, roi, F.normalize(self.projection(roi).float(), dim=-1)


STRIDES = (4, 8, 16, 32)


def validate_pyramid(pyramid, image_shapes, name):
    """Require the same padded canvas and P2–P5 strides as the teacher."""
    if len(pyramid) != 4 or not image_shapes:
        raise ValueError(f"{name}: expected four pyramid levels and a nonempty batch")
    h, w = image_shapes[0]
    if any(tuple(s) != (h, w) for s in image_shapes) or h % 32 or w % 32:
        raise ValueError("Pyramid validation requires a common canvas divisible by 32")
    for level, (x, stride) in enumerate(zip(pyramid, STRIDES), 2):
        expected = (len(image_shapes), 256, h // stride, w // stride)
        if tuple(x.shape) != expected:
            raise ValueError(f"{name} P{level}: expected {expected}, got {tuple(x.shape)}")


def aligned_roi_features(pyramid, rois):
    """Match MMDet SingleRoIExtractor's strides, finest_scale=56 and RoIAlign."""
    if rois.ndim != 2 or rois.shape[1] != 5:
        raise ValueError("RoIs must have shape [R, 5] in image-index, xyxy format")
    if not len(rois):
        return pyramid[0].new_empty((0, 256, 7, 7))
    wh = (rois[:, 3:5] - rois[:, 1:3]).clamp_min(0)
    levels = torch.floor(torch.log2(wh.prod(1).sqrt() / 56 + 1e-6)).long().clamp(0, 3)
    result = pyramid[0].float().new_zeros((len(rois), 256, 7, 7))
    for level, (feature, stride) in enumerate(zip(pyramid, STRIDES)):
        idx = torch.where(levels == level)[0]
        if len(idx):
            # Keep fractional box coordinates in float32 even during AMP.
            with torch.autocast(device_type=feature.device.type, enabled=False):
                pooled = roi_align(feature.float(), rois[idx].float(), output_size=7,
                                   spatial_scale=1. / stride, sampling_ratio=0, aligned=True)
            result = result.index_copy(0, idx, pooled)
    return result


def shared_regions(proposals, boxes, labels, k=3, fg=.5, bg=.05):
    """Keep top scored RPN proposals plus every GT, excluding ambiguous proposals."""
    sets = []
    for i, (p, b, y) in enumerate(zip(proposals, boxes, labels)):
        xy = p.bboxes.detach()
        scores = getattr(p, "scores", None)
        if scores is not None:
            xy = xy[scores.argsort(descending=True)]
        xy = xy[:k]
        candidates = torch.cat((xy, b))
        valid = torch.isfinite(candidates).all(1) & (candidates[:, 2:] > candidates[:, :2]).all(1)
        source = torch.arange(len(candidates), device=b.device) >= len(xy)
        candidates, source = candidates[valid], source[valid]
        if len(b):
            overlap, idx = box_iou(candidates, b).max(1)
            keep = source | (overlap >= fg) | (overlap < bg)
            foreground = (overlap >= fg)[keep]
            idx = idx[keep]
            assigned = torch.where(foreground, idx, -1)
            lab = torch.where(foreground, y[idx], -1)
        else:
            keep = torch.ones(len(candidates), dtype=torch.bool, device=b.device)
            foreground = torch.zeros_like(keep)
            assigned = lab = torch.full((len(candidates),), -1, device=b.device, dtype=torch.long)
        sets.append(RoiSet(candidates[keep], foreground, assigned, lab,
                           torch.full((int(keep.sum()),), i, device=b.device, dtype=torch.long)))
    return sets, pack_rois(sets, boxes[0].device)


def kd_losses(sp, tp, sl, tl, sd, td, sz, tz, sets, temperature=2., box_weight=1., contrast_temperature=.1):
    if len(sp) != 4 or len(tp) != 4 or any(s.shape != t.shape for s, t in zip(sp, tp)):
        raise ValueError("Student and teacher P2–P5 tensors must have identical BCHW shapes")
    if sl.shape != tl.shape or sd.shape != td.shape or sz.shape != tz.shape:
        raise ValueError(f"RoI targets do not match: logits {sl.shape}/{tl.shape}, "
                         f"deltas {sd.shape}/{td.shape}, embeddings {sz.shape}/{tz.shape}")
    corr = spatial_correlation_loss([x.float() for x in sp], [x.float() for x in tp])
    zero = corr * 0
    if not len(sl):
        return dict(correlation=corr, classification=zero, box=zero, contrastive=zero)
    if sl.shape != tl.shape:
        raise ValueError("Teacher and student must use the same class mapping")
    cls = F.kl_div(F.log_softmax(sl.float()/temperature, -1),
                   F.softmax(tl.detach().float()/temperature, -1), reduction="batchmean") * temperature**2
    fg = torch.cat([r.is_foreground for r in sets])
    labels = torch.cat([r.labels for r in sets])
    if fg.any():
        # MMDet class-specific regression has C*4 columns, or 4 if class agnostic.
        def select(d):
            d = d[fg].float().reshape(int(fg.sum()), -1, 4)
            return d[:, 0] if d.shape[1] == 1 else d[torch.arange(len(d), device=d.device), labels[fg]]
        box = F.smooth_l1_loss(select(sd), select(td.detach())) * box_weight
    else:
        box = sd.sum() * 0
    sim = F.normalize(sz.float(), dim=-1) @ F.normalize(tz.detach().float(), dim=-1).T / contrast_temperature
    # Exclude duplicate coordinates within the same image from negatives.
    coords = torch.cat([r.boxes for r in sets])
    images = torch.cat([r.image_index for r in sets])
    duplicate = (coords[:, None] == coords[None, :]).all(-1) & (images[:, None] == images[None, :])
    duplicate.fill_diagonal_(False)
    sim = sim.masked_fill(duplicate, float("-inf"))
    cd = F.cross_entropy(sim, torch.arange(len(sim), device=sim.device))
    return dict(correlation=corr, classification=cls, box=box, contrastive=cd)
