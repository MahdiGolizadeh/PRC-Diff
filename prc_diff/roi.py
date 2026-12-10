"""Shared RoI proposal assignment and deterministic sampling utilities."""
from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass
class RoiSet:
    boxes: torch.Tensor
    is_foreground: torch.Tensor
    gt_indices: torch.Tensor
    labels: torch.Tensor
    image_index: torch.Tensor

def box_iou(a, b):
    if a.numel() == 0 or b.numel() == 0: return a.new_zeros((a.shape[0], b.shape[0]))
    lt = torch.maximum(a[:, None, :2], b[None, :, :2]); rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1); area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-8)

def build_shared_rois(proposals, gt_boxes, gt_labels, fg_iou=.5, bg_iou=.05, max_fg_per_gt=4, max_bg=4):
    candidates = torch.cat([proposals, gt_boxes], 0)
    if not len(gt_boxes):
        keep = candidates[:max_bg]
        return RoiSet(keep, torch.zeros(len(keep), dtype=torch.bool, device=keep.device),
                      torch.full((len(keep),), -1, dtype=torch.long, device=keep.device),
                      torch.full((len(keep),), -1, dtype=torch.long, device=keep.device),
                      torch.zeros(len(keep), dtype=torch.long, device=keep.device))
    iou = box_iou(candidates, gt_boxes); best, idx = iou.max(1)
    selected = []
    # Always include each GT and cap selected positives per object.
    for j in range(len(gt_boxes)):
        ids = torch.where((best >= fg_iou) & (idx == j))[0]
        ids = ids[:max(0, max_fg_per_gt - 1)]
        selected.extend(ids.tolist()); selected.append(len(proposals) + j)
    bg = torch.where(best < bg_iou)[0][:max_bg].tolist()
    selected += bg
    sel = torch.tensor(list(dict.fromkeys(selected)), device=candidates.device, dtype=torch.long)
    fg = best[sel] >= fg_iou
    assigned = idx[sel].where(fg, torch.full_like(idx[sel], -1))
    labels = gt_labels[assigned.clamp_min(0)].where(fg, torch.full_like(assigned, -1))
    return RoiSet(candidates[sel], fg, assigned, labels, torch.zeros(len(sel), dtype=torch.long, device=sel.device))
