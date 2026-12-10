"""Stage 1 and Stage 2 independently testable objectives."""
from __future__ import annotations
import torch
import torch.nn.functional as F

def js_divergence(p_logits, q_logits, eps=1e-8):
    p, q = p_logits.float().softmax(-1), q_logits.float().softmax(-1)
    m = ((p + q) * .5).clamp_min(eps)
    return .5 * ((p * (p.clamp_min(eps).log() - m.log())).sum(-1) + (q * (q.clamp_min(eps).log() - m.log())).sum(-1)).mean()

def row_normalize(x, eps=1e-8): return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

def spatial_correlation_loss(student, teacher, level_weights=None, max_resolution=32, eps=1e-8):
    if len(student) != len(teacher): raise ValueError("student/teacher pyramid level count differs")
    weights = level_weights or [1. / len(student)] * len(student)
    losses = []
    for s, t, weight in zip(student, teacher, weights):
        t = t.detach(); h = min(max_resolution, s.shape[-2], t.shape[-2]); w = min(max_resolution, s.shape[-1], t.shape[-1])
        s = F.adaptive_avg_pool2d(s, (h, w)); t = F.adaptive_avg_pool2d(t, (h, w))
        def gram(x):
            b, c, hh, ww = x.shape; x = row_normalize(x.flatten(2).transpose(1, 2), eps)
            return x @ x.transpose(1, 2)
        gs, gt = gram(s), gram(t)
        losses.append(float(weight) * (gs - gt).square().mean())
    return torch.stack(losses).sum()

def object_kd_losses(student_logits, teacher_logits, student_deltas, teacher_deltas,
                     foreground, temperature=2., box_weight=1.):
    if student_logits.shape[0] == 0:
        zero = student_logits.sum() * 0
        return {"classification": zero, "box": zero}
    t = teacher_logits.detach().float(); s = student_logits.float()
    cls = F.kl_div(F.log_softmax(s / temperature, -1), F.softmax(t / temperature, -1), reduction="batchmean") * temperature**2
    fg = foreground.bool()
    box = F.smooth_l1_loss(student_deltas[fg], teacher_deltas.detach()[fg]) if fg.any() else student_deltas.sum() * 0
    return {"classification": cls, "box": box * box_weight}

