"""Lazy MMDetection 3.x adapters for Faster R-CNN heads and common RoIs.

These adapters deliberately keep the diffusion aggregator, detector heads, and
RoI objectives as separate modules. They require the repository's MMDetection
dependencies (MMCV/MMEngine), which are optional for using the standalone loss
and data utilities.
"""
from __future__ import annotations
from pathlib import Path
import torch

def build_detector(config_path, checkpoint=None, device="cpu", num_classes=None):
    try:
        from mmengine.config import Config
        from mmengine.runner import load_checkpoint
        from mmdet.registry import MODELS
        import mmdet.models  # register standard MMDet model/backbone/head types
    except ImportError as exc:
        raise ImportError("MMDetection 3.x, MMEngine, and a compatible MMCV build are required") from exc
    cfg = Config.fromfile(str(config_path))
    if num_classes is not None:
        cfg.model.roi_head.bbox_head.num_classes = num_classes
    detector = MODELS.build(cfg.model)
    detector.init_weights()
    if checkpoint: load_checkpoint(detector, str(checkpoint), map_location="cpu", strict=False)
    return detector.to(device), cfg

def make_data_samples(boxes, labels, image_ids, image_sizes, device, original_sizes=None, pad_sizes=None, scale_factors=None):
    try:
        from mmengine.structures import InstanceData
        from mmdet.structures import DetDataSample
    except ImportError as exc:
        raise ImportError("MMDetection structures are required") from exc
    samples=[]
    original_sizes=original_sizes or image_sizes
    pad_sizes=pad_sizes or image_sizes
    scale_factors=scale_factors or [(1.,1.)]*len(boxes)
    for b,l,i,size,original,pad,scale in zip(boxes,labels,image_ids,image_sizes,original_sizes,pad_sizes,scale_factors):
        sample=DetDataSample(metainfo={"img_id":i,"img_shape":tuple(size),"ori_shape":tuple(original),
                                      "pad_shape":tuple(pad),"scale_factor":tuple(scale)})
        gt=InstanceData(); gt.bboxes=b.to(device); gt.labels=l.to(device)
        sample.gt_instances=gt; samples.append(sample)
    return samples

class FasterRCNNHeadAdapter:
    """Use an existing MMDet Faster R-CNN's RPN/RoI heads on an external FPN."""
    def __init__(self, detector):
        self.detector=detector
        if not all(hasattr(detector,k) for k in ("rpn_head","roi_head")):
            raise TypeError("detector must expose rpn_head and roi_head")
        self.rpn, self.roi = detector.rpn_head, detector.roi_head

    def detection_losses(self, features, data_samples):
        proposal_cfg=getattr(self.detector, "train_cfg", {}).get("rpn_proposal", None)
        rpn_losses, proposals=self.rpn.loss_and_predict(features, data_samples, proposal_cfg=proposal_cfg)
        roi_losses=self.roi.loss(features, proposals, data_samples)
        return {**rpn_losses, **roi_losses}, proposals

    @torch.no_grad()
    def proposals(self, features, data_samples):
        proposal_cfg=getattr(self.detector, "test_cfg", {}).get("rpn", None)
        return self.rpn.predict(features, data_samples, rescale=False)

    def roi_logits(self, features, rois):
        """Return shared-RoI logits, box deltas and pre-head RoI feature maps."""
        roi_features=self.roi.bbox_roi_extractor(features, rois)
        cls_score, bbox_pred=self.roi.bbox_head(roi_features)
        return cls_score, bbox_pred, roi_features

    def predict(self, features, data_samples):
        proposals=self.proposals(features, data_samples)
        return self.roi.predict(features, proposals, data_samples, rescale=False)

def pack_rois(roi_sets, device):
    chunks=[]
    for image_index, roi_set in enumerate(roi_sets):
        if roi_set.boxes.numel():
            index=roi_set.image_index
            index=torch.full((len(roi_set.boxes),1), image_index, device=device, dtype=roi_set.boxes.dtype)
            chunks.append(torch.cat([index,roi_set.boxes.to(device)],dim=1))
    return torch.cat(chunks,0) if chunks else torch.empty((0,5),device=device)
