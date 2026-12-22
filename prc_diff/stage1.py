"""Stage 1 multi-view detector objective over existing MMDet Faster R-CNN heads."""
from __future__ import annotations
import torch
from torch import nn
from .roi import build_shared_rois, RoiSet
from .teacher import PIOCProjectionHead, pioc_loss
from .losses import js_divergence
from .mmdet_adapter import FasterRCNNHeadAdapter, pack_rois

def _loss_sum(losses):
    values=[sum(value) if isinstance(value,(tuple,list)) else value for key,value in losses.items() if key.startswith("loss")]
    return sum(values) if values else torch.tensor(0.)

class Stage1TrainableModel(nn.Module):
    """Trainable aggregation + Faster R-CNN heads + PIOC head.

    Inputs are already extracted per-view diffusion features (one ordered set
    of four BCHW levels per view). Stable Diffusion is kept external/frozen.
    """
    def __init__(self, aggregation, detector, roi_size=7, num_classes=1,
                 pioc_weights=(1.,1.,1.), embedding_dim=128, uniformity_margin=.2):
        super().__init__(); self.aggregation=aggregation; self.detector=detector
        self.heads=FasterRCNNHeadAdapter(detector)
        self.projection=PIOCProjectionHead(256,roi_size,1024,embedding_dim)
        self.num_classes=num_classes; self.pioc_weights=pioc_weights; self.uniformity_margin=uniformity_margin

    def train(self, mode=True):
        super().train(mode)
        self.detector.backbone.eval()
        return self

    def extract_pyramid(self, features):
        aggregated = self.aggregation(features)
        return tuple(self.detector.neck(tuple(aggregated[f"P{i}"] for i in range(2, 6))))

    def forward_train(self, views, data_samples, gt_boxes, gt_labels, warmup=False,
                      lambda_prompt_detection=1., lambda_js=1., lambda_pioc=1., prototypes=None,
                      roi_cfg=None):
        roi_cfg=roi_cfg or {}; pyramids=[self.extract_pyramid(v) for v in views]
        losses_by_view=[]; proposals_by_view=[]
        for pyramid in pyramids:
            losses, proposals=self.heads.detection_losses(pyramid,data_samples)
            losses_by_view.append(losses); proposals_by_view.append(proposals)
        # The neutral proposals plus GT define identical RoIs in every view.
        roi_sets=[]
        for i,(props,boxes,labels) in enumerate(zip(proposals_by_view[0],gt_boxes,gt_labels)):
            selected=build_shared_rois(props.bboxes.detach(), boxes, labels,
                fg_iou=roi_cfg.get("foreground_iou",.5), bg_iou=roi_cfg.get("background_iou",.05),
                max_fg_per_gt=roi_cfg.get("max_foreground_per_object",4), max_bg=roi_cfg.get("max_background",4))
            selected.image_index.fill_(i); roi_sets.append(selected)
        rois=pack_rois(roi_sets, pyramids[0][0].device)
        det_neutral=losses_by_view[0]
        prompted=[_loss_sum(v) for v in losses_by_view[1:]]
        det_prompt=sum(prompted)/max(1,len(prompted)) if prompted else _loss_sum(det_neutral)*0
        neutral_loss=_loss_sum(det_neutral)
        det=neutral_loss+lambda_prompt_detection*det_prompt
        if warmup:
            js=det*0
            pmetrics={k:det*0 for k in ("total","object","class","uniformity","prototype")}
        else:
            logits, embeddings=[],[]
            for pyramid in pyramids:
                cls, _delta, roi_features=self.heads.roi_logits(pyramid,rois)
                logits.append(cls); embeddings.append(self.projection(roi_features))
            js=sum(js_divergence(logits[0],x) for x in logits[1:])/max(1,len(logits)-1) if len(logits)>1 else det*0
            combined=RoiSet(torch.cat([r.boxes for r in roi_sets]),torch.cat([r.is_foreground for r in roi_sets]),
                torch.cat([r.gt_indices + r.image_index * (max((len(b) for b in gt_boxes),default=0)+1) for r in roi_sets]),
                torch.cat([r.labels for r in roi_sets]),torch.cat([r.image_index for r in roi_sets]))
            # Preserve corresponding object IDs across views while keeping different images separate.
            z=torch.cat(embeddings,0); repeated=RoiSet(combined.boxes.repeat(len(views),1),
                combined.is_foreground.repeat(len(views)),combined.gt_indices.repeat(len(views)),
                combined.labels.repeat(len(views)),combined.image_index.repeat(len(views)))
            pmetrics=pioc_loss(z,repeated,*self.pioc_weights,prototypes=prototypes,uniformity_margin=self.uniformity_margin)
            if prototypes is not None and len(embeddings[0]):
                fg=roi_sets[0].is_foreground
                prototypes.update(embeddings[0][fg],roi_sets[0].labels[fg])
        total=det+(0 if warmup else lambda_js*js+lambda_pioc*pmetrics["total"])
        components={f"neutral_{k}":sum(v) if isinstance(v,(tuple,list)) else v for k,v in det_neutral.items()}
        if losses_by_view[1:]:
            for key in losses_by_view[1][0]:
                values=[loss.get(key,det*0) for loss in losses_by_view[1:]]
                values=[sum(v) if isinstance(v,(tuple,list)) else v for v in values]
                components[f"prompted_{key}"]=sum(values)/len(values)
        return {"loss":total,"detection":det,"detection_neutral":neutral_loss,
                "detection_prompted":det_prompt,"js":js,**{f"pioc_{k}":v for k,v in pmetrics.items()},
                **components,"roi_sets":roi_sets,"pyramids":pyramids}
