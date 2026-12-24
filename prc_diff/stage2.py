"""Stage 2 teacher freezing, view sampling, and distilled objective assembly."""
from __future__ import annotations
import random
import torch
from torch import nn
from .mmdet_adapter import FasterRCNNHeadAdapter, pack_rois
from .roi import build_shared_rois, RoiSet
from .teacher import PIOCProjectionHead, pioc_loss
from .prototypes import PrototypeBank

def _sum_detection_losses(loss_dict):
    values=[]
    for key,value in loss_dict.items():
        if key.startswith("loss"):
            values.append(sum(value) if isinstance(value,(tuple,list)) else value)
    return sum(values) if values else torch.tensor(0.)
from .losses import object_kd_losses, spatial_correlation_loss

class StudentPIOCRegularizer:
    """Optional Stage 2 PIOC regularizer, reusing the Stage 1 loss function.

    Its EMA prototypes are student-owned and updated from clean-source student
    embeddings. Teacher embeddings/prototypes are not transferred by this term.
    """
    def __init__(self, enabled=False, class_weight=1., uniformity_weight=1.,
                 prototype_weight=1., uniformity_t=1., prototypes=None, object_weight=1.):
        self.enabled=enabled; self.class_weight=class_weight
        self.uniformity_weight=uniformity_weight; self.prototype_weight=prototype_weight
        self.uniformity_t=uniformity_t; self.prototypes=prototypes
        self.object_weight=object_weight
    def __call__(self, embeddings, roi_set):
        if not self.enabled:
            zero=embeddings.sum()*0
            return {"total":zero,"object":zero,"class":zero,"uniformity":zero,"prototype":zero}
        losses=pioc_loss(embeddings.float(),roi_set,self.class_weight,self.uniformity_weight,
                         self.prototype_weight,self.uniformity_t,self.prototypes,self.object_weight)
        if self.prototypes is not None and roi_set.is_foreground.any():
            foreground=roi_set.is_foreground
            self.prototypes.update(embeddings.detach()[foreground],roi_set.labels[foreground])
        return losses

class TeacherViewSampler:
    def __init__(self, mode="mixed", p_clean=.25, seed=0, timesteps=(100,)):
        if mode not in {"mixed", "clean_only", "corrupted_only"}: raise ValueError(mode)
        self.mode, self.p_clean, self.rng = mode, p_clean, random.Random(seed)
        self.timesteps = timesteps
    def sample(self, prompt_sampler, strength=None):
        clean = self.mode == "clean_only" or (self.mode == "mixed" and self.rng.random() < self.p_clean)
        if not clean and strength is None:
            raise ValueError("corrupted teacher view requires the Stage 1 injection curriculum strength")
        return {"clean": clean, "prompt": None if clean else prompt_sampler.sample()[0],
                "strength": None if clean else float(strength),
                "timestep": self.rng.choice(self.timesteps)}
    def state_dict(self): return {"rng_state":self.rng.getstate()}
    def load_state_dict(self,state): self.rng.setstate(state["rng_state"])

class FrozenTeacher(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model
        self.requires_grad_(False); self.eval()
    def train(self, mode=True):
        super().train(False); self.model.eval(); return self
    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

class TeacherTargetGenerator:
    """Create detached teacher predictions on shared RPN+GT RoIs."""
    def __init__(self, detector, projection_head=None, roi_cfg=None):
        self.detector=detector; self.heads=FasterRCNNHeadAdapter(detector)
        self.projection_head=projection_head; self.roi_cfg=roi_cfg or {}
    @torch.no_grad()
    def __call__(self, pyramid, data_samples, gt_boxes, gt_labels, image_ids):
        proposals=self.heads.proposals(pyramid,data_samples)
        roi_sets=[]
        for i,(p,b,l) in enumerate(zip(proposals,gt_boxes,gt_labels)):
            roi=build_shared_rois(p.bboxes,b,l,
                fg_iou=self.roi_cfg.get("foreground_iou",.5),bg_iou=self.roi_cfg.get("background_iou",.05),
                max_fg_per_gt=self.roi_cfg.get("max_foreground_per_object",4),
                max_bg=self.roi_cfg.get("max_background",4))
            roi.image_index.fill_(i); roi_sets.append(roi)
        rois=pack_rois(roi_sets,pyramid[0].device)
        logits,deltas,features=self.heads.roi_logits(pyramid,rois)
        embeddings=self.projection_head(features) if self.projection_head is not None else None
        joined=RoiSet(torch.cat([r.boxes for r in roi_sets]),torch.cat([r.is_foreground for r in roi_sets]),
                      torch.cat([r.gt_indices for r in roi_sets]),torch.cat([r.labels for r in roi_sets]),
                      torch.cat([r.image_index for r in roi_sets]))
        return {"pyramid":tuple(x.detach() for x in pyramid),"rois":rois.detach(),"roi_set":joined,
                "logits":logits.detach(),"deltas":deltas.detach(),
                "embeddings":None if embeddings is None else embeddings.detach(),
                "image_ids":image_ids}

class StudentDetector(nn.Module):
    """Conventional MMDetection detector plus a distillation-only projection head."""
    def __init__(self, detector, roi_size=7, embedding_dim=128):
        super().__init__(); self.detector=detector
        self.heads=FasterRCNNHeadAdapter(detector)
        self.projection=PIOCProjectionHead(256,roi_size,1024,embedding_dim)
    def forward_clean(self, images, data_samples):
        # The reusable dataset pipeline emits RGB float pixels in [0,1]; the
        # MMDet detector preprocessor is configured for [0,255].
        detector_images=[image.float()*255. for image in images]
        processed=self.detector.data_preprocessor({"inputs":detector_images,"data_samples":data_samples},training=True)
        features=self.detector.extract_feat(processed["inputs"])
        det_losses,_=self.heads.detection_losses(features,processed["data_samples"])
        return tuple(features),det_losses,processed["data_samples"]
    def on_shared_rois(self, pyramid, rois):
        logits,deltas,features=self.heads.roi_logits(pyramid,rois)
        return logits,deltas,self.projection(features)

def stage2_distillation_losses(student_pyramid, teacher_pyramid, s_logits, t_logits,
                               s_deltas, t_deltas, foreground, lambda_feature=1.,
                               lambda_object=1., lambda_box=1., contrastive=None,
                               student_embeddings=None,
                               lambda_contrastive=.1, correlation_config=None, roi_set=None, kd_temperature=2.,
                               kd_class_weight=1.):
    correlation_config=correlation_config or {}
    corr = spatial_correlation_loss(student_pyramid, teacher_pyramid,
        level_weights=correlation_config.get("level_weights"),
        max_resolution=correlation_config.get("max_resolution",32),
        eps=correlation_config.get("epsilon",1e-8))
    kd = object_kd_losses(s_logits, t_logits, s_deltas, t_deltas, foreground, temperature=kd_temperature, box_weight=lambda_box)
    cd = contrastive(student_embeddings,roi_set) if contrastive is not None and student_embeddings is not None else {
        "total":corr*0,"object":corr*0,"class":corr*0,"uniformity":corr*0,"prototype":corr*0}
    total = lambda_feature * corr + lambda_object * (kd_class_weight*kd["classification"] + kd["box"]) + lambda_contrastive * cd["total"]
    return {"total": total, "correlation": corr, "classification_kd": kd["classification"],
            "box_kd": kd["box"], "contrastive": cd["total"],
            "contrastive_object":cd["object"],"contrastive_class":cd["class"],
            "contrastive_uniformity":cd["uniformity"],"contrastive_prototype":cd["prototype"]}

class Stage2Trainer:
    """One-epoch-capable trainer; caller supplies the Stage 1 view builder and loader.

    Batch keys: images (clean tensors), data_samples, boxes, labels, image_ids.
    ``teacher_view_builder`` reuses Stage 1 diffusion/prompt/mask/injection code.
    """
    def __init__(self, teacher, student, target_generator, optimizer, view_sampler,
                 prompt_sampler, teacher_view_builder, config, device, strength_scheduler=None,
                 student_contrastive=None):
        self.teacher=teacher.eval(); self.student=student; self.target_generator=target_generator
        self.optimizer=optimizer; self.view_sampler=view_sampler; self.prompt_sampler=prompt_sampler
        self.teacher_view_builder=teacher_view_builder; self.cfg=config; self.device=device
        self.strength_scheduler=strength_scheduler
        self.student_contrastive=student_contrastive
        self.amp=bool(config.get("training",{}).get("mixed_precision",False)) and str(device).startswith("cuda")
        self.scaler=torch.cuda.amp.GradScaler(enabled=self.amp)
        self.teacher.requires_grad_(False)
        teacher_ids={id(p) for p in teacher.parameters()}
        student_ids={id(p) for p in student.parameters() if p.requires_grad}
        opt_ids={id(p) for g in optimizer.param_groups for p in g["params"]}
        if teacher_ids & opt_ids: raise AssertionError("teacher parameter appears in Stage 2 optimizer")
        if not student_ids <= opt_ids: raise AssertionError("optimizer omits trainable student parameters")

    def train_step(self, batch, epoch=0):
        self.student.train(); self.teacher.eval()
        strength=self.strength_scheduler(epoch) if self.strength_scheduler else self.cfg.get("stage1_injection_strength")
        configs=[self.view_sampler.sample(self.prompt_sampler,strength) for _ in batch["images"]]
        with torch.no_grad():
            teacher_features=self.teacher_view_builder(batch,configs)
            teacher_pyramid=self.teacher.model.extract_pyramid(teacher_features)
            targets=self.target_generator(teacher_pyramid,batch["data_samples"],batch["boxes"],
                                          batch["labels"],batch["image_ids"])
        weights=self.cfg.get("loss_weights",{})
        feature_weight=weights.get("feature"); object_weight=weights.get("object")
        if feature_weight is None or object_weight is None:
            raise ValueError("Set Stage 2 feature/object weights from baseline settings or experiment selection")
        with torch.autocast(device_type=self.device.type,enabled=self.amp):
            student_pyramid,det_losses,_=self.student.forward_clean(batch["images"],batch["data_samples"])
            logits,deltas,embeddings=self.student.on_shared_rois(student_pyramid,targets["rois"])
            losses=stage2_distillation_losses(tuple(student_pyramid[:4]),targets["pyramid"],logits,targets["logits"],
                deltas,targets["deltas"],targets["roi_set"].is_foreground,
                feature_weight,object_weight,self.cfg.get("kd",{}).get("box_weight",1.),self.student_contrastive,
                embeddings,weights.get("contrastive",.1),self.cfg.get("correlation",{}),targets["roi_set"],
                self.cfg.get("kd",{}).get("temperature",2.), self.cfg.get("kd",{}).get("classification_weight",1.))
            detection=_sum_detection_losses(det_losses)
            losses["detection"]=detection; losses["total"]=detection+losses["total"]
        self.optimizer.zero_grad(set_to_none=True); self.scaler.scale(losses["total"]).backward()
        clip=self.cfg.get("training",{}).get("clip_grad_norm")
        if clip is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.student.parameters(),float(clip))
        self.scaler.step(self.optimizer); self.scaler.update()
        losses["sampled_views"]=configs
        return losses
