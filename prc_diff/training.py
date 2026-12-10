"""Stage 1 phase control, optimizer hygiene and resumable checkpoints."""
from __future__ import annotations
import random
import numpy as np
import torch

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def stage1_phase(epoch, warmup_epochs): return "warmup" if epoch < warmup_epochs else "joint"

def build_optimizer(modules, lr, weight_decay=1e-4, optimizer="AdamW", optimizer_kwargs=None):
    params = []
    for module in modules:
        params.extend(p for p in module.parameters() if p.requires_grad)
    params = list({id(p): p for p in params}.values())
    if not params: raise ValueError("no trainable parameters supplied")
    cls = getattr(torch.optim, optimizer)
    return cls(params, lr=lr, weight_decay=weight_decay, **(optimizer_kwargs or {}))

def assert_optimizer_excludes(optimizer, frozen_modules):
    excluded = {id(p) for m in frozen_modules for p in m.parameters()}
    if any(id(p) in excluded for group in optimizer.param_groups for p in group["params"]):
        raise AssertionError("optimizer contains frozen diffusion/teacher parameters")

def checkpoint_payload(epoch, modules, optimizer, scheduler, prototypes, config, best_metric=None):
    return {"epoch": epoch, "modules": {k: m.state_dict() for k, m in modules.items()},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler else None,
            "prototypes": prototypes.state_dict() if prototypes else None, "config": config,
            "best_metric": best_metric,
            "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                    "numpy": np.random.get_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}

class BestCheckpointManager:
    """Save latest state each epoch and the best source-validation metric."""
    def __init__(self, directory, maximize=True, periodic=0):
        from pathlib import Path
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.maximize, self.periodic = maximize, periodic
        self.best = None
    def save(self, payload, metric, epoch):
        better=metric is not None and (self.best is None or (metric>self.best if self.maximize else metric<self.best))
        if better:
            self.best=metric; payload["best_metric"]=metric
        else: payload["best_metric"]=self.best
        torch.save(payload,self.directory/"latest.pth")
        if better:
            torch.save(payload,self.directory/"best_source_validation.pth")
        if self.periodic and (epoch+1)%self.periodic==0:
            torch.save(payload,self.directory/f"epoch_{epoch+1:04d}.pth")
        return better

class Stage1Trainer:
    """Reusable optimization step; ``view_builder`` wraps the frozen SD subsystem."""
    def __init__(self, model, optimizer, strength_scheduler, view_builder, warmup_epochs,
                 loss_weights=None, roi_cfg=None, prototypes=None, mixed_precision=False, device="cpu"):
        self.model,self.optimizer=model,optimizer; self.strength_scheduler=strength_scheduler
        self.view_builder,self.warmup_epochs=view_builder,warmup_epochs
        self.loss_weights=loss_weights or {}; self.roi_cfg=roi_cfg or {}; self.prototypes=prototypes
        self.amp=bool(mixed_precision) and torch.device(device).type=="cuda"
        self.scaler=torch.cuda.amp.GradScaler(enabled=self.amp)
    def train_step(self,batch,epoch):
        self.model.train(); warmup=epoch<self.warmup_epochs
        strength=self.strength_scheduler(epoch)
        views=self.view_builder(batch,strength)
        with torch.autocast(device_type=torch.device(self.model.aggregation.projections[0].weight.device).type,enabled=self.amp):
            losses=self.model.forward_train(views,batch["data_samples"],batch["boxes"],batch["labels"],
                warmup=warmup,lambda_prompt_detection=self.loss_weights.get("prompt_detection",1.),
                lambda_js=self.loss_weights.get("js",1.),lambda_pioc=self.loss_weights.get("pioc",1.),
                prototypes=self.prototypes,roi_cfg=self.roi_cfg)
        self.optimizer.zero_grad(set_to_none=True); self.scaler.scale(losses["loss"]).backward()
        self.scaler.step(self.optimizer); self.scaler.update()
        losses["strength"]=strength; losses["phase"]="warmup" if warmup else "joint"
        losses["view_metadata"]=getattr(self.view_builder,"last_metadata",None)
        return losses
