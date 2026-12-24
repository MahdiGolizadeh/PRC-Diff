"""Train the PRC-Diff Stage 1 teacher on VOC-style SIM10K annotations."""
import argparse
import csv, json
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from .aggregation import FeatureAggregation
from .config import load_config
from .data import Sim10KDataset, DetectionTransform, detection_collate, ensure_voc_splits
from .diffusion import SD15FeatureExtractor
from .mmdet_adapter import build_detector, make_data_samples, FasterRCNNHeadAdapter
from .perturbation import InjectionStrengthScheduler, estimate_saliency_percentiles
from .prompts import PromptSampler
from .prototypes import PrototypeBank
from .stage1 import Stage1TrainableModel
from .training import Stage1Trainer, BestCheckpointManager, build_optimizer, seed_everything, assert_optimizer_excludes, checkpoint_payload
from .views import Stage1ViewBuilder

def _samples(batch, device):
    im_sizes=[m["resized_size"] for m in batch["metadata"]]
    orig=batch["original_sizes"]
    pad=(max(x.shape[-2] for x in batch["images"]),max(x.shape[-1] for x in batch["images"]))
    pads=[pad]*len(batch["images"])
    scales=[(m["scale"],m["scale"]) for m in batch["metadata"]]
    return make_data_samples(batch["boxes"],batch["labels"],batch["image_ids"],im_sizes,device,orig,pads,scales)

@torch.no_grad()
def _evaluate(model,diffusion,loader,device,timestep,seed,neutral_prompt=""):
    model.eval(); head=FasterRCNNHeadAdapter(model.detector)
    all_preds=[]; all_gts=[]; batch_no=0
    for batch in loader:
        images=torch.stack(batch["images"]).to(device)
        samples=_samples(batch,device)
        gen=torch.Generator(device=device).manual_seed(seed+batch_no)
        noise=torch.randn((len(images),4,images.shape[-2]//8,images.shape[-1]//8),generator=gen,device=device)
        zt,_,t=diffusion.noisy_latent(images,timestep,noise)
        neutral=diffusion.extract(zt,t,[neutral_prompt]*len(images))
        pyramid=model.extract_pyramid(neutral)
        outputs=head.predict(pyramid,samples)
        for out,boxes,labels in zip(outputs,batch["boxes"],batch["labels"]):
            all_preds.append({"boxes":out.bboxes.detach().cpu(),"scores":out.scores.detach().cpu(),"labels":out.labels.detach().cpu()})
            all_gts.append({"boxes":boxes.cpu(),"labels":labels.cpu()})
        batch_no+=1
    return _map50(all_preds,all_gts)

def _map50(predictions, ground_truth):
    """VOC-style AP@0.5 with 11-point interpolation, evaluated only on source val."""
    classes=sorted({int(c) for gt in ground_truth for c in gt["labels"].tolist()})
    aps=[]
    for cls in classes:
        n_gt=sum(int((gt["labels"]==cls).sum()) for gt in ground_truth)
        detections=[]
        for image_id,(pred,gt) in enumerate(zip(predictions,ground_truth)):
            ids=torch.where(pred["labels"]==cls)[0]
            for j in ids.tolist(): detections.append((float(pred["scores"][j]),image_id,pred["boxes"][j]))
        detections.sort(key=lambda x:x[0],reverse=True); matched=[set() for _ in ground_truth]
        tp=torch.zeros(len(detections)); fp=torch.zeros(len(detections))
        for k,(_,image_id,box) in enumerate(detections):
            gt=ground_truth[image_id]; ids=torch.where(gt["labels"]==cls)[0]
            if not len(ids): fp[k]=1; continue
            iou=__import__("prc_diff.roi",fromlist=["box_iou"]).box_iou(box[None],gt["boxes"][ids])[0]
            value,j=iou.max(0)
            if value>=.5 and int(j) not in matched[image_id]: tp[k]=1; matched[image_id].add(int(j))
            else: fp[k]=1
        if n_gt==0: continue
        recall=tp.cumsum(0)/n_gt; precision=tp.cumsum(0)/(tp+fp).cumsum(0).clamp_min(1)
        aps.append(sum(float(precision[recall>=r].max()) if (recall>=r).any() else 0. for r in torch.linspace(0,1,11))/11)
    return sum(aps)/len(aps) if aps else 0.

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="prc_diff/configs/stage1_default.yaml")
    parser.add_argument("--work-dir",default="work_dirs/prc_diff_stage1")
    parser.add_argument("--resume",default=None)
    parser.add_argument("--max-iters",type=int,default=None,help="Optional short T4 smoke run limit")
    args=parser.parse_args(); cfg=load_config(args.config); seed_everything(cfg["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform=DetectionTransform(cfg["dataset"].get("max_size"),cfg["dataset"].get("pad_divisor",64))
    if cfg["dataset"].get("auto_create_split",True):
        ensure_voc_splits(cfg["dataset"]["root"],cfg["dataset"].get("train_split","train"),
            cfg["dataset"].get("val_split","val"),cfg["dataset"].get("val_fraction",.1),cfg["seed"])
    train_set=Sim10KDataset(cfg["dataset"]["root"],cfg["dataset"].get("train_split","train"),cfg["dataset"]["classes"],transform=transform)
    val_set=Sim10KDataset(cfg["dataset"]["root"],cfg["dataset"].get("val_split","val"),cfg["dataset"]["classes"],transform=transform)
    workers=cfg["training"].get("workers",0); batch_size=cfg["training"].get("batch_size",2)
    train_loader=DataLoader(train_set,batch_size=batch_size,shuffle=True,num_workers=workers,collate_fn=detection_collate)
    val_loader=DataLoader(val_set,batch_size=1,shuffle=False,num_workers=workers,collate_fn=detection_collate)
    diffusion_cfg=cfg["diffusion"]
    diffusion=SD15FeatureExtractor(diffusion_cfg["model_id"],device=device)
    sal_cfg=cfg.get("mask",{})
    p5,p95=sal_cfg.get("p5"),sal_cfg.get("p95")
    if p5 is None or p95 is None:
        p5,p95=estimate_saliency_percentiles((sample["image"] for sample in train_set),seed=cfg["seed"])
        cfg["mask"]["p5"],cfg["mask"]["p95"]=p5,p95
    prompt_sampler=PromptSampler(diffusion_cfg.get("prompt_count",2),diffusion_cfg.get("prompt_seed",cfg["seed"]),cfg.get("prompts"),diffusion_cfg.get("neutral_prompt",""),cfg.get("prompt_combinations"),cfg.get("prompt_attributes"))
    view_builder=Stage1ViewBuilder(diffusion,prompt_sampler,diffusion_cfg.get("timestep",100),diffusion_cfg.get("neutral_prompt",""),p5,p95,
                                   sal_cfg.get("min_value",.3),sal_cfg.get("max_value",1.))
    detector,cfg_model=build_detector(cfg["model"]["detector_config"],device=device)
    detector.backbone.requires_grad_(False); detector.backbone.eval()
    aggregation=FeatureAggregation(cfg["model"]["decoder_channels"],cfg["model"].get("pyramid_channels",256),
                                   cfg["model"].get("aggregation_bottleneck_channels",512))
    model=Stage1TrainableModel(aggregation,detector,cfg["model"].get("roi_size",7),len(cfg["dataset"]["classes"]),
        (cfg["loss"].get("lambda_class",1.),cfg["loss"].get("lambda_uniformity",1.),cfg["loss"].get("lambda_prototype",1.)),
        cfg["model"].get("embedding_dim",128),cfg["loss"].get("uniformity_t",1.)).to(device)
    diffusion.eval()
    lr=cfg["training"]["learning_rate"]
    scale_cfg=cfg["training"].get("auto_scale_lr",{})
    if scale_cfg.get("enabled",False):
        world=torch.distributed.get_world_size() if torch.distributed.is_available() and torch.distributed.is_initialized() else 1
        lr*=batch_size*world/scale_cfg.get("base_batch_size",16)
    optimizer=build_optimizer([model.aggregation,detector.neck,detector.rpn_head,detector.roi_head,model.projection],lr,
        cfg["training"]["weight_decay"],cfg["training"]["optimizer"],
        {"momentum":cfg["training"].get("momentum",.9)} if cfg["training"]["optimizer"]=="SGD" else {})
    scheduler_cfg=cfg["training"].get("scheduler")
    scheduler=None
    if scheduler_cfg:
        scheduler=getattr(torch.optim.lr_scheduler,scheduler_cfg["type"])(optimizer,**scheduler_cfg.get("args",{}))
    assert_optimizer_excludes(optimizer,[diffusion.vae,diffusion.text_encoder,diffusion.unet,detector.backbone])
    schedule=InjectionStrengthScheduler(cfg["training"].get("warmup_epochs",5),cfg["injection"].get("warmup_start",.1),
                                         cfg["injection"].get("maximum",.5),cfg["injection"].get("ramp_epochs",10))
    prototypes=PrototypeBank(len(cfg["dataset"]["classes"]),cfg["model"].get("embedding_dim",128),cfg["loss"].get("prototype_momentum",.99),device)
    trainer=Stage1Trainer(model,optimizer,schedule,view_builder,cfg["training"].get("warmup_epochs",5),
        {"prompt_detection":cfg["training"].get("lambda_detection_prompted",1.),"js":cfg["training"].get("lambda_js",1.),"pioc":cfg["training"].get("lambda_pioc",1.)},
        cfg.get("roi"),prototypes,cfg["training"].get("mixed_precision",False),device)
    work=Path(args.work_dir); work.mkdir(parents=True,exist_ok=True)
    import yaml
    (work/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    manager=BestCheckpointManager(work,periodic=cfg["training"].get("checkpoint_frequency",0))
    start_epoch=0; global_step=0
    if args.resume:
        state=torch.load(args.resume,map_location=device,weights_only=False)
        model.load_state_dict(state["modules"]["teacher"]); optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"): scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"): trainer.scaler.load_state_dict(state["scaler"])
        global_step=state.get("global_step",0)
        if state.get("prototypes"): prototypes.load_state_dict(state["prototypes"])
        if state.get("prompt_sampler"): prompt_sampler.load_state_dict(state["prompt_sampler"])
        rng=state.get("rng",{})
        if rng.get("torch") is not None: torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda") is not None: torch.cuda.set_rng_state_all(rng["cuda"])
        if rng.get("python") is not None: random.setstate(rng["python"])
        if rng.get("numpy") is not None:
            import numpy as np
            np.random.set_state(rng["numpy"])
        start_epoch=state["epoch"]+1
        manager.best=state.get("best_metric")
    log_fields=["epoch","loss","detection","detection_neutral","detection_prompted","js","pioc_total","pioc_object","pioc_class","pioc_uniformity","pioc_prototype",
        "neutral_loss_rpn_cls","neutral_loss_rpn_bbox","neutral_loss_cls","neutral_loss_bbox",
        "neutral_acc","prompted_loss_rpn_cls","prompted_loss_rpn_bbox","prompted_loss_cls","prompted_loss_bbox","prompted_acc",
        "learning_rate","strength","phase","foreground_rois","background_rois","source_val_map50"]
    with (work/"log.csv").open("a" if start_epoch else "w",newline="") as f, (work/"iterations.jsonl").open("a" if start_epoch else "w") as jf:
        writer=csv.DictWriter(f,fieldnames=log_fields)
        if not start_epoch: writer.writeheader()
        for epoch in range(start_epoch,cfg["training"]["epochs"]):
            model.train(); detector.backbone.eval()
            totals=[]; metrics={}; foreground_count=0; background_count=0
            for iteration,batch in enumerate(train_loader):
                batch["data_samples"]=_samples(batch,device)
                batch["boxes"]=[x.to(device) for x in batch["boxes"]]
                batch["labels"]=[x.to(device) for x in batch["labels"]]
                out=trainer.train_step(batch,epoch); totals.append(float(out["loss"].detach()))
                global_step+=1
                foreground_count+=sum(int(r.is_foreground.sum()) for r in out["roi_sets"])
                background_count+=sum(int((~r.is_foreground).sum()) for r in out["roi_sets"])
                for key,value in out.items():
                    if torch.is_tensor(value) and value.numel()==1: metrics.setdefault(key,[]).append(float(value.detach()))
                jf.write(json.dumps({"epoch":epoch,"iteration":iteration,"phase":out["phase"],
                    "strength":out["strength"],"loss":float(out["loss"].detach()),"views":out["view_metadata"]})+"\n")
                max_iters=args.max_iters or cfg["training"].get("max_iters")
                if max_iters is not None and global_step>=max_iters: break
            max_iters=args.max_iters or cfg["training"].get("max_iters")
            validate=(epoch+1)%max(1,cfg["training"].get("validation_frequency",1))==0 or epoch+1==cfg["training"]["epochs"] or (max_iters is not None and global_step>=max_iters)
            metric=_evaluate(model,diffusion,val_loader,device,diffusion_cfg.get("timestep",100),cfg["seed"],diffusion_cfg.get("neutral_prompt","")) if validate else None
            payload=checkpoint_payload(epoch,{"teacher":model},optimizer,scheduler,prototypes,cfg,metric)
            payload["phase"]="warmup" if epoch<trainer.warmup_epochs else "joint"
            payload["prompt_sampler"]=prompt_sampler.state_dict()
            payload["scaler"]=trainer.scaler.state_dict(); payload["global_step"]=global_step
            manager.save(payload,metric,epoch)
            if scheduler: scheduler.step()
            row={"epoch":epoch,"loss":sum(totals)/max(1,len(totals)),"learning_rate":optimizer.param_groups[0]["lr"],
                 "strength":schedule(epoch),"phase":payload["phase"],"source_val_map50":"" if metric is None else metric,
                 "foreground_rois":foreground_count,"background_rois":background_count}
            for key,values in metrics.items(): row[key]=sum(values)/len(values) if values else 0.
            writer.writerow(row); f.flush(); jf.flush()
            max_iters=args.max_iters or cfg["training"].get("max_iters")
            if max_iters is not None and global_step>=max_iters: break
    diffusion.close()

if __name__=="__main__": main()
