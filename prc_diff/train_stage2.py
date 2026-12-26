"""Train a conventional Faster R-CNN student from a frozen Stage 1 teacher."""
import argparse, csv
import json, random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import yaml

from .aggregation import FeatureAggregation
from .config import load_config
from .data import DetectionTransform, detection_collate, ensure_voc_splits
from .dg_data import build_dataset
from .diffusion import SD15FeatureExtractor
from .mmdet_adapter import build_detector, make_data_samples, FasterRCNNHeadAdapter
from .prompts import PromptSampler
from .stage1 import Stage1TrainableModel
from .stage2 import FrozenTeacher, TeacherTargetGenerator, TeacherViewSampler, StudentDetector, Stage2Trainer, StudentPIOCRegularizer
from .prototypes import PrototypeBank
from .training import BestCheckpointManager, seed_everything, assert_optimizer_excludes, checkpoint_payload
from .perturbation import InjectionStrengthScheduler
from .views import Stage2ViewBuilder
from .train_stage1 import _samples, _map50

def _optimizer(student,cfg):
    global_lr=cfg["training"].get("learning_rate")
    scale_cfg=cfg["training"].get("auto_scale_lr",{})
    if scale_cfg.get("enabled",False):
        world_size=torch.distributed.get_world_size() if torch.distributed.is_available() and torch.distributed.is_initialized() else 1
        scale=cfg["training"].get("batch_size",1)*world_size/scale_cfg.get("base_batch_size",16)
    else: scale=1.
    backbone_lr=cfg["student"].get("backbone_learning_rate") or global_lr
    head_lr=cfg["student"].get("student_learning_rate") or global_lr
    projection_lr=cfg["student"].get("projection_learning_rate") or head_lr
    if None in (backbone_lr,head_lr,projection_lr):
        raise ValueError("Set Stage 2 base/student/backbone/projection learning rates from the detector baseline")
    groups=[{"params":[p for p in student.detector.backbone.parameters() if p.requires_grad],"lr":backbone_lr*scale},
            {"params":[p for m in (student.detector.neck,student.detector.rpn_head,student.detector.roi_head)
                       for p in m.parameters() if p.requires_grad],"lr":head_lr*scale},
            {"params":[p for p in student.projection.parameters() if p.requires_grad],"lr":projection_lr*scale}]
    cls=getattr(torch.optim,cfg["training"].get("optimizer","SGD"))
    options={"weight_decay":cfg["training"].get("weight_decay",0.)}
    if cls is torch.optim.SGD: options["momentum"]=cfg["training"].get("momentum",.9)
    return cls(groups,**options)

@torch.no_grad()
def _evaluate_student(student,loader,device):
    student.eval(); predictions=[]; ground_truth=[]; heads=FasterRCNNHeadAdapter(student.detector)
    for batch in loader:
        samples=_samples(batch,device)
        detector_images=[image.float()*255. for image in batch["images"]]
        processed=student.detector.data_preprocessor({"inputs":detector_images,"data_samples":samples},training=False)
        pyramid=student.detector.extract_feat(processed["inputs"])
        outputs=heads.predict(pyramid,processed["data_samples"])
        for out,boxes,labels in zip(outputs,batch["boxes"],batch["labels"]):
            predictions.append({"boxes":out.bboxes.detach().cpu(),"scores":out.scores.detach().cpu(),"labels":out.labels.detach().cpu()})
            ground_truth.append({"boxes":boxes.cpu(),"labels":labels.cpu()})
    return _map50(predictions,ground_truth)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="prc_diff/configs/stage2_mixed.yaml")
    parser.add_argument("--work-dir",default="work_dirs/prc_diff_stage2")
    parser.add_argument("--resume",default=None)
    parser.add_argument("--export-student",action="store_true")
    args=parser.parse_args(); cfg=load_config(args.config); seed_everything(cfg["seed"])
    if not cfg["stage1"].get("checkpoint"): raise ValueError("Set stage1.checkpoint to a selected Stage 1 teacher checkpoint")
    stage1_cfg=load_config(cfg["stage1"].get("config","prc_diff/configs/stage1_default.yaml"))
    if stage1_cfg["dataset"]["classes"] != cfg["dataset"]["classes"]:
        raise ValueError("Stage 1 and Stage 2 class mappings must match exactly")
    if cfg["loss_weights"].get("feature") is None or cfg["loss_weights"].get("object") is None:
        raise ValueError("Set feature/object KD weights from the underlying detector baseline or experimental selection")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform=DetectionTransform(stage1_cfg["dataset"].get("max_size",1024),stage1_cfg["dataset"].get("pad_divisor",64))
    if cfg["dataset"].get("type","voc") == "voc" and cfg["dataset"].get("auto_create_split",True):
        ensure_voc_splits(cfg["dataset"]["root"],cfg["dataset"].get("train_split","train"),
            cfg["dataset"].get("val_split","val"),cfg["dataset"].get("val_fraction",.1),cfg["seed"])
    train_set=build_dataset(cfg,"train",transform)
    val_set=build_dataset(cfg,"val",transform)
    train_loader=DataLoader(train_set,batch_size=cfg["training"].get("batch_size",2),shuffle=True,
        num_workers=cfg["training"].get("workers",0),collate_fn=detection_collate)
    val_loader=DataLoader(val_set,batch_size=1,shuffle=False,num_workers=cfg["training"].get("workers",0),collate_fn=detection_collate)

    # Reconstruct the selected Stage 1 model and load its trainable teacher checkpoint.
    teacher_detector,_=build_detector(stage1_cfg["model"]["detector_config"],device=device,num_classes=len(cfg["dataset"]["classes"]))
    teacher_agg=FeatureAggregation(stage1_cfg["model"]["decoder_channels"],stage1_cfg["model"].get("pyramid_channels",256),
                                   stage1_cfg["model"].get("aggregation_bottleneck_channels",512))
    teacher_model=Stage1TrainableModel(teacher_agg,teacher_detector,stage1_cfg["model"].get("roi_size",7),len(stage1_cfg["dataset"]["classes"]),
        (stage1_cfg["loss"].get("lambda_class",1.),stage1_cfg["loss"].get("lambda_uniformity",1.),stage1_cfg["loss"].get("lambda_prototype",1.)),
        stage1_cfg["model"].get("embedding_dim",128),stage1_cfg["loss"].get("uniformity_t",1.)).to(device)
    teacher_state=torch.load(cfg["stage1"]["checkpoint"],map_location=device,weights_only=False)
    teacher_model.load_state_dict(teacher_state["modules"]["teacher"])
    if teacher_state.get("config",{}).get("mask"):
        stage1_cfg["mask"].update(teacher_state["config"]["mask"])
    frozen_teacher=FrozenTeacher(teacher_model).to(device).eval()
    diffusion_cfg=stage1_cfg["diffusion"]
    diffusion=SD15FeatureExtractor(diffusion_cfg["model_id"],device=device)
    p5,p95=stage1_cfg["mask"]["p5"],stage1_cfg["mask"]["p95"]
    prompts=PromptSampler(diffusion_cfg.get("prompt_count",2),diffusion_cfg.get("prompt_seed",cfg["seed"]),stage1_cfg.get("prompts"),diffusion_cfg.get("neutral_prompt",""),stage1_cfg.get("prompt_combinations"),stage1_cfg.get("prompt_attributes"))
    mode=cfg["view_sampling"]
    timestep=diffusion_cfg.get("timestep",100); timesteps=timestep if isinstance(timestep,list) else [timestep]
    sampler=TeacherViewSampler(mode.get("mode","mixed"),mode.get("p_clean",.25),cfg["seed"],timesteps)
    injection=stage1_cfg["injection"]
    strength_schedule=InjectionStrengthScheduler(stage1_cfg["training"].get("warmup_epochs",5),injection.get("warmup_start",.1),injection.get("maximum",.5),injection.get("ramp_epochs",10))
    view_builder=Stage2ViewBuilder(diffusion,diffusion_cfg.get("neutral_prompt",""),p5,p95,
                                  stage1_cfg["mask"].get("min_value",.3),stage1_cfg["mask"].get("max_value",1.))
    target_generator=TeacherTargetGenerator(teacher_detector,roi_cfg=cfg.get("roi"))

    student_detector,_=build_detector(cfg["student"]["detector_config"],cfg["student"].get("init_checkpoint"),device,num_classes=len(cfg["dataset"]["classes"]))
    student=StudentDetector(student_detector,cfg.get("roi",{}).get("align_size",7),
                            stage1_cfg["model"].get("embedding_dim",128)).to(device)
    optimizer=_optimizer(student,cfg)
    assert_optimizer_excludes(optimizer,[frozen_teacher,teacher_detector,diffusion.vae,diffusion.text_encoder,diffusion.unet])
    contrastive_cfg=cfg.get("contrastive",{})
    student_prototypes=PrototypeBank(len(cfg["dataset"]["classes"]),stage1_cfg["model"].get("embedding_dim",128),
        stage1_cfg["loss"].get("prototype_momentum",.99),device)
    student_pioc=StudentPIOCRegularizer(contrastive_cfg.get("enabled",False),stage1_cfg["loss"].get("lambda_class",1.),
        stage1_cfg["loss"].get("lambda_uniformity",1.),stage1_cfg["loss"].get("lambda_prototype",1.),
        stage1_cfg["loss"].get("uniformity_t",1.),student_prototypes,contrastive_cfg.get("object_weight",1.))
    trainer=Stage2Trainer(frozen_teacher,student,target_generator,optimizer,sampler,prompts,view_builder,cfg,device,strength_schedule,student_pioc)
    scheduler=None
    sched_cfg=cfg["training"].get("scheduler")
    if sched_cfg:
        sched_name=sched_cfg if isinstance(sched_cfg,str) else sched_cfg["type"]
        sched_args={} if isinstance(sched_cfg,str) else sched_cfg
        if sched_name=="linear_warmup_multistep":
            warmup=sched_args.get("warmup_iters",500); start_factor=sched_args.get("warmup_start_factor",.001)
            milestones=set(sched_args.get("milestones",[])); gamma=sched_args.get("gamma",.1)
            def lr_factor(step):
                if step<warmup: return start_factor+(1-start_factor)*step/max(1,warmup)
                return gamma**sum(step>=m for m in milestones)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
        else:
            scheduler=getattr(torch.optim.lr_scheduler,sched_name)(optimizer,**sched_args.get("args",{}))
    work=Path(args.work_dir); work.mkdir(parents=True,exist_ok=True)
    (work/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    manager=BestCheckpointManager(work,periodic=cfg["training"].get("checkpoint_frequency",0))
    start=0; global_step=0
    if args.resume:
        state=torch.load(args.resume,map_location=device,weights_only=False)
        student.load_state_dict(state["student"]); optimizer.load_state_dict(state["optimizer"]); start=state["epoch"]+1
        global_step=state.get("global_step",0)
        if state.get("scaler"): trainer.scaler.load_state_dict(state["scaler"])
        if state.get("prototypes"): student_prototypes.load_state_dict(state["prototypes"])
        if scheduler and state.get("scheduler"): scheduler.load_state_dict(state["scheduler"])
        if state.get("view_sampler"): sampler.load_state_dict(state["view_sampler"])
        if state.get("prompt_sampler"): prompts.load_state_dict(state["prompt_sampler"])
        rng=state.get("rng",{})
        if rng.get("torch") is not None: torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda") is not None: torch.cuda.set_rng_state_all(rng["cuda"])
        if rng.get("python") is not None: random.setstate(rng["python"])
        if rng.get("numpy") is not None:
            import numpy as np
            np.random.set_state(rng["numpy"])
        manager.best=state.get("best_metric")
    with (work/"log.csv").open("a" if start else "w",newline="") as f, (work/"iterations.jsonl").open("a" if start else "w") as jf:
        columns=["epoch","loss","total","detection","correlation","classification_kd","box_kd","contrastive","contrastive_object","contrastive_class","contrastive_uniformity","contrastive_prototype","source_val_map50","view_configs"]
        writer=csv.DictWriter(f,fieldnames=columns)
        if not start: writer.writeheader()
        reached_max_iters=False
        for epoch in range(start,cfg["training"]["epochs"]):
            sums={}; count=0
            for batch in train_loader:
                batch["data_samples"]=_samples(batch,device)
                batch["boxes"]=[x.to(device) for x in batch["boxes"]]; batch["labels"]=[x.to(device) for x in batch["labels"]]
                result=trainer.train_step(batch,epoch); count+=1
                global_step+=1
                if scheduler: scheduler.step()
                for key in ("total","detection","correlation","classification_kd","box_kd","contrastive","contrastive_object","contrastive_class","contrastive_uniformity","contrastive_prototype"):
                    sums[key]=sums.get(key,0.)+float(result[key].detach())
                last_views=result["sampled_views"]
                jf.write(json.dumps({"epoch":epoch,"iteration":count-1,"loss":float(result["total"].detach()),
                    "views":last_views,"contrastive":{key:float(result[key].detach()) for key in
                    ("contrastive_object","contrastive_class","contrastive_uniformity","contrastive_prototype")}})+"\n")
                if global_step>=cfg["training"].get("max_iters",float("inf")):
                    reached_max_iters=True; break
            validate=(epoch+1)%max(1,cfg["training"].get("validation_frequency",1))==0 or epoch+1==cfg["training"]["epochs"] or reached_max_iters
            metric=_evaluate_student(student,val_loader,device) if validate else None
            payload=checkpoint_payload(epoch,{"student":student},optimizer,scheduler,student_prototypes,cfg,metric)
            payload["student"]=student.state_dict(); payload["view_sampler"]=sampler.state_dict(); payload["prompt_sampler"]=prompts.state_dict()
            payload["scaler"]=trainer.scaler.state_dict()
            payload["global_step"]=global_step
            payload["source_val_map50"]=metric
            manager.save(payload,metric,epoch)
            writer.writerow({"epoch":epoch,**{key:sums.get(key,0.)/max(1,count) for key in ("total","detection","correlation","classification_kd","box_kd","contrastive","contrastive_object","contrastive_class","contrastive_uniformity","contrastive_prototype")},
                             "loss":sums.get("total",0.)/max(1,count),"source_val_map50":"" if metric is None else metric,"view_configs":last_views}); f.flush()
            jf.flush()
            if reached_max_iters: break
    if args.export_student:
        selected=work/"best_source_validation.pth"
        selected_state=torch.load(selected,map_location="cpu",weights_only=False) if selected.exists() else {"student":student.state_dict()}
        full=selected_state["student"]
        detector_state={key[len("detector."):]:value for key,value in full.items() if key.startswith("detector.")}
        torch.save({"state_dict":detector_state,"config":cfg["student"]["detector_config"],"classes":cfg["dataset"]["classes"]},work/"student_inference.pth")
    diffusion.close()

if __name__=="__main__": main()
