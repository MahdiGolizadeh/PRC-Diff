"""Train a native Ultralytics detector with a frozen PRC-Diff Stage 1 teacher."""
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .data import DetectionTransform, detection_collate
from .dg_data import build_dataset
from .train_stage1 import _samples
from .aggregation import FeatureAggregation
from .diffusion import SD15FeatureExtractor
from .mmdet_adapter import build_detector, FasterRCNNHeadAdapter
from .stage1 import Stage1TrainableModel
from .views import Stage2ViewBuilder
from .training import seed_everything
from .yolo_kd import YoloAdapter, shared_regions, kd_losses, validate_pyramid


def load_teacher(cfg, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("config", {}).get("mask"):
        cfg["mask"].update(state["config"]["mask"])
    m = cfg["model"]
    detector, _ = build_detector(m["detector_config"], device=device,
                                 num_classes=len(cfg["dataset"]["classes"]))
    agg = FeatureAggregation(m["decoder_channels"], m.get("pyramid_channels", 256),
                             m.get("aggregation_bottleneck_channels", 512))
    loss = cfg["loss"]
    teacher = Stage1TrainableModel(agg, detector, m.get("roi_size", 7),
        len(cfg["dataset"]["classes"]),
        tuple(loss.get(k, 1.) for k in ("lambda_class", "lambda_uniformity", "lambda_prototype")),
        m.get("embedding_dim", 128), loss.get("uniformity_t", 1.))
    teacher.load_state_dict(state["modules"]["teacher"])
    return teacher.to(device).eval().requires_grad_(False)


def native_batch(batch, size, device):
    images = []
    for image in batch["images"]:
        h, w = image.shape[-2:]
        if max(h, w) > size:
            raise ValueError("Input exceeds configured square size")
        images.append(F.pad(image, (0, size-w, 0, size-h), value=114/255))
    img = torch.stack(images).to(device)
    boxes = torch.cat(batch["boxes"]).to(device)
    labels = torch.cat(batch["labels"]).to(device)
    indices = torch.cat([torch.full((len(b),), i, dtype=torch.long)
                         for i, b in enumerate(batch["boxes"])]).to(device)
    xywh = torch.cat(((boxes[:, :2]+boxes[:, 2:])/2, boxes[:, 2:]-boxes[:, :2]), 1) / size
    return img, dict(img=img, batch_idx=indices, cls=labels.float().view(-1, 1), bboxes=xywh)


def build_yolo_student(spec, weights, num_classes, device):
    """Build the native detector from its YAML, optionally transferring weights."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    is_yaml = str(spec).lower().endswith((".yaml", ".yml"))
    config = str(spec) if is_yaml else str(spec) + ".yaml"
    template = YOLO(config)
    if template.task != "detect":
        raise ValueError(f"Expected a detection YAML, got task {template.task}")
    model = DetectionModel(copy.deepcopy(template.model.yaml), ch=3, nc=num_classes,
                           verbose=False).to(device)
    # Named models retain the previous pretrained default. Explicit YAMLs
    # initialize from scratch unless weights are supplied.
    initial = weights or (None if is_yaml else str(spec) + ".pt")
    if initial:
        model.load(YOLO(initial).model)
    from ultralytics.cfg import get_cfg
    model.args = get_cfg()
    return model


def export_yolo_student(model, path, epoch):
    """Save an ordinary Ultralytics detection checkpoint after removing hooks."""
    native = copy.deepcopy(model).cpu().float()
    # The training criterion is not needed for prediction.
    if hasattr(native, "criterion"):
        del native.criterion
    torch.save({"model": native, "train_args": {"task": "detect"}, "epoch": epoch,
                "version": __import__("ultralytics").__version__}, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Stage 1 YAML matching teacher")
    p.add_argument("--teacher", required=True)
    p.add_argument("--model", required=True, help="YOLO name such as yolo11m or path to detection YAML")
    p.add_argument("--weights", default=None, help="Optional compatible pretrained .pt checkpoint")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--lambda-f", type=float, default=1.)
    p.add_argument("--lambda-o", type=float, default=1.)
    p.add_argument("--lambda-cd", type=float, default=.1)
    p.add_argument("--temperature", type=float, default=2.)
    p.add_argument("--contrast-temperature", type=float, default=.1)
    p.add_argument("--box-weight", type=float, default=1.)
    args = p.parse_args()
    if args.imgsz % 64 or min(args.temperature, args.contrast_temperature) <= 0:
        p.error("imgsz must be divisible by 64 and temperatures must be positive")
    cfg = load_config(args.config)
    if cfg["model"].get("pyramid_channels", 256) != 256 or cfg["model"].get("roi_size", 7) != 7:
        p.error("YOLO KD requires a 256-channel teacher pyramid and 7x7 RoIs")
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(build_dataset(cfg, "train", DetectionTransform(args.imgsz, 64)),
                        batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=detection_collate)
    teacher = load_teacher(cfg, args.teacher, device)
    diffusion = SD15FeatureExtractor(cfg["diffusion"]["model_id"], device=device)
    mask = cfg["mask"]
    views = Stage2ViewBuilder(diffusion, cfg["diffusion"].get("neutral_prompt", ""),
                             mask["p5"], mask["p95"], mask.get("min_value", .3), mask.get("max_value", 1.))
    heads = FasterRCNNHeadAdapter(teacher.detector)
    model = build_yolo_student(args.model, args.weights, len(cfg["dataset"]["classes"]), device)
    model.names = dict(enumerate(cfg["dataset"]["classes"]))
    captured = []
    def capture_head_inputs(module, inputs):
        captured[:] = list(inputs[0])
    handle = model.model[-1].register_forward_pre_hook(capture_head_inputs)
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))
    if len(captured) != 3:
        raise ValueError("Expected three stride-8/16/32 detection inputs")
    for x, stride in zip(captured, (8, 16, 32)):
        if x.ndim != 4 or tuple(x.shape[-2:]) != (args.imgsz//stride, args.imgsz//stride):
            raise ValueError(f"Expected stride-{stride} neck feature, got {tuple(x.shape)}")
    adapter = YoloAdapter([x.shape[1] for x in captured],
                          cfg["model"].get("embedding_dim", 128)).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters())+list(adapter.parameters()), lr=args.lr)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    step = 0
    try:
        with (work/"loss.jsonl").open("w") as log:
            for epoch in range(args.epochs):
                model.train()
                for batch in loader:
                    # Keep teacher and student on the same square pixel canvas.
                    batch["images"] = [F.pad(x, (0, args.imgsz-x.shape[-1], 0, args.imgsz-x.shape[-2]),
                                            value=114/255) for x in batch["images"]]
                    batch["data_samples"] = _samples(batch, device)
                    batch["boxes"] = [b.to(device) for b in batch["boxes"]]
                    batch["labels"] = [y.to(device) for y in batch["labels"]]
                    img, yolo_batch = native_batch(batch, args.imgsz, device)
                    configs = [dict(clean=True, timestep=int(cfg["diffusion"].get("timestep", 100)))] * len(img)
                    with torch.no_grad():
                        tp = teacher.extract_pyramid(views(batch, configs))[:4]
                        validate_pyramid(tp, [(args.imgsz, args.imgsz)] * len(img), "teacher")
                        proposals = heads.proposals(tp, batch["data_samples"])
                        sets, rois = shared_regions(proposals, batch["boxes"], batch["labels"])
                        tl, td, tf = heads.roi_logits(tp, rois)
                        tz = teacher.projection(tf)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=amp):
                        preds = model(img)
                        native, _ = model.loss(yolo_batch, preds)
                        det = native.sum() / len(img)
                        sp, sf, sz = adapter(captured, rois, [(args.imgsz, args.imgsz)] * len(img))
                        # Frozen teacher head remains differentiable with respect to student RoIs.
                        sl, sd = teacher.detector.roi_head.bbox_head(sf)
                    with torch.autocast(device_type=device.type, enabled=False):
                        losses = kd_losses(sp, tp, sl, tl, sd, td, sz, tz, sets,
                            args.temperature, args.box_weight, args.contrast_temperature)
                        total = det + args.lambda_f*losses["correlation"] + args.lambda_o*(
                            losses["classification"]+losses["box"]) + args.lambda_cd*losses["contrastive"]
                    scaler.scale(total).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(adapter.parameters()), 10.)
                    scaler.step(optimizer)
                    scaler.update()
                    step += 1
                    log.write(json.dumps(dict(epoch=epoch, step=step, total=float(total.detach()),
                        detection=float(det.detach()), **{k: float(v.detach()) for k,v in losses.items()}))+"\n")
                    log.flush()
                    if args.max_steps and step >= args.max_steps:
                        break
                if args.max_steps and step >= args.max_steps:
                    break
    finally:
        handle.remove()
        diffusion.close()
    # Native Ultralytics checkpoint, containing no teacher or adapter.
    export_yolo_student(model, work/"student.pt", epoch)


if __name__ == "__main__":
    main()
