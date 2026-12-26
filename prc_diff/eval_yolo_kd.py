"""Evaluate an exported native YOLO student on BDD100K car annotations."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from .data import DetectionTransform, detection_collate
from .dg_data import CocoDetectionDataset
from .train_stage1 import _map50
from .train_yolo_kd import native_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--annotations", required=True, help="COCO JSON from convert_bdd")
    p.add_argument("--output", required=True)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    from ultralytics import YOLO
    dataset = CocoDetectionDataset(args.images, args.annotations, ["car"], DetectionTransform(args.imgsz, 64))
    if args.limit:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    model = YOLO(args.weights)
    predictions, truth = [], []
    for batch in DataLoader(dataset, batch_size=1, collate_fn=detection_collate):
        image, _ = native_batch(batch, args.imgsz, "cpu")
        result = model.predict(image, imgsz=args.imgsz, conf=.001, verbose=False)[0]
        boxes = result.boxes
        predictions.append(dict(boxes=boxes.xyxy.cpu(), scores=boxes.conf.cpu(), labels=boxes.cls.long().cpu()))
        truth.append(dict(boxes=batch["boxes"][0], labels=batch["labels"][0]))
    metrics = dict(car_map50_voc11=_map50(predictions, truth), images=len(truth))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
