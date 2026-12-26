"""COCO/VOC detection datasets and fixed source-to-target DG protocols."""
import json
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from .data import Sim10KDataset, DetectionTransform

ROAD = ("bicycle", "bus", "car", "motorcycle", "person", "rider", "train", "truck")
VOC = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
       "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
       "pottedplant", "sheep", "sofa", "train", "tvmonitor")

PROTOCOLS = {
    "cross_camera": ("cityscapes", ("bdd_day_clear",), ROAD),
    "adverse_weather": ("cityscapes", ("foggy_cityscapes", "rainy_cityscapes"), ROAD),
    "synthetic_to_real": ("sim10k", ("cityscapes", "bdd100k"), ("car",)),
    "real_to_artistic": ("voc", ("clipart", "comic", "watercolor"), VOC),
    "diverse_weather": ("daytime_sunny", ("night_sunny", "night_rainy", "dusk_rainy", "daytime_foggy"), ROAD),
}

# Dataset exports commonly use these equivalent spellings.
ALIASES = {"motorbike": "motorcycle", "aeroplane": "airplane",
           "diningtable": "dining table", "pottedplant": "potted plant",
           "tvmonitor": "tv", "sofa": "couch"}


def canonical(name):
    name = name.strip().lower()
    return ALIASES.get(name, name)


class CocoDetectionDataset(Dataset):
    """Read COCO xywh boxes with explicit name-based class remapping."""
    def __init__(self, images, annotations, classes, transform=None, required_classes=None):
        self.image_root = Path(images)
        self.transform = transform
        mapping = {canonical(c): i for i, c in enumerate(classes)}
        if len(mapping) != len(classes):
            raise ValueError("Class names must be unique after normalization")
        with open(annotations, encoding="utf-8") as f:
            data = json.load(f)
        categories = {c["id"]: mapping[canonical(c["name"])] for c in data["categories"]
                      if canonical(c["name"]) in mapping}
        required = classes if required_classes is None else required_classes
        found = set(categories.values())
        missing = [c for c in required if mapping[canonical(c)] not in found]
        if missing:
            raise ValueError(f"{annotations}: missing categories {missing}; check label names")
        self.records = {im["id"]: (im["file_name"], []) for im in data["images"]}
        for ann in data["annotations"]:
            if ann["category_id"] not in categories or ann.get("iscrowd", 0) or ann.get("ignore", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w > 0 and h > 0:
                self.records[ann["image_id"]][1].append(([x, y, x+w, y+h], categories[ann["category_id"]]))
        self.ids = list(self.records)
        if not self.ids:
            raise ValueError(f"No images in {annotations}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        filename, objects = self.records[image_id]
        with Image.open(self.image_root / filename) as im:
            image = im.convert("RGB")
        boxes = torch.tensor([o[0] for o in objects], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([o[1] for o in objects], dtype=torch.long)
        if len(boxes):
            boxes[:, 0::2].clamp_(0, image.width)
            boxes[:, 1::2].clamp_(0, image.height)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, labels = boxes[valid], labels[valid]
        sample = dict(image=image, boxes=boxes, labels=labels, image_id=image_id,
                      original_size=(image.height, image.width))
        return self.transform(sample) if self.transform else sample


def build_dataset(cfg, split, transform=None):
    """Build only the requested split. DG manifests must specify each split explicitly."""
    d = cfg["dataset"]
    if d.get("type", "voc") == "voc":
        return Sim10KDataset(d["root"], d.get(f"{split}_split", split), d["classes"], transform=transform)
    if d["type"] != "coco":
        raise ValueError(f"Unknown dataset type {d['type']}")
    spec = d["splits"][split]
    root = Path(d["root"])
    return CocoDetectionDataset(root / spec["images"], root / spec["annotations"], d["classes"], transform)


def protocol_config(base, protocol, root):
    """Return a copy of a stage config configured for one DG experiment."""
    import copy
    cfg = copy.deepcopy(base)
    source, targets, classes = PROTOCOLS[protocol]
    cfg["dataset"] = dict(type="coco", root=str(root), classes=list(classes),
        auto_create_split=False, max_size=512, pad_divisor=64,
        splits={name: dict(images=f"{domain}/images", annotations=f"{domain}/{file}.json")
                for name, domain, file in [
                    ("train", source, "train"), ("val", source, "val"),
                    *((target, target, "test") for target in targets)]})
    return cfg
