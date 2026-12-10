"""SIM10K/VOC data loading and geometry-preserving preprocessing."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
from torch.utils.data import Dataset
from PIL import Image


def parse_voc_annotation(path: str | Path, class_to_label: Mapping[str, int]):
    root = ET.parse(path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in class_to_label:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        # VOC coordinates are one-based inclusive; convert to zero-based xyxy.
        x1, y1, x2, y2 = (float(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append([x1 - 1, y1 - 1, x2, y2])
        labels.append(class_to_label[name])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.long)


class Sim10KDataset(Dataset):
    """VOC-style SIM10K dataset; class IDs are zero-based for this package."""
    def __init__(self, root: str | Path, split: str = "train", classes: Sequence[str] = ("car",),
                 image_set_dir: str = "ImageSets/Main", image_dir: str = "JPEGImages",
                 annotation_dir: str = "Annotations", transform: Callable | None = None,
                 parser: Callable = parse_voc_annotation):
        self.root = Path(root)
        self.class_to_label = {name: i for i, name in enumerate(classes)}
        self.transform, self.parser = transform, parser
        split_file = self.root / image_set_dir / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"SIM10K split file not found: {split_file}")
        self.ids = [line.strip().split()[0] for line in split_file.read_text().splitlines() if line.strip()]
        self.image_dir, self.annotation_dir = self.root / image_dir, self.root / annotation_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_path = self.image_dir / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = self.image_dir / f"{image_id}.png"
        image = Image.open(image_path).convert("RGB")
        original_size = (image.height, image.width)
        boxes, labels = self.parser(self.annotation_dir / f"{image_id}.xml", self.class_to_label)
        sample = {"image": image, "boxes": boxes, "labels": labels, "image_id": image_id,
                  "original_size": original_size}
        return self.transform(sample) if self.transform else sample


class DetectionTransform:
    """Resize (optional), convert to [0,1] RGB and pad H/W to a multiple of 64."""
    def __init__(self, max_size: int | None = None, pad_divisor: int = 64):
        self.max_size, self.pad_divisor = max_size, pad_divisor

    def __call__(self, sample):
        image, boxes = sample["image"], sample["boxes"].clone()
        h, w = image.height, image.width
        scale = min(1.0, self.max_size / max(h, w)) if self.max_size else 1.0
        if scale != 1:
            nh, nw = round(h * scale), round(w * scale)
            image = image.resize((nw, nh), Image.Resampling.BILINEAR)
            boxes *= scale
            h, w = nh, nw
        pixels = torch.from_numpy(__import__("numpy").array(image).copy()).permute(2, 0, 1).float() / 255
        ph = (self.pad_divisor - h % self.pad_divisor) % self.pad_divisor
        pw = (self.pad_divisor - w % self.pad_divisor) % self.pad_divisor
        pixels = torch.nn.functional.pad(pixels, (0, pw, 0, ph))
        return {**sample, "image": pixels, "boxes": boxes, "scale": scale,
                "resized_size": (h, w), "pad_size": (ph, pw)}

def ensure_voc_splits(root: str | Path, train_split="train", val_split="val", val_fraction=.1, seed=17,
                      annotation_dir="Annotations", image_dir="JPEGImages", image_set_dir="ImageSets/Main"):
    """Keep existing official splits or create a deterministic held-out source split.

    This can create split files only when XML annotations exist; images alone
    are insufficient for the supervised method.
    """
    root=Path(root); split_dir=root/image_set_dir
    train_file=split_dir/f"{train_split}.txt"; val_file=split_dir/f"{val_split}.txt"
    if train_file.is_file() and val_file.is_file(): return train_file,val_file
    annotation_root=root/annotation_dir
    if not annotation_root.is_dir():
        raise FileNotFoundError(f"SIM10K XML annotations required at {annotation_root}; image-only archives cannot train the detector")
    ids=[]
    for annotation in sorted(annotation_root.glob("*.xml")):
        image_id=annotation.stem
        if any((root/image_dir/f"{image_id}{suffix}").is_file() for suffix in (".jpg",".jpeg",".png")):
            ids.append(image_id)
    if len(ids)<2: raise ValueError(f"Need at least two annotated images with matching files in {root/image_dir}")
    import random
    random.Random(seed).shuffle(ids)
    val_count=max(1,min(len(ids)-1,round(len(ids)*val_fraction)))
    split_dir.mkdir(parents=True,exist_ok=True)
    val_file.write_text("".join(f"{x}\n" for x in sorted(ids[:val_count])))
    train_file.write_text("".join(f"{x}\n" for x in sorted(ids[val_count:])))
    return train_file,val_file


def detection_collate(batch):
    return {"images": [x["image"] for x in batch], "boxes": [x["boxes"] for x in batch],
            "labels": [x["labels"] for x in batch], "image_ids": [x["image_id"] for x in batch],
            "original_sizes": [x["original_size"] for x in batch],
            "metadata": [{k: x[k] for k in ("scale", "resized_size", "pad_size") if k in x} for x in batch]}
