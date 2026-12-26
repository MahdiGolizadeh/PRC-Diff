"""Evaluate an exported PRC-Diff student on a named DG split."""
import argparse
import json
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader, Subset
from .config import load_config
from .data import DetectionTransform, detection_collate
from .dg_data import build_dataset
from .mmdet_adapter import build_detector
from .train_stage2 import _evaluate_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Generated Stage 2 YAML")
    parser.add_argument("--checkpoint", required=True, help="student_inference.pth")
    parser.add_argument("--split", required=True, help="Target name or val")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test image limit")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.split == "train":
        parser.error("Use val or a target split for evaluation")
    d = cfg["dataset"]
    dataset = build_dataset(cfg, args.split, DetectionTransform(d.get("max_size"), d.get("pad_divisor", 64)))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=detection_collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state.get("classes", d["classes"]) != d["classes"]:
        raise ValueError("Checkpoint and dataset class order differ")
    detector, _ = build_detector(cfg["student"]["detector_config"], device=device, num_classes=len(d["classes"]))
    detector.load_state_dict(state["state_dict"], strict=True)
    metric = _evaluate_student(SimpleNamespace(detector=detector), loader, device)
    result = dict(split=args.split, images=len(dataset), classes=d["classes"], voc_11point_map50=metric)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
