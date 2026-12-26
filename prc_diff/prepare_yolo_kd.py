"""Write a source-only Stage 1 configuration for YOLO distillation."""
import argparse
from pathlib import Path
import yaml
from .config import load_config
from .data import ensure_voc_splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim10k", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    cfg = load_config("prc_diff/configs/stage1_default.yaml")
    cfg["dataset"]["root"] = args.sim10k
    ensure_voc_splits(args.sim10k, seed=cfg["seed"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
