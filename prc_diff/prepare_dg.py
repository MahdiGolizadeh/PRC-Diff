"""Generate paired PRC-Diff configs for a fixed DG protocol."""
import argparse
from pathlib import Path
import yaml
from .config import load_config
from .dg_data import PROTOCOLS, protocol_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    s1 = protocol_config(load_config("prc_diff/configs/stage1_default.yaml"), args.protocol, args.data_root)
    s2 = protocol_config(load_config("prc_diff/configs/stage2_mixed.yaml"), args.protocol, args.data_root)
    s1["training"]["batch_size"] = s2["training"]["batch_size"] = 1
    s1["training"]["workers"] = s2["training"]["workers"] = 2
    if args.max_iters is not None:
        if args.max_iters < 1:
            parser.error("--max-iters must be positive")
        s1["training"]["max_iters"] = s2["training"]["max_iters"] = args.max_iters
    else:
        s1["training"]["max_iters"] = s2["training"]["max_iters"] = 20000
    s2["stage1"]["config"] = str(out / "stage1.yaml")
    s2["stage1"]["checkpoint"] = args.teacher_checkpoint
    # Explicit starting rates for the existing R101 student optimizer.
    s2["student"].update(student_learning_rate=0.02, backbone_learning_rate=0.002,
                         projection_learning_rate=0.02)
    for name, cfg in (("stage1.yaml", s1), ("stage2.yaml", s2)):
        (out / name).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
