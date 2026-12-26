"""Convert BDD100K detection JSON to COCO, optionally selecting daytime clear images."""
import argparse
import json
from pathlib import Path
from .dg_data import ROAD, canonical


def convert(records, day_clear=False):
    cats = [{"id": i+1, "name": name} for i, name in enumerate(ROAD)]
    ids = {canonical(c["name"]): c["id"] for c in cats}
    images, annotations = [], []
    for record in records:
        attrs = record.get("attributes", {})
        if day_clear and (attrs.get("timeofday", "").lower() != "daytime" or
                          attrs.get("weather", "").lower() != "clear"):
            continue
        image_id = len(images)+1
        images.append({"id": image_id, "file_name": record["name"]})
        for label in record.get("labels", []):
            category = ids.get(canonical(label["category"]))
            box = label.get("box2d")
            if category is None or not box:
                continue
            x, y, x2, y2 = (box[k] for k in ("x1", "y1", "x2", "y2"))
            if x2 <= x or y2 <= y:
                continue
            annotations.append(dict(id=len(annotations)+1, image_id=image_id,
                category_id=category, bbox=[x,y,x2-x,y2-y], area=(x2-x)*(y2-y), iscrowd=0))
    return dict(images=images, annotations=annotations, categories=cats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--day-clear", action="store_true")
    args = p.parse_args()
    result = convert(json.loads(Path(args.input).read_text(encoding="utf-8")), args.day_clear)
    Path(args.output).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
