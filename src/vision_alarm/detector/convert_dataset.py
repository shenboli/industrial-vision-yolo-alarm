"""Convert road/inspection Labelme annotations into YOLO format using 100-frame group split to prevent data leakage."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[3]


def read_annotations(image, annotation):
    """Read rectangle annotations and return normalized boxes and any discarded boxes."""
    data = json.loads(annotation.read_text(encoding="utf-8-sig"))
    width, height = data["imageWidth"], data["imageHeight"]
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {annotation}")
    image_path = data.get("imagePath")
    if image_path and Path(image_path.replace("\\", "/")).name.lower() != image.name.lower():
        raise ValueError(f"imagePath does not match {image.name}: {annotation}")

    boxes, dropped = [], []
    clipped = 0
    for shape in data["shapes"]:
        name = shape["label"]
        if not isinstance(name, str) or not name.strip() or shape.get("shape_type") != "rectangle":
            raise ValueError(f"Expected a named rectangle in {annotation}")
        points = shape["points"]
        if len(points) != 2 or any(len(point) != 2 for point in points):
            raise ValueError(f"Rectangle must have two points in {annotation}")
        (x1, y1), (x2, y2) = points
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"Invalid rectangle coordinates in {annotation}")
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        overflow = max(0, -left, right - width, -top, bottom - height)
        if overflow > 1e-6:
            raise ValueError(f"Rectangle outside image bounds in {annotation}: {points}")
        if overflow:
            clipped += 1
            left, right = max(0, left), min(width, right)
            top, bottom = max(0, top), min(height, bottom)
        if left >= right or top >= bottom:
            dropped.append({"image": image.name, "label": name, "points": points, "reason": "zero area"})
            continue
        boxes.append(
            (
                name,
                (left + right) / (2 * width),
                (top + bottom) / (2 * height),
                (right - left) / width,
                (bottom - top) / height,
            )
        )
    return boxes, dropped, clipped


def convert(source, output, seed=243971, group_size=100):
    """Split consecutive frames into groups, then copy images and write YOLO labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    if group_size < 1:
        raise ValueError("group size must be at least 1")

    images = sorted(source.glob("*.jpg"))
    missing = [image.name for image in images if not image.with_suffix(".json").is_file()]
    missing_set = set(missing)
    paired = [image for image in images if image.name not in missing_set]
    if len(paired) <= 2 * group_size:
        raise ValueError("Need at least three groups of annotated images for train/val/test")
    orphaned = sorted(path.name for path in source.glob("*.json") if not path.with_suffix(".jpg").is_file())
    if orphaned:
        raise ValueError(f"Annotations without matching JPG images: {orphaned[:5]}")

    records, names, dropped, empty = [], set(), [], []
    clipped = 0
    for image in paired:
        boxes, invalid, count = read_annotations(image, image.with_suffix(".json"))
        if not boxes:
            if invalid:
                raise ValueError(f"No valid boxes remain in {image.with_suffix('.json')}; correct the annotation")
            empty.append(image.name)
            continue
        names.update(box[0] for box in boxes)
        names.update(item["label"] for item in invalid)
        records.append((image, boxes))
        dropped.extend(invalid)
        clipped += count
    if not names:
        raise ValueError("No annotated classes found")
    if len(records) <= 2 * group_size:
        raise ValueError("Need at least three groups of annotated images for train/val/test")
    names = sorted(names)
    class_ids = {name: index for index, name in enumerate(names)}

    groups = [records[i : i + group_size] for i in range(0, len(records), group_size)]
    random.Random(seed).shuffle(groups)
    holdout_groups = max(1, round(len(groups) * 0.1))
    splits = {
        "val": groups[:holdout_groups],
        "test": groups[holdout_groups : 2 * holdout_groups],
        "train": groups[2 * holdout_groups :],
    }

    output.mkdir(parents=True)
    counts, box_counts = {}, {}
    for split, split_groups in splits.items():
        images_dir, labels_dir = output / "images" / split, output / "labels" / split
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        counts[split], box_counts[split] = 0, Counter()
        for group in split_groups:
            for image, boxes in group:
                shutil.copy2(image, images_dir / image.name)
                lines = [
                    f"{class_ids[name]} " + " ".join(f"{value:.8f}" for value in coords)
                    for name, *coords in boxes
                ]
                (labels_dir / f"{image.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                counts[split] += 1
                box_counts[split].update(box[0] for box in boxes)

    yaml = ["train: images/train", "val: images/val", "test: images/test", f"nc: {len(names)}", "names:"]
    yaml.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(names))
    (output / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    report = {
        "source": str(source),
        "seed": seed,
        "group_size": group_size,
        "image_counts": counts,
        "classes": names,
        "box_counts": {split: dict(counter) for split, counter in box_counts.items()},
        "unannotated_images_excluded": missing,
        "empty_annotations_excluded": empty,
        "clipped_rounding_errors": clipped,
        "discarded_boxes": dropped,
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Dataset: {output}")
    print(f"Images: {counts}; classes: {len(names)}; excluded without JSON: {len(missing)}")


def main():
    parser = argparse.ArgumentParser(description="Convert Labelme annotations to YOLO detection format")
    parser.add_argument("--source", type=Path, default=ROOT / "loaddata")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "road_yolo")
    parser.add_argument("--seed", type=int, default=243971)
    parser.add_argument("--group-size", type=int, default=100, help="consecutive frames per split group")
    args = parser.parse_args()
    convert(args.source, args.output, args.seed, args.group_size)


if __name__ == "__main__":
    main()
