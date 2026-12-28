#!/usr/bin/env python3
"""Check a YOLO detection dataset (train/ and valid/) and print a summary.

Usage: python validate_dataset.py [dataset_root]
Exit code 1 if there are errors (warnings alone exit 0). Never modifies files.
"""
import re
import sys
from pathlib import Path
import yaml


try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required: pip install 'Pillow>=10'")

SPLITS = {"train": "train", "val": "valid"}  # report name -> folder
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SIDE = 0.01  # a box side under 1% of the image (about 6 px at 640) is "tiny"
EPS = 1e-6  # export rounding allowance for box edges


def check_labels(path, num_classes):
    boxes, errors, warnings, seen = 0, [], [], {}

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        return 0, [f"{path}: unreadable label file ({e})"], []

    for n, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        where = f"{path}:{n}"
        boxes += 1

        try:
            if len(parts) != 5:
                raise ValueError
            cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        except ValueError:
            errors.append(f"{where}: malformed row, expected 'class cx cy w h'")
            continue

        if not 0 <= cls < num_classes:
            errors.append(f"{where}: class id {cls} out of range")
        # "not (a <= v <= b)" also rejects NaN
        if not all(0 <= v <= 1 for v in (cx, cy, w, h)):
            errors.append(f"{where}: coordinate outside [0, 1]")
        elif not (w > 0 and h > 0):
            errors.append(f"{where}: width and height must be positive")
        else:
            if any(c - s / 2 < -EPS or c + s / 2 > 1 + EPS for c, s in ((cx, w), (cy, h))):
                errors.append(f"{where}: box extends outside the image")
            if w < MIN_SIDE or h < MIN_SIDE:
                warnings.append(f"{where}: tiny box (w={w:g}, h={h:g})")
        key = tuple(round(v, 6) for v in (cx, cy, w, h))
        if key in seen:
            warnings.append(f"{where}: duplicate box coordinates (same as line {seen[key]})")
        seen.setdefault(key, n)

    return boxes, errors, warnings


    

def validate(dataset_path):
    root = Path(dataset_path)
    print(f"Validating dataset at: {root}")
    classes_file = dataset_path / "data.yaml"
    num_classes = 0
    class_names = []

    errors, warnings, stats = [], [], {}

    with open(classes_file, 'r') as f:
        try:
            classes = yaml.safe_load(f)
            num_classes = classes.get('nc')
            class_names = classes.get('names')
            print(f"Number of classes: {num_classes}")
            print(f"Class names: {class_names}")
        except FileNotFoundError:
            print("File not found")
        except yaml.YAMLError as e:
            print(f"Invalid YAML: {e}")


    for split, folder in SPLITS.items():
        images_dir, labels_dir = root / folder / "images", root / folder / "labels"

        if not (images_dir.is_dir() or labels_dir.is_dir()):
                errors.append(f"{root / folder}: split folder is missing")

        s = stats[split] = dict(images=0, boxes=0, positive=0, negative=0, unlabeled=0)
        images = {}

        for p in sorted(images_dir.glob("*")):
            if p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("."):
                continue
            if p.stem in images:
                errors.append(f"{p}: shares a label file with {images[p.stem].name}")
            images[p.stem] = p
            s["images"] += 1

            try:
                with Image.open(p) as im:
                    im.load()  # full decode; verify() misses truncated JPEGs
            except Exception as e:  # Pillow raises many types on bad files
                errors.append(f"{p}: corrupt image ({e})")

        labels = {p.stem: p for p in sorted(labels_dir.glob("*.txt")) if not p.name.startswith(".")}

        for stem, p in images.items():
            if stem not in labels:
                s["unlabeled"] += 1
                errors.append(f"{p}: no matching label file")

        for stem, p in labels.items():
            if stem not in images:
                errors.append(f"{p}: no matching image")
                continue
            boxes, errs, warns = check_labels(p, num_classes)
            errors += errs
            warnings += warns
            s["boxes"] += boxes
            s["positive" if boxes else "negative"] += 1

        if not any(s["images"] for s in stats.values()):
                errors.append(f"{root}: no images found")

    return stats, errors, warnings

def main():
    dataset_path = Path("/Users/akashbhansali/Desktop/gas-cylinder-dataset/Gas-Cylinders.v2i.yolo26")

    stats, errors, warnings = validate(dataset_path)

    for title, items in (("ERRORS", errors), ("WARNINGS", warnings)):
        if items:
            print(f"{title} ({len(items)})", *items, sep="\n  ", end="\n\n")

    columns = ["images", "boxes", "positive", "negative", "unlabeled"]
    total = {c: sum(s[c] for s in stats.values()) for c in columns}
    print("SUMMARY")
    print(f"{'split':<7}" + "".join(f"{c:>11}" for c in columns))
    for name, s in (*stats.items(), ("total", total)):
        print(f"{name:<7}" + "".join(f"{s[c]:>11}" for c in columns))
    print(f"\n{'FAIL' if errors else 'PASS'}: {len(errors)} errors, {len(warnings)} warnings")
 


if __name__ == "__main__":
    main()




