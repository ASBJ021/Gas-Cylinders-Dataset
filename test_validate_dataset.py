"""Self-check: build a broken dataset and assert every check fires. Run: python test_validate_dataset.py"""
import tempfile
from pathlib import Path

from PIL import Image

from validate_dataset import validate

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "data.yaml").write_text("nc: 1\n")
    for folder in ("train", "valid"):
        (root / folder / "images").mkdir(parents=True)
        (root / folder / "labels").mkdir()

    def add(name, label, folder="train"):
        Image.new("RGB", (64, 64), "red").save(root / folder / "images" / f"{name}.jpg")
        if label is not None:
            (root / folder / "labels" / f"{name}.txt").write_text(label)

    add("good.rf.abc", "0 0.5 0.5 0.2 0.2")
    add("negative", "", "valid")
    add("unlabeled", None)
    add("range", "0 1.2 0.5 0.1 0.1\n0 nan 0.5 0.1 0.1")
    add("zero", "0 0.5 0.5 0 0.1")
    add("edge", "0 0.95 0.5 0.2 0.2")
    add("malformed", "0 0.5 0.5\n3 0.5 0.5 0.1 0.1")
    add("warn", "0 0.5 0.5 0.001 0.1\n0 0.3 0.3 0.1 0.1\n0 0.3 0.3 0.1 0.1")
    add("corrupt", "")
    jpg = root / "train/images/corrupt.jpg"
    jpg.write_bytes(jpg.read_bytes()[:-40])
    (root / "train/labels/orphan.txt").write_text("")

    stats, errors, warnings = validate(root)
    for expected in ("no matching label", "no matching image", "outside [0, 1]", "must be positive",
                     "extends outside", "malformed row", "class id 3", "corrupt image"):
        assert any(expected in e for e in errors), expected
    assert sum("outside [0, 1]" in e for e in errors) == 2  # 1.2 and NaN
    assert not any("good.rf" in m or "negative" in m for m in errors + warnings)
    assert any("tiny box" in w for w in warnings)
    assert any("duplicate box" in w for w in warnings)
    assert stats["val"] == dict(images=1, boxes=0, positive=0, negative=1, unlabeled=0)
    assert stats["train"]["unlabeled"] == 1

print("OK")
