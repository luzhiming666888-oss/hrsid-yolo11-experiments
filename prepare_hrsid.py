"""Convert the official extracted HRSID JPG archive into YOLO bounding boxes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from _paths import DATA_ROOT

SPECS = (("train2017.json", "train", 3642), ("test2017.json", "val", 1962))


def prepare(extracted, output):
    images = extracted / "JPEGImages"
    if output.exists():
        raise FileExistsError(f"Use a new output directory (existing data are never overwritten): {output}")
    plans = []
    for name, split, expected in SPECS:
        coco = json.loads((extracted / "annotations" / name).read_text(encoding="utf-8"))
        annotations = defaultdict(list)
        for entry in coco["annotations"]:
            annotations[entry["image_id"]].append(entry["bbox"])
        rows = []
        seen = set()
        for record in coco["images"]:
            filename = Path(record["file_name"]).name
            stem = Path(filename).stem
            src = images / filename
            if not src.is_file() or stem in seen:
                raise ValueError(f"Missing or duplicated image: {filename}")
            seen.add(stem)
            w, h = float(record["width"]), float(record["height"])
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid dimensions for {filename}")
            lines = [
                f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                for x, y, bw, bh in annotations[record["id"]] if bw > 0 and bh > 0
            ]
            rows.append((src, stem, "\n".join(lines) + "\n" if lines else ""))
        if len(rows) != expected:
            raise ValueError(f"{split}: expected {expected} official HRSID images, got {len(rows)}")
        plans.append((split, rows))
    for split, rows in plans:
        img_dir, label_dir = output / "images" / split, output / "labels" / split
        img_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for src, stem, contents in rows:
            shutil.copyfile(src, img_dir / src.name)
            (label_dir / f"{stem}.txt").write_text(contents, encoding="utf-8")
        print(f"{split}: {len(rows)} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extracted", type=Path, help="Directory with JPEGImages and annotations")
    parser.add_argument("--out", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    prepare(args.extracted.resolve(), args.out.resolve())
