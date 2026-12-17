"""Build the fixed HRSID gate split (seed=0, 25% of training images)."""
import hashlib
from pathlib import Path
import random

from _paths import DATA_ROOT, SPLIT_LIST
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def selected_files(dataset_root=DATA_ROOT):
    train = Path(dataset_root) / "images" / "train"
    files = sorted(
        (p for p in train.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT),
        key=lambda p: p.name.lower(),  # match Windows Path sorting in original
    )
    if len(files) != 3642:
        raise ValueError(f"Expected 3,642 official training images, found {len(files)}")
    random.Random(0).shuffle(files)
    return sorted(files[:round(len(files) * 0.25)], key=lambda p: p.name)


def main():
    files = selected_files()
    SPLIT_LIST.parent.mkdir(exist_ok=True)
    SPLIT_LIST.write_text("\n".join(p.resolve().as_posix() for p in files) + "\n", encoding="utf-8")
    digest = hashlib.sha256("\n".join(p.name for p in files).encode()).hexdigest()
    print(f"Selected {len(files)} images; SHA256 of newline-separated basenames: {digest}")


if __name__ == "__main__":
    main()
