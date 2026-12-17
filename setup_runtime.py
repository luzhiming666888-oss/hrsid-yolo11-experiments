"""Prepare an isolated Ultralytics build, adding just Lite-NSFE11 support."""
from importlib.metadata import distribution
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
VERSION = "8.4.118"


def unique_insert(path, original, replacement):
    text = path.read_text(encoding="utf-8")
    if text.count(original) != 1:
        raise ValueError(f"Pinned Ultralytics layout changed: {path.name}")
    path.write_text(text.replace(original, replacement, 1), encoding="utf-8")


def main():
    dist = distribution("ultralytics")
    if dist.version != VERSION:
        raise RuntimeError(f"Expected ultralytics=={VERSION}, found {dist.version}")
    source = Path(dist.locate_file("ultralytics")).resolve()
    dest = ROOT / ".runtime" / "ultralytics"
    if dest.exists():
        raise SystemExit("Runtime already exists. Use a fresh workspace to rebuild.")
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(ROOT / "patches" / "lite_nsfe11.py", dest / "nn" / "modules" / "lite_nsfe11.py")
    imports = dest / "nn" / "modules" / "__init__.py"
    unique_insert(imports, "from .conv import (", "from .lite_nsfe11 import LiteNSFE11\nfrom .conv import (")
    unique_insert(imports, '    "MLP",\n', '    "MLP",\n    "LiteNSFE11",\n')
    tasks = dest / "nn" / "tasks.py"
    unique_insert(tasks, "from ultralytics.nn.modules import (", "from ultralytics.nn.modules import (\n    LiteNSFE11,")
    unique_insert(tasks, "base_modules = frozenset(\n        {\n", "base_modules = frozenset(\n        {\n            LiteNSFE11,\n")
    print("Prepared isolated runtime:", dest)


if __name__ == "__main__":
    main()
