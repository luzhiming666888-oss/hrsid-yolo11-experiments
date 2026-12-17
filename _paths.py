from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
DATA_ROOT = Path(os.environ.get("HRSID_DATA_ROOT", ROOT / "data" / "HRSID-yolo")).expanduser().resolve()
SPLIT_DIR = ROOT / "splits"
CONFIG_DIR = ROOT / ".local-config"
SPLIT_LIST = SPLIT_DIR / "train_frac25_seed0.txt"


def configure_runtime():
    if not (RUNTIME / "ultralytics" / "nn" / "modules" / "lite_nsfe11.py").is_file():
        raise SystemExit("Run python setup_runtime.py in this environment first.")
    (ROOT / ".ultralytics").mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    sys.path.insert(0, str(RUNTIME))


def write_data_config(dataset_root=DATA_ROOT, gate=False):
    dataset_root = Path(dataset_root).resolve()
    for rel in ("images/train", "images/val", "labels/train", "labels/val"):
        if not (dataset_root / rel).is_dir():
            raise FileNotFoundError(f"Missing HRSID directory: {dataset_root / rel}")
    if gate:
        if not SPLIT_LIST.is_file():
            raise FileNotFoundError("Run python make_split.py first.")
        if any(not Path(x).is_file() or Path(x).parent != dataset_root / "images" / "train"
               for x in SPLIT_LIST.read_text(encoding="utf-8").splitlines()):
            raise ValueError("Gate split is stale or points to a different dataset; rerun make_split.py.")
    CONFIG_DIR.mkdir(exist_ok=True)
    path = CONFIG_DIR / ("hrsid_gate.yaml" if gate else "hrsid.yaml")
    train = SPLIT_LIST.as_posix() if gate else "images/train"
    path.write_text(
        f"path: {json.dumps(dataset_root.as_posix(), ensure_ascii=False)}\n"
        f"train: {json.dumps(train, ensure_ascii=False)}\n"
        "val: images/val\nnc: 1\nnames:\n  0: ship\n", encoding="utf-8")
    return path
