"""Evaluate one packaged checkpoint on the official HRSID validation fold."""
import argparse
import hashlib
import json
from pathlib import Path

from _paths import ROOT, configure_runtime, write_data_config

WEIGHTS = ROOT / "weights"


def main():
    entries = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=sorted(entries))
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    entry = entries[args.run]
    file = WEIGHTS / entry["file"]
    if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
        raise SystemExit("Missing checkpoint or unexpected SHA256; only the documented release files are loaded.")
    data = write_data_config()
    configure_runtime()
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import _SafeLoad
    if not hasattr(torch.serialization, "safe_globals") or not _SafeLoad.restricted():
        raise RuntimeError("Enable restricted checkpoint loading (PyTorch >= 2.5 and ULTRALYTICS_SAFE_LOAD=1).")
    model = YOLO(str(file))
    values = model.val(
        data=str(data), imgsz=640, batch=16, device=args.device,
        workers=args.workers, plots=False, project=str(ROOT / "runs" / "validation"), name=args.run,
    )
    print(json.dumps({"mAP50": float(values.box.map50), "mAP50-95": float(values.box.map)}, indent=2))


if __name__ == "__main__":
    main()
