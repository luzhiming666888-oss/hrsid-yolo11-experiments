"""Smoke: LiteNSFE11 late_compress flag, yaml parse, params, dummy forward."""
from __future__ import annotations

import torch

from _paths import ROOT, configure_runtime

configure_runtime()

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules.lite_nsfe11 import LiteNSFE11  # noqa: E402


def _nparams(m) -> int:
    return sum(p.numel() for p in m.parameters())


def main() -> None:
    x = torch.randn(2, 16, 80, 80)
    early = LiteNSFE11(16, 32, late_compress=False)
    late = LiteNSFE11(16, 32, late_compress=True)
    y0, y1 = early(x), late(x)
    assert y0.shape == y1.shape == (2, 32, 40, 40), (y0.shape, y1.shape)
    assert not early.late_compress and late.late_compress
    assert early.c_partial == 8, early.c_partial  # mix on C=32
    assert late.c_partial == 16, late.c_partial  # mix on 4C=64
    print(f"block early params={_nparams(early)} late params={_nparams(late)}")

    cfgs = {
        "y11": ROOT / "yolo11n.yaml",
        "lite": ROOT / "yolo11n-lite-nsfe11.yaml",
        "late": ROOT / "yolo11n-lite-nsfe11-late.yaml",
    }
    dummy = torch.randn(1, 3, 640, 640)
    for name, cfg in cfgs.items():
        model = YOLO(str(cfg))
        n = _nparams(model.model)
        flags = [
            m.late_compress
            for m in model.model.modules()
            if isinstance(m, LiteNSFE11)
        ]
        with torch.no_grad():
            out = model.model(dummy)
        print(f"{name}: params={n} ({n / 1e6:.4f}M) lite_flags={flags} out_type={type(out).__name__}")
        if name == "lite":
            assert flags and all(f is False for f in flags), flags
        if name == "late":
            assert flags and all(f is True for f in flags), flags
            assert len(flags) == 2, flags
    print("smoke_ok")


if __name__ == "__main__":
    main()
