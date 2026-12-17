"""Cheap proxy: does current Lite-NSFE11 kill spatial detail before the mix?

Uses exp05 trained weights + a few HRSID val images. No new training.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

from _paths import ROOT, DATA_ROOT, configure_runtime

configure_runtime()

from ultralytics import YOLO  # noqa: E402
from ultralytics.engine import trainer as yolo_trainer  # noqa: E402
from ultralytics.nn.modules.lite_nsfe11 import LiteNSFE11, space_to_depth  # noqa: E402
from ultralytics.utils import checks as yolo_checks  # noqa: E402

yolo_checks.check_amp = lambda m: True
yolo_trainer.check_amp = lambda m: True

IMG_DIR = DATA_ROOT / "images" / "val"
LBL_DIR = DATA_ROOT / "labels" / "val"
LITE_PT = ROOT / "weights" / "yolo11n-lite-nsfe11-hrsid.pt"
BASE_PT = ROOT / "weights" / "yolo11n-hrsid-baseline.pt"
N_IMGS = 48
IMGSZ = 640
SEED = 0


def hf_energy(x: torch.Tensor) -> torch.Tensor:
    """Mean squared Laplacian (high-frequency) per sample, averaged."""
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    k = kernel.repeat(x.shape[1], 1, 1, 1)
    lap = F.conv2d(x, k, padding=1, groups=x.shape[1])
    return lap.pow(2).mean()


def l2(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean()


def pick_images() -> list[Path]:
    random.seed(SEED)
    files = sorted(IMG_DIR.glob("*.jpg"))
    small = []
    any_ship = []
    for p in files:
        lp = LBL_DIR / (p.stem + ".txt")
        if not lp.exists():
            continue
        lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        any_ship.append(p)
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            w, h = float(parts[3]), float(parts[4])
            if w * h * IMGSZ * IMGSZ <= 32 * 32:
                small.append(p)
                break
    pool = small if len(small) >= N_IMGS else any_ship
    return random.sample(pool, min(N_IMGS, len(pool)))


def load_batch(paths: list[Path], device) -> torch.Tensor:
    xs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((IMGSZ, IMGSZ))
        xs.append(to_tensor(im))
    return torch.stack(xs, 0).to(device)


@torch.no_grad()
def analyze_liten(module: LiteNSFE11, x: torch.Tensor) -> dict:
    spd = space_to_depth(x)
    f_new = module.cv_reduce(spd)
    x_conv, x_id = f_new.split((module.c_partial, f_new.shape[1] - module.c_partial), dim=1)
    spat = module.spatial(x_conv)
    mixed = torch.cat((spat, x_id), 1)
    fused = module.cv_fuse(mixed)
    out = fused + f_new

    w = module.cv_reduce.conv.weight.detach().squeeze(-1).squeeze(-1)  # c2, 4c1
    # linear projection leftover in 4C (ignore BN/SiLU): I - P
    # P = W+ W with W+ = W.T (W W.T)^{-1} for fat-wide W (c2 x 4c1), c2 < 4c1
    c2, c4 = w.shape
    gram = w @ w.T
    try:
        w_pinv = w.T @ torch.linalg.pinv(gram)
    except Exception:
        w_pinv = w.T @ torch.linalg.pinv(gram + 1e-4 * torch.eye(c2, device=w.device))
    spd_lin = spd
    kept = torch.einsum("oc,bchw->bohw", w, spd_lin)
    recon = torch.einsum("co,bohw->bchw", w_pinv, kept)
    leftover = spd_lin - recon

    return {
        "in_ch": x.shape[1],
        "spd_ch": spd.shape[1],
        "out_ch": out.shape[1],
        "c_partial": module.c_partial,
        "hf_in": float(hf_energy(x)),
        "hf_spd": float(hf_energy(spd)),
        "hf_fnew": float(hf_energy(f_new)),
        "hf_out": float(hf_energy(out)),
        "hf_leftover_4c": float(hf_energy(leftover)),
        "l2_spd": float(l2(spd)),
        "l2_leftover": float(l2(leftover)),
        "l2_fnew": float(l2(f_new)),
        "spatial_rel": float((spat - x_conv).abs().mean() / (x_conv.abs().mean() + 1e-8)),
        "fuse_rel": float((fused - mixed).abs().mean() / (mixed.abs().mean() + 1e-8)),
        "residual_vs_out": float(f_new.abs().mean() / (out.abs().mean() + 1e-8)),
        "rank_ratio": float(min(c2, c4) / max(c2, c4)),
    }


@torch.no_grad()
def analyze_stride_conv(conv, x: torch.Tensor) -> dict:
    out = conv(x)
    return {
        "in_ch": x.shape[1],
        "out_ch": out.shape[1],
        "hf_in": float(hf_energy(x)),
        "hf_out": float(hf_energy(out)),
        "l2_in": float(l2(x)),
        "l2_out": float(l2(out)),
    }


def mean_dict(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], (int, float)):
            out[k] = sum(vals) / len(vals)
        else:
            out[k] = vals[0]
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = pick_images()
    print(f"device={device} n_images={len(paths)} (prefer boxes <=32x32)")
    batch = load_batch(paths, device)

    print("\n===== exp05 Lite-NSFE11 trained weights =====")
    lite = YOLO(str(LITE_PT))
    lite.model.to(device).eval()
    p2 = lite.model.model[1]
    p3_mod = lite.model.model[3]
    assert isinstance(p2, LiteNSFE11) and isinstance(p3_mod, LiteNSFE11)

    feats = []

    def hook_stem(module, inp, out):
        feats.append(out.detach())

    h0 = lite.model.model[0].register_forward_hook(hook_stem)
    lite.model(batch)
    h0.remove()
    stem_out = feats[0]

    r2 = analyze_liten(p2, stem_out)
    # P3 input = after C3k2 at layer 2
    feats.clear()

    def hook_c3(module, inp, out):
        feats.append(out.detach())

    h2 = lite.model.model[2].register_forward_hook(hook_c3)
    lite.model(batch)
    h2.remove()
    c3_out = feats[0]
    r3 = analyze_liten(p3_mod, c3_out)

    for name, r in (("P2", r2), ("P3", r3)):
        leftover_frac = r["l2_leftover"] / (r["l2_spd"] + 1e-12)
        hf_keep = r["hf_fnew"] / (r["hf_spd"] + 1e-12)
        print(f"\n{name}  in_ch={r['in_ch']:.0f} spd_ch={r['spd_ch']:.0f} out_ch={r['out_ch']:.0f} mix_ch={r['c_partial']:.0f}")
        print(f"  1x1 linear leftover L2 / SPD L2     = {leftover_frac:.3f}  (1x1 cannot represent this 4C energy)")
        print(f"  leftover HF energy                  = {r['hf_leftover_4c']:.4e}  vs SPD HF {r['hf_spd']:.4e}")
        print(f"  HF after 1x1 / HF of SPD            = {hf_keep:.3f}")
        print(f"  strip change |spat-x_conv|/|x_conv| = {r['spatial_rel']:.3f}")
        print(f"  fuse change                         = {r['fuse_rel']:.3f}")
        print(f"  skip |f_new| / |out|                = {r['residual_vs_out']:.3f}")

    print("\n===== exp04 YOLO11n stride-2 conv at P2/P3 =====")
    base = YOLO(str(BASE_PT))
    base.model.to(device).eval()
    feats.clear()
    h0 = base.model.model[0].register_forward_hook(hook_stem)
    base.model(batch)
    h0.remove()
    stem_b = feats[0]
    s2 = analyze_stride_conv(base.model.model[1], stem_b)
    feats.clear()
    h2 = base.model.model[2].register_forward_hook(hook_c3)
    base.model(batch)
    h2.remove()
    c3_b = feats[0]
    s3 = analyze_stride_conv(base.model.model[3], c3_b)
    for name, s in (("P2", s2), ("P3", s3)):
        print(f"{name} stride2  in_ch={s['in_ch']} out_ch={s['out_ch']}  HF_out/HF_in={s['hf_out']/(s['hf_in']+1e-12):.3f}")



if __name__ == "__main__":
    main()
