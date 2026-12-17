# SPDX-License-Identifier: AGPL-3.0-only
"""Lite-NSFE11: lossless shallow downsample for YOLO11n.

Research question: how to cut compute without stride-2 conv destroying SAR small-ship cues.

Default (late_compress=False, exp05 semantics)
    Space-to-Depth (keep every pixel in channels)
    -> 1x1 compress 4C -> C
    -> strip (or DW) conv on ~1/4 channels; remaining channels identity
    -> 1x1 fuse + residual on the compressed map

late_compress=True (exp06)
    Space-to-Depth
    -> strip (or DW) on ~1/4 of the 4C map
    -> 1x1 compress 4C -> C
    -> 1x1 fuse + residual on the compressed map

Use this to replace YOLO11n backbone stride-2 Conv at P2/P3 only; keep C3k2 after it.
"""

from __future__ import annotations

import torch
from torch import nn

from .conv import Conv


def space_to_depth(x: torch.Tensor) -> torch.Tensor:
    """Rearrange 2x2 neighborhoods into 4x channels. Spatial size becomes H/2, W/2."""
    return torch.cat(
        (
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2],
        ),
        1,
    )


class LiteNSFE11(nn.Module):
    """Non-stride downsample: SPD + partial-channel mix + 1x1 + residual.

    Args:
        c1: input channels
        c2: output channels (after YOLO width scaling)
        k: strip kernel length (ignored when mix='dw')
        n_div: only 1/n_div channels get spatial conv (default 4 -> 1/4)
        mix: 'strip' (orthogonal 1-D convs) or 'dw' (3x3 depthwise)
        late_compress: if False, compress 4C->C before mix (exp05).
            if True, mix on 4C then compress (exp06).
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 7,
        n_div: int = 4,
        mix: str = "strip",
        late_compress: bool = False,
    ):
        super().__init__()
        if mix not in {"strip", "dw"}:
            raise ValueError(f"mix must be 'strip' or 'dw', got {mix}")
        self.mix = mix
        self.late_compress = bool(late_compress)
        self.cv_reduce = Conv(c1 * 4, c2, k=1, s=1)
        mix_in = c1 * 4 if self.late_compress else c2
        self.c_partial = max(mix_in // n_div, 1)
        if self.c_partial >= mix_in:
            self.c_partial = max(mix_in // 2, 1)
        if mix == "strip":
            p = k // 2
            self.spatial = nn.Sequential(
                nn.Conv2d(self.c_partial, self.c_partial, kernel_size=(1, k), padding=(0, p), bias=False),
                nn.Conv2d(self.c_partial, self.c_partial, kernel_size=(k, 1), padding=(p, 0), bias=False),
                nn.BatchNorm2d(self.c_partial),
                nn.SiLU(),
            )
        else:
            self.spatial = nn.Sequential(
                nn.Conv2d(
                    self.c_partial,
                    self.c_partial,
                    kernel_size=3,
                    padding=1,
                    groups=self.c_partial,
                    bias=False,
                ),
                nn.BatchNorm2d(self.c_partial),
                nn.SiLU(),
            )
        self.cv_fuse = Conv(c2, c2, k=1, s=1)

    def _mix_partial(self, feat: torch.Tensor) -> torch.Tensor:
        x_conv, x_id = feat.split((self.c_partial, feat.shape[1] - self.c_partial), dim=1)
        return torch.cat((self.spatial(x_conv), x_id), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spd = space_to_depth(x)
        # The original exp05 early-compress checkpoint predates this field.
        if getattr(self, "late_compress", False):
            f_new = self.cv_reduce(self._mix_partial(spd))
            return self.cv_fuse(f_new) + f_new
        f_new = self.cv_reduce(spd)
        mixed = self._mix_partial(f_new)
        return self.cv_fuse(mixed) + f_new
