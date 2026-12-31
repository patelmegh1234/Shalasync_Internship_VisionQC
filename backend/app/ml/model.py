"""Quantization-friendly Industrial Defect Detector & Segmentation Architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from app.ml.dataset import DEFECT_CLASSES


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EdgeDefectNet(nn.Module):
    """Lightweight Conv-ReLU6 industrial defect detector + binary mask head.

    Input:  (B, 3, 256, 256) normalized float32
    Output:
      - det_grid: (B, 5 + num_classes, 16, 16) [obj_logit, dx, dy, log_w, log_h, cls_logits...]
      - mask_logits: (B, 1, 64, 64) segmentation mask logits
    """

    def __init__(self, num_classes: int = len(DEFECT_CLASSES)) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Stem + 4 downsampling stages (256 -> 128 -> 64 -> 32 -> 16)
        self.stage1 = nn.Sequential(
            ConvBlock(3, 24, stride=2),  # 128
            ConvBlock(24, 24, stride=1),
        )
        self.stage2 = nn.Sequential(
            ConvBlock(24, 48, stride=2),  # 64
            ConvBlock(48, 48, stride=1),
        )
        self.stage3 = nn.Sequential(
            ConvBlock(48, 96, stride=2),  # 32
            ConvBlock(96, 96, stride=1),
        )
        self.stage4 = nn.Sequential(
            ConvBlock(96, 128, stride=2),  # 16
            ConvBlock(128, 128, stride=1),
        )

        # Detection head at 16x16 grid
        self.det_head = nn.Sequential(
            ConvBlock(128, 64, stride=1),
            nn.Conv2d(64, 5 + num_classes, kernel_size=1),
        )

        # Lightweight mask decoder fusing stage2 (64x64) + upsampled stage4 (16->64)
        self.mask_head = nn.Sequential(
            nn.Conv2d(128 + 48, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)  # (B, 64, 64, 64)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)  # (B, 192, 16, 16)

        det_grid = self.det_head(f4)

        f4_up = nn.functional.interpolate(f4, size=f2.shape[2:], mode="bilinear", align_corners=False)
        mask_logits = self.mask_head(torch.cat([f2, f4_up], dim=1))
        return det_grid, mask_logits
