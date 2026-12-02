"""Segmentation models.

* 'unet'          : vanilla U-Net (Ronneberger et al. 2015) trained from scratch - the BASELINE
* 'resnet34'      : U-Net decoder on an ImageNet-pretrained ResNet34 encoder (adjustment a)
* 'resnet34_rand' : same architecture, random init (control: separates "architecture" from "pretraining")
* 'mixercseg'     : MixerCSeg (Zhao et al., CVPR 2026) from its official code, trained from scratch on our
                    split (benchmark; see mixercseg_wrap.py - needs a CUDA VM)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]           # 32 64 128 256 512
        self.downs = nn.ModuleList([DoubleConv(in_ch, chs[0])] + [DoubleConv(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


def build_model(arch: str) -> nn.Module:
    if arch == "unet":
        return UNet()
    if arch == "mixercseg":
        from .mixercseg_wrap import build_mixercseg

        return build_mixercseg()
    import segmentation_models_pytorch as smp

    if arch == "resnet34":
        return smp.Unet("resnet34", encoder_weights="imagenet", classes=1)
    if arch == "resnet34_rand":
        return smp.Unet("resnet34", encoder_weights=None, classes=1)
    raise ValueError(arch)


def n_params(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6
