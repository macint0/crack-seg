"""Losses. Cracks are ~2-5% of pixels, so plain BCE is dominated by easy background.

* 'bce'        : plain binary cross-entropy (baseline)
* 'dice_bce'   : soft Dice + BCE   - Dice is a set-overlap loss, insensitive to the imbalance
* 'focal_dice' : focal (gamma=2, alpha=0.75) + soft Dice - focal down-weights easy pixels
* 'mixer_bce_dice' : 0.87 BCE + 0.13 Dice - MixerCSeg's own loss weights (its main.py defaults)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_dice(logits, target, valid, eps=1.0):
    p = torch.sigmoid(logits) * valid
    t = target * valid
    inter = (p * t).sum((1, 2, 3))
    denom = p.sum((1, 2, 3)) + t.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def bce(logits, target, valid):
    l = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (l * valid).sum() / valid.sum().clamp_min(1)


def focal(logits, target, valid, gamma=2.0, alpha=0.75):
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    l = a * (1 - pt) ** gamma * ce
    return (l * valid).sum() / valid.sum().clamp_min(1)


def get_loss(name: str):
    if name == "bce":
        return bce
    if name == "dice_bce":
        return lambda lo, t, v: bce(lo, t, v) + soft_dice(lo, t, v)
    if name == "focal_dice":
        return lambda lo, t, v: 10 * focal(lo, t, v) + soft_dice(lo, t, v)
    if name == "mixer_bce_dice":
        return lambda lo, t, v: 0.87 * bce(lo, t, v) + 0.13 * soft_dice(lo, t, v)
    raise ValueError(name)
