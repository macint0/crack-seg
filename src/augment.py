"""Standard (non-synthetic) training augmentation, kept separate from synthetic cracks
(src/synth_cracks.py) so the two effects can be measured independently.

Each transform is toggleable through AugConfig; `--aug` on train_unet.py takes 'none', 'default'
or a comma list such as 'rotate=0,noise=0'.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AugConfig:
    flip: bool = True          # h/v flips + 90-degree rotations (dihedral group)
    rotate: bool = True        # arbitrary-angle rotation
    rotate_p: float = 0.3
    brightness: bool = True    # brightness / contrast jitter
    brightness_p: float = 0.8
    noise: bool = True         # additive Gaussian noise
    noise_p: float = 0.3
    noise_sigma: float = 8.0   # max sigma in grey levels
    blur: bool = True          # mild defocus
    blur_p: float = 0.15

    def to_dict(self) -> dict:
        return asdict(self)


NO_AUG = AugConfig(flip=False, rotate=False, brightness=False, noise=False, blur=False)
DEFAULT_AUG = AugConfig()


def parse_aug(spec: str) -> AugConfig:
    if spec in ("none", ""):
        return NO_AUG
    if spec == "default":
        return DEFAULT_AUG
    kw = {}
    for item in spec.split(","):
        k, v = (s.strip() for s in item.split("="))
        kw[k] = v.lower() in ("1", "true", "on") if k in ("flip", "rotate", "brightness", "noise", "blur") else float(v)
    return AugConfig(**kw)


def random_crop(img: np.ndarray, mask: np.ndarray, size: tuple[int, int], crack_bias: float = 0.7):
    """Random crop; with prob `crack_bias` centre it on a crack pixel (cracks are rare)."""
    h, w = mask.shape
    ch, cw = size
    if h < ch or w < cw:
        ph, pw = max(0, ch - h), max(0, cw - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        mask = cv2.copyMakeBorder(mask.astype(np.uint8), 0, ph, 0, pw, cv2.BORDER_REFLECT_101).astype(bool)
        h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) and random.random() < crack_bias:
        i = random.randrange(len(ys))
        y0 = int(np.clip(ys[i] - ch // 2, 0, h - ch))
        x0 = int(np.clip(xs[i] - cw // 2, 0, w - cw))
    else:
        y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
    return img[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]


def _rotate(img, mask, angle):
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return img, m > 127


def augment(img: np.ndarray, mask: np.ndarray, cfg: AugConfig = DEFAULT_AUG):
    if cfg.flip:
        k = random.randint(0, 3)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        if random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
    if cfg.rotate and random.random() < cfg.rotate_p:
        img, mask = _rotate(img, mask, random.uniform(-45, 45))
    if cfg.brightness and random.random() < cfg.brightness_p:
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.75, 1.25), beta=random.uniform(-25, 25))
    if cfg.blur and random.random() < cfg.blur_p:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if cfg.noise and random.random() < cfg.noise_p:
        sigma = random.uniform(2, cfg.noise_sigma)
        img = np.clip(img.astype(np.float32) + np.random.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    return img, mask
