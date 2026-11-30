"""Shared, toggleable preprocessing used by every method (classical, U-Net, SAM).

Three independent stages, each can be switched off for ablations:

1. illumination flattening  - remove slow shading/vignetting so a global threshold works
     'median'  : I - medianBlur(I, k) + mean     (background = large median)
     'closing' : I - close(I, disk)   + mean     (equivalently mean - black-hat)
2. denoising                - 'median' (salt/pepper, keeps edges) or 'bilateral' (edge-preserving smoothing)
3. CLAHE                    - local contrast equalisation so faint hairline cracks gain contrast

Colour images are processed on the L channel of CIELAB, so hue is preserved for models
that expect RGB. Everything is uint8 in / uint8 out.

    from src.preprocess import PreprocessConfig, preprocess
    cfg = PreprocessConfig(flatten="median", denoise="bilateral", clahe=True)
    out = preprocess(img_bgr, cfg)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional

import cv2
import numpy as np

Flatten = Optional[Literal["median", "closing"]]
Denoise = Optional[Literal["median", "bilateral"]]


@dataclass(frozen=True)
class PreprocessConfig:
    flatten: Flatten = "median"
    flatten_ksize: int = 41          # odd; should be clearly wider than the widest crack
    denoise: Denoise = "median"
    median_ksize: int = 3
    bilateral_d: int = 7
    bilateral_sigma_color: float = 30.0
    bilateral_sigma_space: float = 7.0
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8

    @property
    def name(self) -> str:
        parts = [self.flatten or "noflat", self.denoise or "nodenoise", "clahe" if self.clahe else "noclahe"]
        return "+".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


NONE = PreprocessConfig(flatten=None, denoise=None, clahe=False)
DEFAULT = PreprocessConfig()


def _odd(k: int) -> int:
    return k if k % 2 else k + 1


def estimate_background(gray: np.ndarray, method: str, ksize: int) -> np.ndarray:
    """Large-scale background. Computed at reduced resolution for speed, then upsampled."""
    h, w = gray.shape
    scale = 4 if min(h, w) >= 256 else 1
    small = cv2.resize(gray, (w // scale, h // scale), interpolation=cv2.INTER_AREA) if scale > 1 else gray
    k = _odd(max(3, ksize // scale))
    if method == "median":
        bg = cv2.medianBlur(small, k)
    elif method == "closing":
        # closing removes dark thin structures (cracks) -> background estimate
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    else:
        raise ValueError(method)
    if scale > 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg


def flatten_illumination(gray: np.ndarray, method: str = "median", ksize: int = 41) -> np.ndarray:
    bg = estimate_background(gray, method, ksize).astype(np.float32)
    out = gray.astype(np.float32) - bg + float(bg.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


def denoise(gray: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if cfg.denoise == "median":
        return cv2.medianBlur(gray, _odd(cfg.median_ksize))
    if cfg.denoise == "bilateral":
        return cv2.bilateralFilter(gray, cfg.bilateral_d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space)
    return gray


def apply_clahe(gray: np.ndarray, clip: float, tile: int) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def preprocess_gray(gray: np.ndarray, cfg: PreprocessConfig = DEFAULT) -> np.ndarray:
    out = gray
    if cfg.flatten:
        out = flatten_illumination(out, cfg.flatten, cfg.flatten_ksize)
    if cfg.denoise:
        out = denoise(out, cfg)
    if cfg.clahe:
        out = apply_clahe(out, cfg.clahe_clip, cfg.clahe_tile)
    return out


def preprocess(img: np.ndarray, cfg: PreprocessConfig = DEFAULT) -> np.ndarray:
    """Gray (H,W) or BGR (H,W,3) uint8 -> same shape uint8."""
    if img.ndim == 2:
        return preprocess_gray(img, cfg)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = preprocess_gray(lab[..., 0], cfg)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def black_hat(gray: np.ndarray, ksize: int = 15) -> np.ndarray:
    """Dark-thin-structure enhancer: close(I) - I. Bright output where cracks are."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(ksize), _odd(ksize)))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)


def parse_config(spec: str) -> PreprocessConfig:
    """CLI helper: 'none' | 'default' | comma list like 'flatten=closing,denoise=bilateral,clahe=0'."""
    if spec in ("none", ""):
        return NONE
    if spec == "default":
        return DEFAULT
    kw: dict = {}
    for item in spec.split(","):
        k, v = item.split("=")
        k = k.strip()
        v = v.strip()
        if v.lower() in ("none", "off", "0", "false"):
            kw[k] = False if k == "clahe" else None
        elif v.lower() in ("1", "true", "on"):
            kw[k] = True
        else:
            try:
                kw[k] = float(v) if "." in v else int(v)
            except ValueError:
                kw[k] = v
    return PreprocessConfig(**kw)
