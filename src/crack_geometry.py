"""Crack geometry from binary masks: skeleton, local width, length.

Width at a skeleton pixel = 2 * (distance to nearest background) - 1, so a 1-px line has width 1.
Used by the data visualisation and by the classical pipeline's width report.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize


def skeleton(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask.astype(bool))


def width_map(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (skeleton bool map, per-pixel width map that is 0 off-skeleton)."""
    m = mask.astype(np.uint8)
    if not m.any():
        return np.zeros_like(m, bool), np.zeros(m.shape, np.float32)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sk = skeleton(m)
    w = np.where(sk, np.maximum(2.0 * dt - 1.0, 1.0), 0.0).astype(np.float32)
    return sk, w


def crack_widths(mask: np.ndarray) -> np.ndarray:
    """1-D array of local widths (px) sampled along the crack centre-line."""
    sk, w = width_map(mask)
    return w[sk]


def crack_length(mask: np.ndarray) -> float:
    """Approximate centre-line length in px (skeleton pixel count)."""
    return float(skeleton(mask).sum())
