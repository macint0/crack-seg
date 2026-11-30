"""Dataset indexing + a PyTorch Dataset shared by training and evaluation.

    from src.datasets import list_pairs, load_pair
    pairs = list_pairs("crack500", "train")          # [(img_path, mask_path), ...]
    img_bgr, mask = load_pair(*pairs[0])              # uint8 BGR, bool mask
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from .paths import DATA
from .preprocess import NONE, PreprocessConfig, preprocess

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def pairs_in_dir(root: Path) -> list[tuple[Path, Path]]:
    """root/images/<id>.* paired with root/masks/<id>.png"""
    img_dir, mask_dir = Path(root) / "images", Path(root) / "masks"
    if not img_dir.exists():
        raise FileNotFoundError(f"{img_dir} missing - run `python -m src.download_data` first")
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() in IMG_EXT:
            m = mask_dir / f"{img.stem}.png"
            if m.exists():
                pairs.append((img, m))
    return pairs


def list_pairs(dataset: str, split: str) -> list[tuple[Path, Path]]:
    return pairs_in_dir(DATA / dataset / split)


def load_pair(img_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise IOError(f"failed to read {img_path} / {mask_path}")
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, mask > 127


# ---------------------------------------------------------------- augmentation
def _random_crop(img, mask, size, crack_bias=0.7):
    """Random crop; with prob `crack_bias` centre it on a crack pixel (cracks are rare)."""
    h, w = mask.shape
    ch, cw = size
    if h < ch or w < cw:
        ph, pw = max(0, ch - h), max(0, cw - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        mask = np.pad(mask, ((0, ph), (0, pw)))
        h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) and random.random() < crack_bias:
        i = random.randrange(len(ys))
        y0 = int(np.clip(ys[i] - ch // 2, 0, h - ch))
        x0 = int(np.clip(xs[i] - cw // 2, 0, w - cw))
    else:
        y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
    return img[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]


def augment(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geometry (dihedral group - cracks have no preferred orientation) + photometric jitter."""
    k = random.randint(0, 3)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    img = np.ascontiguousarray(img)
    mask = np.ascontiguousarray(mask)
    if random.random() < 0.8:
        alpha = random.uniform(0.75, 1.25)     # contrast
        beta = random.uniform(-25, 25)         # brightness
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, mask


# ---------------------------------------------------------------- torch dataset
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # classical-only environments
    torch = None
    Dataset = object

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(img_bgr: np.ndarray) -> "torch.Tensor":
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


class CrackDataset(Dataset):
    """
    pairs        : list of (img, mask) paths (concatenate real + synthetic lists freely)
    train        : random crop + augmentation; otherwise full image padded to a multiple of 32
    crop         : training crop size
    pre          : PreprocessConfig applied before normalisation
    synth_fn     : optional callable(img, mask) -> (img, mask) applied with prob synth_p
                   (online synthetic-crack pasting, see synth_cracks.py)
    cache        : keep decoded images in RAM (Crack500 at 640x360 is ~1 GB for train)
    """

    def __init__(
        self,
        pairs: Sequence[tuple[Path, Path]],
        train: bool = False,
        crop: int = 320,
        pre: PreprocessConfig = NONE,
        synth_fn: Optional[Callable] = None,
        synth_p: float = 0.0,
        cache: bool = True,
    ):
        self.pairs = list(pairs)
        self.train = train
        self.crop = (crop, crop)
        self.pre = pre
        self.synth_fn = synth_fn
        self.synth_p = synth_p
        self._cache = {} if cache else None

    def __len__(self) -> int:
        return len(self.pairs)

    def _load(self, i):
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        img, mask = load_pair(*self.pairs[i])
        img = preprocess(img, self.pre)
        if self._cache is not None:
            self._cache[i] = (img, mask)
        return img, mask

    def __getitem__(self, i):
        img, mask = self._load(i)
        if self.train:
            if self.synth_fn is not None and random.random() < self.synth_p:
                img, mask = self.synth_fn(img.copy(), mask.copy())
            img, mask = _random_crop(img, mask, self.crop)
            img, mask = augment(img, mask)
            valid = np.ones(mask.shape, np.float32)
        else:
            h, w = mask.shape
            ph, pw = (-h) % 32, (-w) % 32
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            valid = np.pad(np.ones((h, w), np.float32), ((0, ph), (0, pw)))
            mask = np.pad(mask, ((0, ph), (0, pw)))
        return {
            "image": to_tensor(img),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "valid": torch.from_numpy(valid)[None],
            "id": self.pairs[i][0].stem,
        }
