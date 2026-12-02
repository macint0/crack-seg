"""MixerCSeg (Zhao et al., CVPR 2026) as a drop-in architecture for train_unet.py (benchmark item 9).

Why retrain instead of using the released checkpoints: they were trained on a random 7:1:2 split of
pooled Crack500 crops, which overlaps our official test set (leakage). So we train the official
model code from scratch on OUR split with the authors' own recipe and score it with our evaluation:

    python -m src.train_unet --name mixercseg --arch mixercseg --loss mixer_bce_dice --aug none \
        --crop 0 --pad 1 --bs 1 --epochs 50 --lr 5e-4 --wd 0.01 --sched poly --no-amp

Recipe (from their main.py / crack_dataset.py): whole image resized to 512x512, batch 1, AdamW 5e-4,
wd 0.01, PolyLR to 1e-6, 0.87 BCE + 0.13 Dice, no augmentation, 50 epochs. One deliberate change:
they keep the epoch with the best mIoU on the TEST set; we keep the best val-ODS epoch (our protocol).
The resize lives inside the wrapper (input -> 512x512 -> logits -> back to input size), so the
rest of our pipeline (native-resolution eval, 2 px tolerance) is unchanged.

The official repo is cloned at a pinned commit into third_party/ (gitignored); its CUDA selective-scan
kernel is compiled on first use (falls back to the authors' pure-PyTorch scan if the build fails;
slower but numerically the same operator). mmcv/mmseg are only imported for pretrained-checkpoint
loading, which we never use, so they are stubbed instead of installing mmcv-full.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import subprocess
import sys
import time
import types
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import REPO

URL = "https://github.com/spiderforest/MixerCSeg.git"
COMMIT = "7ad3fd6fd0e9bc60d1eb9c3b50292d876485dd1d"   # main as of 2 Dec 2026
SIZE = 512
MIXER_DIR = REPO / "third_party" / "MixerCSeg"


def _sh(cmd, cwd=None, timeout=3600):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, cwd=cwd, timeout=timeout, capture_output=True, text=True)


def ensure_repo() -> Path:
    if not (MIXER_DIR / "models" / "segmentor" / "MixerCSeg.py").exists():
        MIXER_DIR.parent.mkdir(parents=True, exist_ok=True)
        r = _sh(["git", "clone", "-q", URL, str(MIXER_DIR)])
        if r.returncode:
            raise RuntimeError(f"clone failed: {r.stderr[-500:]}")
        r = _sh(["git", "checkout", "-q", COMMIT], cwd=MIXER_DIR)
        if r.returncode:
            raise RuntimeError(f"checkout {COMMIT} failed: {r.stderr[-500:]}")
    return MIXER_DIR


def ensure_deps():
    missing = [m for m in ("fvcore", "einops", "timm", "triton") if importlib.util.find_spec(m) is None]
    if missing:
        _sh([sys.executable, "-m", "pip", "install", "-q", *missing])


def _patch_cuda13(kdir: Path) -> None:
    """Make the 2024 kernel build on Colab's 2026 toolchain (CUDA 13, torch with C++20 headers).
    CUDA 13's CCCL removed cub::CTA_SYNC and cub::LaneId, which VMamba's reverse scan still uses.
    Replace them with their exact equivalents (the kernels launch 1-D blocks, so lane = threadIdx.x & 31).
    Idempotent; touches only the gitignored third_party clone."""
    for f in [p for p in (kdir / "csrc").rglob("*") if p.suffix in (".cu", ".cuh", ".h")]:
        s = f.read_text()
        t = s.replace("cub::CTA_SYNC()", "__syncthreads()").replace("cub::LaneId()", "(threadIdx.x & 31)")
        if t != s:
            f.write_text(t)
            print(f"patched for CUDA 13: {f.relative_to(kdir)}", flush=True)
    # current torch headers refuse to compile below C++20 (setup.py pins -std=c++17)
    sp = kdir / "setup.py"
    s = sp.read_text()
    if "c++17" in s:
        sp.write_text(s.replace("c++17", "c++20"))
        print("patched setup.py: -std=c++17 -> c++20", flush=True)


def ensure_kernel(repo: Path) -> str:
    """Compile VMamba's selective-scan 'oflex' CUDA kernel once per VM. Returns the backend in use.

    Built in place (`setup.py build_ext --inplace`, ~10+ min on an L4, sm_<this GPU> only) and imported from
    the kernel dir; `pip install .` of the same setup.py fails on Colab's Python 3.13 image."""
    kdir = repo / "VMamba" / "models" / "kernels" / "selective_scan"
    if str(kdir) not in sys.path:
        sys.path.insert(0, str(kdir))
    try:
        import selective_scan_cuda_oflex  # noqa: F401
        return "cuda-oflex"
    except ImportError:
        pass
    if not torch.cuda.is_available():
        return "torch (no GPU)"
    _patch_cuda13(kdir)
    t0 = time.time()
    r = _sh([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=kdir, timeout=5400)
    print(f"selective_scan build: rc={r.returncode} in {time.time() - t0:.0f}s", flush=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-3000:], sep="\n", flush=True)
    importlib.invalidate_caches()
    try:
        import selective_scan_cuda_oflex  # noqa: F401
        return "cuda-oflex"
    except ImportError as e:
        print(f"WARNING: kernel unavailable ({e}); using the pure-PyTorch scan (slow)", flush=True)
        return "torch (build failed)"


def _stub_mm():
    """mmcv/mmseg are imported by vss_block.py only for loading pretrained weights (unused here)."""
    def _no_ckpt(*a, **k):
        raise RuntimeError("pretrained-checkpoint loading is not supported in this wrapper")

    mods = {
        "mmcv": {}, "mmcv.runner": {"_load_checkpoint": _no_ckpt},
        "mmseg": {}, "mmseg.utils": {"get_root_logger": lambda *a, **k: logging.getLogger("mmseg")},
    }
    for name, attrs in mods.items():
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            sys.modules[name] = m


class MixerCSegNet(nn.Module):
    """Resizes any input to 512x512 (their recipe), returns logits at the input's size."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        h, w = x.shape[-2:]
        if (h, w) != (SIZE, SIZE):
            x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = self.net(x)
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y


def build_mixercseg() -> nn.Module:
    repo = ensure_repo()
    ensure_deps()
    backend = ensure_kernel(repo)
    _stub_mm()
    # their packages are top-level ('models', 'VMamba', ...): import them from the repo root, and drop any
    # already-imported module of the same name so nothing else on sys.path shadows them
    sys.path.insert(0, str(repo))
    for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
        del sys.modules[k]
    from models.segmentor.MixerCSeg import build_MixerCSeg  # noqa: E402  (from the cloned repo)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = build_MixerCSeg(Namespace(device=dev, load_width=SIZE, load_height=SIZE,
                                       BCELoss_ratio=0.87, DiceLoss_ratio=0.13))
    print(f"MixerCSeg @ {COMMIT[:7]}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, "
          f"scan backend = {backend}", flush=True)
    return MixerCSegNet(net)
