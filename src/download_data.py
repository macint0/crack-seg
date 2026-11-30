"""Download Crack500 / DeepCrack / CrackForest and normalise them into one layout.

    python -m src.download_data                 # everything
    python -m src.download_data --only crack500
    python -m src.download_data --skip-fetch    # re-organise already-downloaded archives

Sources
-------
* Crack500 (+ CFD, GAPs384, AEL, CrackTree200): the Google Drive zip linked from the
  official repo https://github.com/fyangneil/pavement-crack-detection (Yang et al. T-ITS 2019).
  Drive rate-limits popular files; if gdown fails, download it in a browser and drop the
  zip into data/raw/ under the name printed below, then rerun with --skip-fetch.
* DeepCrack: https://github.com/yhlleo/DeepCrack  (dataset/DeepCrack.zip)
* CrackForest (CFD): https://github.com/cuilimeng/CrackForest-dataset  (.mat ground truth)

Output: data/<dataset>/<split>/{images,masks}/  with binary 0/255 PNG masks.
Crack500 validation is carved out of the official train split, grouped by source photo
so crops of the same photo never land on both sides.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .paths import DATA, RAW, REPO

SPLIT_FILE = REPO / "splits" / "crack500.json"

CRACK500_DRIVE_ID = "13_vDYl54Mrd34dddX9w4ppAEiuWv4MlD"
CRACK500_ZIP = RAW / "pavement_crack_datasets.zip"
DEEPCRACK_URL = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"
DEEPCRACK_ZIP = RAW / "DeepCrack.zip"
CFD_URL = "https://github.com/cuilimeng/CrackForest-dataset/archive/refs/heads/master.zip"
CFD_ZIP = RAW / "CrackForest-master.zip"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VAL_FRACTION = 0.15
SEED = 0


# --------------------------------------------------------------------------- fetch
def _download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [skip] {dst.name} already downloaded")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, leave=False) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dst)


def _gdrive(file_id: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [skip] {dst.name} already downloaded")
        return
    import gdown

    dst.parent.mkdir(parents=True, exist_ok=True)
    out = gdown.download(id=file_id, output=str(dst), quiet=False)
    if out is None or not dst.exists():
        sys.exit(
            "\nGoogle Drive refused the download (usually the daily quota).\n"
            f"Open https://drive.google.com/file/d/{file_id}/view in a browser, download it,\n"
            f"save it as {dst}\nand rerun:  python -m src.download_data --skip-fetch"
        )


def _extract(zip_path: Path, dst: Path, only: str | None = None) -> Path:
    """Extract zip_path into dst (members containing `only`, if given), then any nested zips."""
    if dst.exists() and any(dst.iterdir()):
        return dst
    print(f"  extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if only is None or only in n]
        z.extractall(dst, members)
    # Some releases nest per-dataset zips inside the outer zip.
    for inner in list(dst.rglob("*.zip")):
        target = inner.with_suffix("")
        if not target.exists():
            with zipfile.ZipFile(inner) as z:
                z.extractall(target)
    return dst


# ----------------------------------------------------------------------- helpers
def _is_img(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXT


def _write_pair(img_src: Path, mask: np.ndarray, out_root: Path, stem: str) -> None:
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_src, out_root / "images" / f"{stem}{img_src.suffix.lower()}")
    cv2.imwrite(str(out_root / "masks" / f"{stem}.png"), mask)


def _binarise(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    return np.where(mask > 127, 255, 0).astype(np.uint8)


def _read_mask(p: Path) -> np.ndarray:
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(p)
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8) * 255
    elif m.max() == 1:
        m = m * 255
    return _binarise(m)


def _reset(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d)


# ---------------------------------------------------------------------- crack500
def _source_photo(stem: str) -> str:
    """Crack500 crops are named <photo>_<row>_<col> (photo = 20160222_081011 or IMG_2941)."""
    return re.sub(r"_\d+_\d+$", "", stem)


def _pairs_in(folder: Path) -> list[tuple[Path, Path]]:
    """Pair images with masks inside one Crack500 crop folder.

    The release stores <id>.jpg next to <id>.png (mask)."""
    pairs = []
    for img in sorted(folder.glob("*.jpg")):
        mask = img.with_suffix(".png")
        if mask.exists():
            pairs.append((img, mask))
    return pairs


def organise_crack500(extracted: Path) -> None:
    roots = {}
    for split, name in [("train", "traincrop"), ("val", "valcrop"), ("test", "testcrop")]:
        hits = [p for p in extracted.rglob(name) if p.is_dir() and any(p.glob("*.jpg"))]
        if hits:
            roots[split] = hits[0]
    if "train" not in roots or "test" not in roots:
        sys.exit(f"Could not find CRACK500 traincrop/testcrop under {extracted}; inspect the archive.")

    train = _pairs_in(roots["train"])
    # Official val is folded into the pool we carve our own val from (grouped by photo).
    if "val" in roots:
        train += _pairs_in(roots["val"])
    test = _pairs_in(roots["test"])

    if SPLIT_FILE.exists():
        # Reproduce the committed split exactly (same files on every machine).
        saved = json.loads(SPLIT_FILE.read_text())
        by_stem = {p[0].stem: p for p in train + test}
        missing = [s for ids in saved.values() for s in ids if s not in by_stem]
        if missing:
            sys.exit(f"{len(missing)} ids in {SPLIT_FILE} not found in archive, e.g. {missing[:3]}")
        splits = {k: [by_stem[s] for s in ids] for k, ids in saved.items()}
        print(f"  using saved split {SPLIT_FILE.name}")
    else:
        groups = defaultdict(list)
        for pair in train:
            groups[_source_photo(pair[0].stem)].append(pair)
        keys = sorted(groups)
        random.Random(SEED).shuffle(keys)
        n_val_target = int(VAL_FRACTION * len(train))
        val_keys, n = set(), 0
        for k in keys:
            if n >= n_val_target:
                break
            val_keys.add(k)
            n += len(groups[k])
        splits = {
            "train": [p for k in keys if k not in val_keys for p in groups[k]],
            "val": [p for k in keys if k in val_keys for p in groups[k]],
            "test": test,
        }
        SPLIT_FILE.parent.mkdir(exist_ok=True)
        SPLIT_FILE.write_text(json.dumps({k: sorted(p[0].stem for p in v) for k, v in splits.items()}, indent=0))
        print(f"  wrote {SPLIT_FILE}")

    out = DATA / "crack500"
    _reset(out)
    for split, pairs in splits.items():
        for img, mask in tqdm(pairs, desc=f"crack500/{split}", leave=False):
            _write_pair(img, _read_mask(mask), out / split, img.stem)
        print(f"  crack500/{split}: {len(pairs)} pairs")


# --------------------------------------------------------------------- deepcrack
def organise_deepcrack(extracted: Path) -> None:
    img_dirs = [p for p in extracted.rglob("test_img") if p.is_dir()]
    lab_dirs = [p for p in extracted.rglob("test_lab") if p.is_dir()]
    if not img_dirs or not lab_dirs:
        sys.exit(f"Could not find DeepCrack test_img/test_lab under {extracted}")
    labs = {p.stem: p for p in lab_dirs[0].iterdir() if _is_img(p)}
    out = DATA / "deepcrack" / "test"
    _reset(out.parent)
    n = 0
    for img in sorted(p for p in img_dirs[0].iterdir() if _is_img(p)):
        lab = labs.get(img.stem)
        if lab is None:
            continue
        _write_pair(img, _read_mask(lab), out, img.stem)
        n += 1
    print(f"  deepcrack/test: {n} pairs")


# --------------------------------------------------------------------------- cfd
def organise_cfd(extracted: Path) -> None:
    from scipy.io import loadmat

    gt_dir = next(p for p in extracted.rglob("groundTruth") if p.is_dir())
    img_dir = next(p for p in extracted.rglob("image") if p.is_dir())
    out = DATA / "cfd" / "test"
    _reset(out.parent)
    n = 0
    for mat in sorted(gt_dir.glob("*.mat")):
        img = next((img_dir / f"{mat.stem}{e}" for e in (".jpg", ".png") if (img_dir / f"{mat.stem}{e}").exists()), None)
        if img is None:
            continue
        seg = loadmat(mat)["groundTruth"][0, 0]["Segmentation"]
        # CFD convention: 1 = background, 2 = crack
        mask = np.where(seg == 2, 255, 0).astype(np.uint8)
        _write_pair(img, mask, out, mat.stem)
        n += 1
    print(f"  cfd/test: {n} pairs")


# -------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["crack500", "deepcrack", "cfd"], action="append")
    ap.add_argument("--skip-fetch", action="store_true", help="only extract + organise")
    args = ap.parse_args()
    todo = args.only or ["crack500", "deepcrack", "cfd"]

    if "crack500" in todo:
        print("[crack500]")
        if not args.skip_fetch:
            _gdrive(CRACK500_DRIVE_ID, CRACK500_ZIP)
        organise_crack500(_extract(CRACK500_ZIP, RAW / "pavement_crack_datasets", only="CRACK500/"))
    if "deepcrack" in todo:
        print("[deepcrack]")
        if not args.skip_fetch:
            _download(DEEPCRACK_URL, DEEPCRACK_ZIP)
        organise_deepcrack(_extract(DEEPCRACK_ZIP, RAW / "DeepCrack"))
    if "cfd" in todo:
        print("[cfd]")
        if not args.skip_fetch:
            _download(CFD_URL, CFD_ZIP)
        organise_cfd(_extract(CFD_ZIP, RAW / "CrackForest"))
    print(f"done -> {DATA}")


if __name__ == "__main__":
    main()
