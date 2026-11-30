"""Classical crack segmentation - no training. Inspired by Nishikawa et al. (2012), "Concrete crack
detection by multiple sequential image filtering": a fixed chain of filters, each removing one kind of
nuisance, followed by a global threshold and shape-based clean-up.

    gray -> preprocess (flatten illumination, median denoise, [CLAHE])
         -> line enhancement: multi-scale black-hat  OR  Frangi vesselness (dark ridges)
         -> Otsu threshold on the enhanced map
         -> remove small / compact blobs (cracks are long and thin)
         -> skeletonise -> crack length + local width estimates

    python -m src.classical --enhance frangi    --name classical_frangi
    python -m src.classical --enhance blackhat  --name classical_blackhat
    python -m src.classical --enhance frangi --pre none --name classical_frangi_nopre   # ablation

Outputs (same layout as every other method): results/<name>/<ds>/<id>.png (binary),
results/probs/<name>/<ds>/<id>.png (enhanced response = score map for ODS/OIS),
results/runs/<name>/config.json, widths_<ds>.csv (per-image width estimates vs ground truth).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import pandas as pd
from skimage.filters import frangi

from .crack_geometry import crack_widths, width_map
from .datasets import list_pairs, load_pair
from .paths import RESULTS
from .preprocess import DEFAULT, PreprocessConfig, black_hat, parse_config, preprocess


@dataclass(frozen=True)
class ClassicalConfig:
    enhance: str = "frangi"             # 'frangi' | 'blackhat'
    bh_sizes: tuple = (7, 15, 25)       # black-hat structuring element diameters (px)
    frangi_sigmas: tuple = (1, 2, 3, 4)
    frangi_beta: float = 0.5
    frangi_gamma: float | None = None
    thresh: str = "otsu"                # 'otsu' | float in [0,1] on the normalised response
    otsu_scale: float = 1.0             # multiply the Otsu threshold (>1 = stricter)
    min_area: int = 60                  # px; smaller components removed
    min_elongation: float = 3.0         # component (major axis / minor axis) below this is removed
    close_size: int = 3                 # closing to bridge 1-2 px gaps before blob filtering


def enhance(gray: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    """Crack-likeness response normalised to [0, 1] (per-image 99.5th percentile)."""
    if cfg.enhance == "blackhat":
        r = np.max([black_hat(gray, s).astype(np.float32) for s in cfg.bh_sizes], axis=0)
    elif cfg.enhance == "frangi":
        r = frangi(gray.astype(np.float32) / 255.0, sigmas=cfg.frangi_sigmas, black_ridges=True,
                   beta=cfg.frangi_beta, gamma=cfg.frangi_gamma).astype(np.float32)
    else:
        raise ValueError(cfg.enhance)
    hi = np.percentile(r, 99.5)
    return np.clip(r / (hi + 1e-12), 0, 1)


def threshold(resp: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    if cfg.thresh == "otsu":
        u8 = (resp * 255).astype(np.uint8)
        t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return u8 > min(254, t * cfg.otsu_scale)
    return resp > float(cfg.thresh)


def clean(binary: np.ndarray, cfg: ClassicalConfig) -> np.ndarray:
    if cfg.close_size > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_size, cfg.close_size))
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, se) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < cfg.min_area:
            continue
        if cfg.min_elongation <= 1 or area > 20 * cfg.min_area:   # big networks are kept regardless of shape
            keep[i] = True
            continue
        x, y, w, h = stats[i, :4]
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        keep[i] = np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)) >= cfg.min_elongation
    return keep[lab]


def segment(img_bgr: np.ndarray, cfg: ClassicalConfig, pre: PreprocessConfig = DEFAULT):
    """Returns (score map in [0,1], binary mask, skeleton, width map)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = preprocess(gray, pre)
    resp = enhance(g, cfg)
    binary = clean(threshold(resp, cfg), cfg)
    sk, wmap = width_map(binary)
    return resp, binary, sk, wmap


def _process(job):
    ip, mp, name, ds, cfg_d, pre_d = job
    cfg = ClassicalConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_d.items()})
    pre = PreprocessConfig(**pre_d)
    img, gt = load_pair(ip, mp)
    resp, binary, sk, wmap = segment(img, cfg, pre)
    cv2.imwrite(str(RESULTS / name / ds / f"{ip.stem}.png"), (binary * 255).astype(np.uint8))
    cv2.imwrite(str(RESULTS / "probs" / name / ds / f"{ip.stem}.png"), np.round(resp * 255).astype(np.uint8))
    pw, gw = wmap[sk], crack_widths(gt)
    return {"id": ip.stem, "pred_length_px": int(sk.sum()), "gt_length_px": int(len(gw)),
            "pred_width_median": float(np.median(pw)) if len(pw) else np.nan,
            "pred_width_p90": float(np.percentile(pw, 90)) if len(pw) else np.nan,
            "pred_width_max": float(pw.max()) if len(pw) else np.nan,
            "gt_width_median": float(np.median(gw)) if len(gw) else np.nan,
            "gt_width_max": float(gw.max()) if len(gw) else np.nan}


def run(name: str, cfg: ClassicalConfig, pre: PreprocessConfig, datasets, workers: int = 6, limit: int = 0):
    out_run = RESULTS / "runs" / name
    out_run.mkdir(parents=True, exist_ok=True)
    (out_run / "config.json").write_text(json.dumps({"method": "classical", "cfg": asdict(cfg), "pre_cfg": pre.to_dict()}, indent=2))
    for spec in datasets:
        ds, split = spec.split("/")
        pairs = list_pairs(ds, split)[: limit or None]
        (RESULTS / name / ds).mkdir(parents=True, exist_ok=True)
        (RESULTS / "probs" / name / ds).mkdir(parents=True, exist_ok=True)
        jobs = [(ip, mp, name, ds, asdict(cfg), pre.to_dict()) for ip, mp in pairs]
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_process, jobs, chunksize=8))
        df = pd.DataFrame(rows)
        df.to_csv(out_run / f"widths_{ds}.csv", index=False)
        ok = df.dropna(subset=["pred_width_median", "gt_width_median"])
        mae = (ok.pred_width_median - ok.gt_width_median).abs().median() if len(ok) else float("nan")
        print(f"  {name}/{ds}: {len(pairs)} images, median |width error| {mae:.2f} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--enhance", default="frangi", choices=["frangi", "blackhat"])
    ap.add_argument("--pre", default="default", help="preprocess spec (see preprocess.parse_config)")
    ap.add_argument("--cfg", default="", help="json overrides for ClassicalConfig, e.g. '{\"min_area\": 100}'")
    ap.add_argument("--datasets", default="crack500/test,deepcrack/test,cfd/test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    cfg = ClassicalConfig(enhance=args.enhance, **(json.loads(args.cfg) if args.cfg else {}))
    pre = parse_config(args.pre)
    name = args.name or f"classical_{args.enhance}"
    run(name, cfg, pre, args.datasets.split(","), args.workers, args.limit)
    if not args.no_eval:
        from .evaluate import build_table, evaluate_method

        for spec in args.datasets.split(","):
            ds, split = spec.split("/")
            s = evaluate_method(name, ds, split)
            print(f"{name:24s} {ds:10s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                  f"mIoU={s['miou']:.3f} ODS={s['ODS']:.3f} OIS={s['OIS']:.3f}")
        build_table()


if __name__ == "__main__":
    main()
