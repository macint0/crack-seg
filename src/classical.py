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


def _val_f1(job):
    """Mean per-image tolerant F1 of one config on a list of val pairs (used by the grid search)."""
    cfg_d, pre_d, pairs = job
    cfg = ClassicalConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_d.items()})
    pre = PreprocessConfig(**pre_d)
    from .metrics import image_counts

    f1s = []
    for ip, mp in pairs:
        img, gt = load_pair(ip, mp)
        _, binary, _, _ = segment(img, cfg, pre)
        c = image_counts(binary.astype(np.float32), gt, 2)
        k = 49
        p = c.tp_pred[k] / c.np_[k] if c.np_[k] else 0.0
        r = c.tp_gt[k] / c.ng if c.ng else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def _default_grid():
    import itertools

    grid = []
    for sig, osc, area, pre in itertools.product([(1, 2, 3, 4), (2, 4, 6, 8), (1, 2, 4, 8)], [0.8, 1.0, 1.3, 1.6],
                                                 [60, 200], ["default", "none"]):
        grid.append((ClassicalConfig(enhance="frangi", frangi_sigmas=sig, otsu_scale=osc, min_area=area), pre))
    for bh, osc, area, pre in itertools.product([(7, 15, 25), (11, 21, 41), (15, 31, 51)], [0.8, 1.0, 1.3, 1.6],
                                                [60, 200], ["default", "none"]):
        grid.append((ClassicalConfig(enhance="blackhat", bh_sizes=bh, otsu_scale=osc, min_area=area), pre))
    return grid


def tune(n_val: int = 100, workers: int = 3, seed: int = 0, wide: bool = False):
    """Grid search on Crack500 *val* (never test). Writes results/runs/classical_tuning[_wide]/grid.csv.
    wide=True: the second, wider grid (the first grid's best values sat on its boundary)."""
    import itertools
    import random

    pairs = list_pairs("crack500", "val")
    pairs = random.Random(seed).sample(pairs, min(n_val, len(pairs)))
    grid = []
    if wide:
        for sig, osc, area, pre in itertools.product([(2, 4, 8, 12), (4, 8, 12, 16)], [0.8, 1.2, 1.6, 2.0],
                                                     [60, 200, 500], ["none", "flatten=none,denoise=none,clahe=1"]):
            grid.append((ClassicalConfig(enhance="frangi", frangi_sigmas=sig, otsu_scale=osc, min_area=area), pre))
        for bh, osc, area, pre in itertools.product([(15, 31, 51), (21, 41, 61), (31, 61, 91)], [1.4, 1.6, 1.9, 2.2, 2.6],
                                                    [60, 200, 500], ["none", "flatten=none,denoise=none,clahe=1"]):
            grid.append((ClassicalConfig(enhance="blackhat", bh_sizes=bh, otsu_scale=osc, min_area=area), pre))
    else:
        grid = _default_grid()
    jobs = [(asdict(c), parse_config(p).to_dict(), pairs) for c, p in grid]
    with ProcessPoolExecutor(workers) as ex:
        f1s = list(ex.map(_val_f1, jobs))
    rows = [{**asdict(c), "pre": p, "val_f1": f} for (c, p), f in zip(grid, f1s)]
    df = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    out = RESULTS / "runs" / ("classical_tuning_wide" if wide else "classical_tuning")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "grid.csv", index=False)
    best = {}
    for enh in ("frangi", "blackhat"):
        b = df[df.enhance == enh].iloc[0].to_dict()
        best[enh] = b
        print(f"best {enh}: val F1 {b['val_f1']:.4f}  {b}")
    (out / "best.json").write_text(json.dumps(best, indent=2, default=str))
    return best


PRE_ABLATION = {
    "none": "none",
    "flatten": "flatten=median,denoise=none,clahe=0",
    "flatten_closing": "flatten=closing,denoise=none,clahe=0",
    "median": "flatten=none,denoise=median,clahe=0",
    "bilateral": "flatten=none,denoise=bilateral,clahe=0",
    "clahe": "flatten=none,denoise=none,clahe=1",
    "all": "default",
}


def ablate_pre(enhance: str = "blackhat", datasets: str = "crack500/test,deepcrack/test,cfd/test", workers: int = 3):
    """Each preprocessing stage on its own, on the val-tuned chain. Val F1 + full test evaluation."""
    import random

    best = json.loads((RESULTS / "runs" / "classical_tuning" / "best.json").read_text())[enhance]
    keys = set(ClassicalConfig.__dataclass_fields__)
    cfg = ClassicalConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                             for k, v in best.items() if k in keys})
    val = random.Random(0).sample(list_pairs("crack500", "val"), 100)
    rows = []
    for tag, spec in PRE_ABLATION.items():
        pre = parse_config(spec)
        vf1 = _val_f1((asdict(cfg), pre.to_dict(), val))
        name = f"classical_{enhance}_pre_{tag}"
        run(name, cfg, pre, datasets.split(","), workers)
        _report(name, datasets)
        rows.append({"pre": tag, "spec": pre.name, "val_f1": vf1})
        print(f"[ablation] {tag:16s} val F1 {vf1:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "runs" / "classical_tuning" / f"pre_ablation_{enhance}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true", help="grid-search on Crack500 val, then run the best configs")
    ap.add_argument("--wide", action="store_true", help="with --tune: the wider second grid; runs named classical_<enh>_v2")
    ap.add_argument("--ablate-pre", action="store_true", help="toggle each preprocessing stage on the tuned chain")
    ap.add_argument("--name", default=None)
    ap.add_argument("--enhance", default="frangi", choices=["frangi", "blackhat"])
    ap.add_argument("--pre", default="default", help="preprocess spec (see preprocess.parse_config)")
    ap.add_argument("--cfg", default="", help="json overrides for ClassicalConfig, e.g. '{\"min_area\": 100}'")
    ap.add_argument("--datasets", default="crack500/test,deepcrack/test,cfd/test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    if args.ablate_pre:
        ablate_pre(args.enhance, args.datasets, args.workers)
        return
    if args.tune:
        best = tune(workers=args.workers, wide=args.wide)
        keys = set(ClassicalConfig.__dataclass_fields__)
        for enh, b in best.items():
            cfg = ClassicalConfig(**{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in b.items() if k in keys})
            name = f"classical_{enh}" + ("_v2" if args.wide else "")
            run(name, cfg, parse_config(b["pre"]), args.datasets.split(","), args.workers)
            _report(name, args.datasets)
        return
    cfg = ClassicalConfig(enhance=args.enhance, **(json.loads(args.cfg) if args.cfg else {}))
    pre = parse_config(args.pre)
    name = args.name or f"classical_{args.enhance}"
    run(name, cfg, pre, args.datasets.split(","), args.workers, args.limit)
    if not args.no_eval:
        _report(name, args.datasets)


def _report(name, datasets):
    from .evaluate import build_table, evaluate_method

    for spec in datasets.split(","):
        ds, split = spec.split("/")
        s = evaluate_method(name, ds, split, workers=3)
        print(f"{name:24s} {ds:10s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
              f"mIoU={s['miou']:.3f} ODS={s['ODS']:.3f} OIS={s['OIS']:.3f}")
    build_table()


if __name__ == "__main__":
    main()
