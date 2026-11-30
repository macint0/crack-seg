"""One evaluation routine for every method (classical, U-Net variants, SAM).

Every method hands over a *score map* in [0, 1] per image (binary methods just give 0/1).
From it we compute, at 99 thresholds t = 0.01 ... 0.99 at once:

* tolerant precision / recall / F1   (a predicted pixel is correct if a GT crack pixel lies
  within `tol` px; a GT pixel is found if a predicted pixel lies within `tol` px - hand-drawn
  masks are off by a pixel or two, so strict pixel matching punishes good predictions)
* strict mIoU                          (mean of crack-IoU and background-IoU, no tolerance)
* ODS  - F1 at the single best threshold for the whole dataset
* OIS  - mean over images of each image's best-threshold F1
* tolerant confusion matrix at the chosen operating threshold

Trick that makes the sweep cheap: GT pixel g is matched at threshold t iff the max score in
the tol-disk around g is >= t, i.e. grey-dilate the score map once; then every count at every
threshold is a cumulative histogram.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

NBINS = 100
THRESHOLDS = np.arange(1, NBINS) / NBINS  # 0.01 .. 0.99


def _count_ge(values: np.ndarray) -> np.ndarray:
    """count(values >= t) for t in THRESHOLDS (values in [0,1])."""
    q = np.clip(np.floor(values.astype(np.float64) * NBINS + 1e-9), 0, NBINS).astype(np.int64)
    h = np.bincount(q.ravel(), minlength=NBINS + 1)
    ge = np.cumsum(h[::-1])[::-1]          # ge[k] = count(q >= k)
    return ge[1:NBINS]                      # k = 1..99


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


@dataclass
class ImageCounts:
    id: str
    n: int                      # total pixels
    ng: int                     # GT crack pixels
    np_: np.ndarray             # predicted pixels per threshold
    tp_pred: np.ndarray         # predicted pixels near GT (tolerant)
    tp_gt: np.ndarray           # GT pixels near a prediction (tolerant)
    tp_strict: np.ndarray       # exact overlap


def image_counts(score: np.ndarray, gt: np.ndarray, tol: int = 2, id: str = "") -> ImageCounts:
    score = np.clip(score.astype(np.float32), 0, 1)
    gt = gt.astype(bool)
    if score.shape != gt.shape:
        raise ValueError(f"score {score.shape} vs gt {gt.shape} for {id}")
    if tol > 0:
        dist_to_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 5)
        near_gt = dist_to_gt <= tol
        score_dil = cv2.dilate(score, _disk(tol))
    else:
        near_gt, score_dil = gt, score
    return ImageCounts(
        id=id,
        n=gt.size,
        ng=int(gt.sum()),
        np_=_count_ge(score),
        tp_pred=_count_ge(score[near_gt]),
        tp_gt=_count_ge(score_dil[gt]),
        tp_strict=_count_ge(score[gt]),
    )


def _prf(tp_pred, np_, tp_gt, ng):
    p = np.divide(tp_pred, np_, out=np.zeros(np.shape(np_), float), where=np.asarray(np_) > 0)
    r = np.divide(tp_gt, ng, out=np.zeros(np.shape(tp_gt), float), where=np.asarray(ng) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return p, r, f


def _miou(tp, np_, ng, n):
    iou_c = np.divide(tp, np_ + ng - tp, out=np.ones(np.shape(tp), float), where=(np_ + ng - tp) > 0)
    tn = n - np_ - ng + tp
    iou_b = np.divide(tn, n - tp, out=np.ones(np.shape(tp), float), where=(n - tp) > 0)
    return (iou_c + iou_b) / 2, iou_c


def thr_index(t: float) -> int:
    return int(np.clip(round(t * NBINS) - 1, 0, NBINS - 2))


@dataclass
class EvalResult:
    summary: dict
    per_image: pd.DataFrame
    pr_curve: pd.DataFrame = field(repr=False)
    confusion: np.ndarray = field(repr=False)   # [[TN, FP], [FN, TP]] tolerant, at op threshold


def aggregate(counts: list[ImageCounts], threshold: float | None = 0.5) -> EvalResult:
    """threshold: operating point for P/R/F1/mIoU/confusion. None -> use the ODS threshold."""
    Np = np.sum([c.np_ for c in counts], 0)
    TPp = np.sum([c.tp_pred for c in counts], 0)
    TPg = np.sum([c.tp_gt for c in counts], 0)
    TPs = np.sum([c.tp_strict for c in counts], 0)
    Ng = sum(c.ng for c in counts)
    N = sum(c.n for c in counts)

    P, R, F = _prf(TPp, Np, TPg, Ng)
    mIoU, IoUc = _miou(TPs, Np, Ng, N)
    ods_i = int(np.argmax(F))
    k = ods_i if threshold is None else thr_index(threshold)

    rows, best_f = [], []
    for c in counts:
        p, r, f = _prf(c.tp_pred, c.np_, c.tp_gt, c.ng)
        mi, ic = _miou(c.tp_strict, c.np_, c.ng, c.n)
        best_f.append(f.max())
        rows.append({"id": c.id, "precision": p[k], "recall": r[k], "f1": f[k], "iou_crack": ic[k], "miou": mi[k],
                     "best_f1": f.max(), "gt_frac": c.ng / c.n})
    per_image = pd.DataFrame(rows)

    # tolerant confusion matrix at the operating threshold
    tp = TPg[k]                         # GT pixels detected
    fn = Ng - TPg[k]                    # GT pixels missed
    fp = Np[k] - TPp[k]                 # predictions far from any GT
    tn = N - tp - fn - fp
    confusion = np.array([[tn, fp], [fn, tp]], dtype=np.int64)

    summary = {
        "threshold": float(THRESHOLDS[k]),
        "precision": float(P[k]),
        "recall": float(R[k]),
        "f1": float(F[k]),
        "miou": float(mIoU[k]),
        "iou_crack": float(IoUc[k]),
        "ODS": float(F[ods_i]),
        "ODS_thr": float(THRESHOLDS[ods_i]),
        "OIS": float(np.mean(best_f)) if best_f else 0.0,
        "n_images": len(counts),
    }
    pr = pd.DataFrame({"threshold": THRESHOLDS, "precision": P, "recall": R, "f1": F, "miou": mIoU})
    return EvalResult(summary, per_image, pr, confusion)


def evaluate(pairs, tol: int = 2, threshold: float | None = 0.5) -> EvalResult:
    """pairs: iterable of (id, score_map, gt_mask)."""
    return aggregate([image_counts(s, g, tol, i) for i, s, g in pairs], threshold)
