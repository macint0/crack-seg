"""Success / failure case analysis.

    python -m src.cases                          # every evaluated method
    python -m src.cases --methods b_dicebce sam3_crack classical_frangi --compare

1. Image-level cause tags (method-independent), results/cases/tags_<ds>.csv:
     hairline       median GT crack width <= 3 px
     low_contrast   (background - crack) intensity gap < 0.6 background std
     shadow         strong low-frequency illumination: std(large blur)/mean > 0.12, or a large dark region
     blur           variance of Laplacian in the lowest 15 % of the dataset
     joint?         long straight dark line (Hough) that is NOT the labelled crack      -> confirm by eye
     stain?         large dark blob away from the crack                                 -> confirm by eye
   The '?' tags are candidates only; confirm them in tags_<ds>.csv (column `manual_tags`).
2. Per method: 3 best + 3 worst images by F1 (2-px tolerance), drawn with TP (green), FP (red),
   FN (blue) overlays and their cause tags -> results/cases/<method>/<ds>_best_worst.png
   plus 8 + 8 candidates listed in results/cases/<method>/<ds>_candidates.csv.
3. --compare: the same images across methods side by side -> results/cases/compare_<ds>.png
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .crack_geometry import crack_widths
from .datasets import list_pairs, load_pair
from .paths import RESULTS

OUT = RESULTS / "cases"


# ------------------------------------------------------------------ cause tags
def image_tags(img: np.ndarray, gt: np.ndarray) -> dict:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    widths = crack_widths(gt)
    near = cv2.dilate(gt.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    bg = g[~near]
    crack = g[gt]
    gap = (bg.mean() - crack.mean()) / (bg.std() + 1e-6) if crack.size and bg.size else np.nan
    big = cv2.blur(g, (max(15, w // 8) | 1, max(15, h // 8) | 1))
    illum = big.std() / (big.mean() + 1e-6)
    dark_frac = float((big < 0.7 * np.median(big)).mean())
    lapvar = float(cv2.Laplacian(g, cv2.CV_32F).var())
    # straight lines not explained by the crack label
    # joints: long, straight, DARK lines (black-hat response, not texture edges) away from the labelled crack
    bh = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    darkline = (bh > np.percentile(bh, 97)).astype(np.uint8) * 255
    darkline[cv2.dilate(gt.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
    lines = cv2.HoughLinesP(darkline, 1, np.pi / 180, 120, minLineLength=int(0.6 * max(h, w)), maxLineGap=8)
    # big dark blobs away from the crack
    dark = (g < np.percentile(g, 8)).astype(np.uint8)
    dark[near] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    big_blobs = int((stats[1:, cv2.CC_STAT_AREA] > 0.01 * h * w).sum()) if n > 1 else 0
    return {
        "gt_width_median": float(np.median(widths)) if len(widths) else np.nan,
        "contrast_gap": float(gap),
        "illum_var": float(illum),
        "dark_frac": dark_frac,
        "lap_var": lapvar,
        "n_straight_lines": 0 if lines is None else int(len(lines)),
        "n_dark_blobs": big_blobs,
    }


def tag_dataset(ds: str, split: str = "test") -> pd.DataFrame:
    path = OUT / f"tags_{ds}.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"id": str})
    rows = []
    for ip, mp in list_pairs(ds, split):
        img, gt = load_pair(ip, mp)
        rows.append({"id": ip.stem, **image_tags(img, gt)})
    df = pd.DataFrame(rows)
    blur_thr = df.lap_var.quantile(0.15)
    tags = []
    for r in df.itertuples():
        t = []
        if r.gt_width_median <= 3:
            t.append("hairline")
        if r.contrast_gap < 0.6:
            t.append("low_contrast")
        if r.illum_var > 0.12 or r.dark_frac > 0.15:
            t.append("shadow")
        if r.lap_var <= blur_thr:
            t.append("blur")
        if r.n_straight_lines >= 1:
            t.append("joint?")
        if r.n_dark_blobs >= 1:
            t.append("stain?")
        tags.append(",".join(t))
    df["auto_tags"] = tags
    df["manual_tags"] = ""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def tags_for(ds: str) -> dict:
    df = tag_dataset(ds)
    out = {}
    for r in df.itertuples():
        t = r.manual_tags if isinstance(r.manual_tags, str) and r.manual_tags.strip() else r.auto_tags
        out[str(r.id)] = t if isinstance(t, str) else ""
    return out


# ------------------------------------------------------------------ drawing
def error_overlay(img, gt, pred, tol=2):
    """TP green (pred near GT), FP red (pred far from GT), FN blue (GT far from pred)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    out = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB) * 0.55).astype(np.uint8)
    out[pred & gt_d] = (40, 220, 40)
    out[pred & ~gt_d] = (235, 40, 40)
    out[gt & ~pr_d] = (50, 110, 255)
    return out


def load_pred(method, ds, img_id, shape):
    p = cv2.imread(str(RESULTS / method / ds / f"{img_id}.png"), cv2.IMREAD_GRAYSCALE)
    if p is None:
        return np.zeros(shape, bool)
    if p.shape != shape:
        p = cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return p > 127


def best_worst(method: str, ds: str, k: int = 3, n_cand: int = 8):
    per_path = RESULTS / "runs" / method / f"per_image_{ds}.csv"
    if not per_path.exists():
        return
    per = pd.read_csv(per_path, dtype={"id": str})
    per = per[per.gt_frac > 0.002]   # ignore near-empty labels when ranking
    per = per.sort_values("f1", ascending=False)
    tags = tags_for(ds)
    out = OUT / method
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.concat([per.head(n_cand).assign(kind="success"), per.tail(n_cand).assign(kind="failure")])
    cand["auto_tags"] = cand.id.astype(str).map(tags)
    cand.to_csv(out / f"{ds}_candidates.csv", index=False)

    pairs = {ip.stem: (ip, mp) for ip, mp in list_pairs(ds, "test")}
    picks = [("success", r) for r in per.head(k).itertuples()] + [("failure", r) for r in per.tail(k).itertuples()]
    fig, ax = plt.subplots(len(picks), 3, figsize=(13, 2.9 * len(picks)))
    for row, (kind, r) in zip(ax, picks):
        img, gt = load_pair(*pairs[str(r.id)])
        pred = load_pred(method, ds, r.id, gt.shape)
        row[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        row[0].set_title(f"{kind.upper()}  {r.id}   [{tags.get(str(r.id), '')}]", fontsize=8)
        row[1].imshow(gt, cmap="gray")
        row[1].set_title("ground truth", fontsize=8)
        row[2].imshow(error_overlay(img, gt, pred))
        row[2].set_title(f"F1 {r.f1:.3f}  P {r.precision:.2f}  R {r.recall:.2f}   (TP green / FP red / FN blue)", fontsize=8)
        for a in row:
            a.axis("off")
    fig.suptitle(f"{method} on {ds}: 3 best / 3 worst (2-px tolerance)")
    fig.tight_layout()
    fig.savefig(out / f"{ds}_best_worst.png", dpi=110)
    plt.close(fig)


def compare(methods: list[str], ds: str, n: int = 6, seed: int = 0):
    """Same images across methods: pick images where methods disagree most (max F1 spread)."""
    f1 = {}
    for m in methods:
        p = RESULTS / "runs" / m / f"per_image_{ds}.csv"
        if p.exists():
            f1[m] = pd.read_csv(p, dtype={"id": str}).set_index("id").f1
    if len(f1) < 2:
        return
    df = pd.DataFrame(f1).dropna()
    pick = (df.max(1) - df.min(1)).sort_values(ascending=False).index[:n]
    tags = tags_for(ds)
    pairs = {ip.stem: (ip, mp) for ip, mp in list_pairs(ds, "test")}
    ms = list(f1)
    fig, ax = plt.subplots(n, len(ms) + 2, figsize=(3.2 * (len(ms) + 2), 2.3 * n))
    for row, img_id in zip(ax, pick):
        img, gt = load_pair(*pairs[str(img_id)])
        row[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        row[0].set_title(f"{img_id} [{tags.get(str(img_id), '')}]", fontsize=7)
        row[1].imshow(gt, cmap="gray")
        row[1].set_title("GT", fontsize=7)
        for a, m in zip(row[2:], ms):
            a.imshow(error_overlay(img, gt, load_pred(m, ds, img_id, gt.shape)))
            a.set_title(f"{m}  F1 {df.loc[img_id, m]:.2f}", fontsize=7)
        for a in row:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"compare_{ds}.png", dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--datasets", nargs="*", default=["crack500", "deepcrack", "cfd"])
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    from .evaluate import all_methods

    methods = a.methods or all_methods()
    for ds in a.datasets:
        tag_dataset(ds)
        for m in methods:
            best_worst(m, ds)
        if a.compare:
            compare(methods, ds)
    print(f"cases -> {OUT}")


if __name__ == "__main__":
    main()
