"""Dataset visualisation for the report.

    python -m src.visualize_data                  # all datasets that are downloaded
    python -m src.visualize_data --samples 6

Writes to results/data_viz/:
    dataset_stats.csv / .md      per dataset+split: #images, size, crack-pixel ratio, width stats
    crack_ratio_hist.png         per-image crack-pixel ratio distribution (log x)
    crack_width_dist.png         distribution of local crack width (px) along skeletons
    samples_<dataset>.png        image | mask | overlay | skeleton coloured by width
    preprocessing_demo.png       effect of each preprocessing stage on one Crack500 image
"""
from __future__ import annotations

import argparse
import random

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from .crack_geometry import crack_widths, width_map
from .datasets import list_pairs, load_pair
from .paths import DATA, DATASETS, RESULTS
from .preprocess import PreprocessConfig, black_hat, preprocess

OUT = RESULTS / "data_viz"
COLORS = {"crack500": "#1f77b4", "deepcrack": "#d62728", "cfd": "#2ca02c"}


def available() -> list[tuple[str, str]]:
    out = []
    for ds, splits in DATASETS.items():
        for sp in splits:
            if (DATA / ds / sp / "images").exists():
                out.append((ds, sp))
    return out


def collect(ds: str, sp: str) -> tuple[dict, np.ndarray, np.ndarray]:
    pairs = list_pairs(ds, sp)
    ratios, widths, sizes, n_empty = [], [], [], 0
    for ip, mp in tqdm(pairs, desc=f"{ds}/{sp}", leave=False):
        img, m = load_pair(ip, mp)
        sizes.append(img.shape[:2])
        r = m.mean()
        ratios.append(r)
        n_empty += r == 0
        widths.append(crack_widths(m))
    ratios = np.array(ratios)
    widths = np.concatenate(widths) if widths else np.array([])
    hs, ws = zip(*sizes)
    row = {
        "dataset": ds,
        "split": sp,
        "images": len(pairs),
        "size (HxW)": f"{int(np.median(hs))}x{int(np.median(ws))}" + ("" if len(set(sizes)) == 1 else " (median)"),
        "crack px % mean": 100 * ratios.mean(),
        "crack px % median": 100 * np.median(ratios),
        "crack px % max": 100 * ratios.max(),
        "imgs w/o crack": int(n_empty),
        "width px median": float(np.median(widths)) if len(widths) else np.nan,
        "width px p90": float(np.percentile(widths, 90)) if len(widths) else np.nan,
        "width px max": float(widths.max()) if len(widths) else np.nan,
    }
    return row, ratios, widths


def plot_ratio_hist(ratios: dict, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.logspace(-4, 0, 50)
    for key, r in ratios.items():
        ds = key.split("/")[0]
        r = r[r > 0]
        ax.hist(r, bins=bins, histtype="step", lw=2, label=f"{key} (n={len(r)})", color=COLORS.get(ds), density=True,
                ls="-" if key.endswith(("train", "test")) else "--")
    ax.set_xscale("log")
    ax.set_xlabel("fraction of pixels labelled crack (per image)")
    ax.set_ylabel("density")
    ax.set_title("Class imbalance: cracks are a few % of pixels")
    ax.axvline(0.05, color="gray", ls=":", lw=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_width_dist(widths: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Widths from a distance transform are quantised (mostly odd integers), so a histogram
    # shows a comb; the empirical CDF on a log axis shows the spread without that artefact.
    keys = list(widths)
    for key in keys:
        ds = key.split("/")[0]
        w = np.sort(widths[key])
        axes[0].plot(w, np.linspace(0, 1, len(w)), lw=2, label=key, color=COLORS.get(ds),
                     ls="-" if key.endswith(("train", "test")) else "--")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("local crack width (px, sampled along skeleton)")
    axes[0].set_ylabel("fraction of centre-line with width <= x")
    axes[0].set_title("Crack width spread (ECDF)")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    axes[1].boxplot([widths[k] for k in keys], showfliers=False)
    axes[1].set_xticks(range(1, len(keys) + 1), keys)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("width (px, log)")
    axes[1].set_title("Width per dataset (whiskers 1.5 IQR, no outliers)")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overlay(img, mask, color=(0, 0, 255), alpha=0.6):
    out = img.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def plot_samples(ds: str, sp: str, n: int, path, seed=0):
    pairs = list_pairs(ds, sp)
    rng = random.Random(seed)
    pick = rng.sample(pairs, min(n, len(pairs)))
    fig, axes = plt.subplots(len(pick), 4, figsize=(14, 2.8 * len(pick)))
    axes = np.atleast_2d(axes)
    for row, (ip, mp) in zip(axes, pick):
        img, m = load_pair(ip, mp)
        sk, w = width_map(m)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        row[0].imshow(rgb)
        row[0].set_title(f"{ip.stem}  ({100 * m.mean():.2f}% crack)", fontsize=8)
        row[1].imshow(m, cmap="gray")
        row[1].set_title("ground-truth mask", fontsize=8)
        row[2].imshow(cv2.cvtColor(overlay(img, m), cv2.COLOR_BGR2RGB))
        row[2].set_title("overlay", fontsize=8)
        row[3].imshow(rgb * 0 + 20)
        ys, xs = np.nonzero(sk)
        sc = row[3].scatter(xs, ys, c=w[sk], s=1, cmap="turbo", vmin=1, vmax=max(5, np.percentile(w[sk], 98)) if len(xs) else 5)
        row[3].set_xlim(0, m.shape[1]); row[3].set_ylim(m.shape[0], 0)
        row[3].set_title("skeleton coloured by width (px)", fontsize=8)
        fig.colorbar(sc, ax=row[3], fraction=0.03)
        for a in row:
            a.axis("off")
    fig.suptitle(f"{ds} / {sp}: random samples", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing(path, image_id="20160329_111111_641_361"):
    pairs = list_pairs("crack500", "test")
    ip, mp = next((p for p in pairs if p[0].stem == image_id), pairs[0])
    img, m = load_pair(ip, mp)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    stages = [
        ("raw (gray)", gray),
        ("flatten: median", preprocess(gray, PreprocessConfig(flatten="median", denoise=None, clahe=False))),
        ("flatten: closing", preprocess(gray, PreprocessConfig(flatten="closing", denoise=None, clahe=False))),
        ("+ median denoise", preprocess(gray, PreprocessConfig(flatten="median", denoise="median", clahe=False))),
        ("+ bilateral denoise", preprocess(gray, PreprocessConfig(flatten="median", denoise="bilateral", clahe=False))),
        ("+ CLAHE (full default)", preprocess(gray, PreprocessConfig())),
        ("black-hat of default", black_hat(preprocess(gray, PreprocessConfig()), 15)),
        ("ground truth", (m * 255).astype(np.uint8)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.5))
    for a, (t, im) in zip(axes.ravel(), stages):
        a.imshow(im, cmap="gray")
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle(f"Preprocessing stages on {ip.stem}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = available()
    if not todo:
        raise SystemExit("No data found - run `python -m src.download_data` first.")

    rows, ratios, widths = [], {}, {}
    for ds, sp in todo:
        row, r, w = collect(ds, sp)
        rows.append(row)
        ratios[f"{ds}/{sp}"] = r
        widths[f"{ds}/{sp}"] = w
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dataset_stats.csv", index=False)
    (OUT / "dataset_stats.md").write_text(df.to_markdown(index=False, floatfmt=".2f"))
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    plot_ratio_hist(ratios, OUT / "crack_ratio_hist.png")
    plot_width_dist(widths, OUT / "crack_width_dist.png")
    for ds in sorted({d for d, _ in todo}):
        sp = "train" if (ds, "train") in todo else "test"
        plot_samples(ds, sp, args.samples, OUT / f"samples_{ds}.png")
    if ("crack500", "test") in todo:
        plot_preprocessing(OUT / "preprocessing_demo.png")
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
