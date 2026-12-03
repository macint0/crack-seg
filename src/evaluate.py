"""The single evaluation script for every method.

Every method <name> writes, for each dataset <ds>:
    results/<name>/<ds>/<id>.png         binary mask (0/255)          -> P / R / F1 / mIoU / confusion
    results/probs/<name>/<ds>/<id>.png   score map (0..255), optional -> ODS / OIS
                                         (binary-only methods: the mask doubles as the score map)

    python -m src.evaluate --methods baseline a_resnet34 classical_frangi sam3
    python -m src.evaluate --all                       # every method folder found in results/

Writes results/runs/<name>/eval_<ds>.json + per_image_<ds>.csv and rebuilds results/results_table.{csv,md}
from all eval_*.json files (so the table can always be regenerated from logs).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .datasets import list_pairs
from .metrics import aggregate, image_counts
from .paths import RESULTS

DATASETS = [("crack500", "test"), ("deepcrack", "test"), ("cfd", "test")]
NON_METHOD_DIRS = {"runs", "probs", "status", "data_viz", "synth", "figures", "cases", "tables"}


def _one(args):
    img_id, gt_path, bin_path, prob_path, tol = args
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127
    b = cv2.imread(str(bin_path), cv2.IMREAD_GRAYSCALE)
    if b is None:
        b = np.zeros_like(gt, np.uint8)
    if b.shape != gt.shape:
        b = cv2.resize(b, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    p = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE) if prob_path and Path(prob_path).exists() else b
    if p.shape != gt.shape:
        p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    cb = image_counts((b > 127).astype(np.float32), gt, tol, img_id)
    cp = image_counts(p.astype(np.float32) / 255.0, gt, tol, img_id)
    return cb, cp


def evaluate_method(name: str, ds: str, split: str = "test", tol: int = 2, workers: int = 6) -> dict | None:
    bin_dir = RESULTS / name / ds
    if not bin_dir.exists():
        return None
    prob_dir = RESULTS / "probs" / name / ds
    pairs = list_pairs(ds, split)
    jobs = [(ip.stem, mp, bin_dir / f"{ip.stem}.png", prob_dir / f"{ip.stem}.png" if prob_dir.exists() else None, tol)
            for ip, mp in pairs]
    missing = sum(not j[2].exists() for j in jobs)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=16))
    bin_eval = aggregate([r[0] for r in res], threshold=0.5)      # binary mask: any t in (0,1) is the same
    prob_eval = aggregate([r[1] for r in res], threshold=None)
    s = {**bin_eval.summary, "ODS": prob_eval.summary["ODS"], "ODS_thr": prob_eval.summary["ODS_thr"],
         "OIS": prob_eval.summary["OIS"], "has_probs": prob_dir.exists(), "missing_preds": missing,
         "confusion_tol": bin_eval.confusion.tolist(), "tol": tol, "method": name, "dataset": ds}
    s.pop("threshold", None)
    out = RESULTS / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{ds}.json").write_text(json.dumps(s, indent=2))
    per = bin_eval.per_image.drop(columns=["best_f1"]).merge(
        prob_eval.per_image[["id", "best_f1"]], on="id")
    per.to_csv(out / f"per_image_{ds}.csv", index=False)
    return s


def build_table() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob("*/eval_*.json"))]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    cols = ["method", "dataset", "precision", "recall", "f1", "miou", "iou_crack", "ODS", "OIS", "n_images", "has_probs"]
    df = df[[c for c in cols if c in df]].sort_values(["dataset", "f1"], ascending=[True, False])
    (RESULTS / "tables").mkdir(exist_ok=True)
    df.to_csv(RESULTS / "tables" / "results_table.csv", index=False)
    md = ["# Results (tolerance 2 px; P/R/F1/mIoU from binary masks, ODS/OIS from score maps)", ""]
    for ds, g in df.groupby("dataset", sort=False):
        md += [f"## {ds}", "", g.drop(columns=["dataset"]).to_markdown(index=False, floatfmt=".4f"), ""]
    (RESULTS / "tables" / "results_table.md").write_text("\n".join(md), encoding="utf-8")
    seed_table(df)
    return df


# Seed-repeat groups: config -> runs (seed 0, 1, 2). Seed 0 of b/c is the night-1 run without a suffix.
SEED_GROUPS = {
    "(b) dice_bce, no synth": ["b_dicebce", "b_dicebce_s1", "b_dicebce_s2"],
    "(c) synth renderer v1": ["c_synth", "c_synth_s1", "c_synth_s2"],
    "(c) synth renderer v2": ["c_synthv2_s0", "c_synthv2_s1", "c_synthv2_s2"],
    # night 4: ladder steps and low-data (for low-data the seed also draws the training subset)
    "baseline U-Net, scratch, BCE": ["baseline", "baseline_s1", "baseline_s2"],
    "ResNet34-U-Net, random init, BCE": ["ctrl_r34_random", "ctrl_r34_random_s1", "ctrl_r34_random_s2"],
    "(a) ResNet34-U-Net, ImageNet, BCE": ["a_resnet34", "a_resnet34_s1", "a_resnet34_s2"],
    "25 % data, real only": ["low25", "low25_s1", "low25_s2"],
    "25 % data, + synth v1": ["low25_synth", "low25_synth_s1", "low25_synth_s2"],
    "10 % data, real only": ["low10", "low10_s1", "low10_s2"],
    "10 % data, + synth v1": ["low10_synth", "low10_synth_s1", "low10_synth_s2"],
}


def seed_table(df: pd.DataFrame) -> None:
    """Mean ± std (sample std over seeds) of test F1 / ODS per config -> results/tables/seed_repeats.{csv,md}."""
    rows = []
    for label, runs in SEED_GROUPS.items():
        for ds in df["dataset"].unique():
            g = df[(df["dataset"] == ds) & df["method"].isin(runs)]
            if g.empty:
                continue
            r = {"config": label, "dataset": ds, "n_seeds": len(g)}
            for m in ("f1", "ODS", "miou"):
                r[f"{m}_mean"], r[f"{m}_std"] = g[m].mean(), g[m].std(ddof=1) if len(g) > 1 else float("nan")
            r["f1_per_seed"] = " / ".join(f"{g.set_index('method').loc[x, 'f1']:.3f}" if x in set(g["method"]) else "-"
                                          for x in runs)
            rows.append(r)
    if not rows:
        return
    st = pd.DataFrame(rows)
    st.to_csv(RESULTS / "tables" / "seed_repeats.csv", index=False)
    md = ["# Seed repeats (test, tolerance 2 px): mean ± sample std over seeds 0/1/2", ""]
    for ds, g in st.groupby("dataset", sort=False):
        md += [f"## {ds}", "", "| config | seeds | F1 | ODS | mIoU | F1 per seed (0 / 1 / 2) |", "|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            md.append(f"| {r['config']} | {r['n_seeds']} | {r['f1_mean']:.3f} ± {r['f1_std']:.3f} | "
                      f"{r['ODS_mean']:.3f} ± {r['ODS_std']:.3f} | {r['miou_mean']:.3f} ± {r['miou_std']:.3f} | "
                      f"{r['f1_per_seed']} |")
        md.append("")
    (RESULTS / "tables" / "seed_repeats.md").write_text("\n".join(md), encoding="utf-8")


def all_methods() -> list[str]:
    # *smoke* runs are 16-image pipeline checks, not methods
    return sorted(p.name for p in RESULTS.iterdir() if p.is_dir() and p.name not in NON_METHOD_DIRS
                  and "smoke" not in p.name and any((p / ds).exists() for ds, _ in DATASETS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    methods = all_methods() if args.all else args.methods
    for m in methods:
        for ds, split in DATASETS:
            s = evaluate_method(m, ds, split, args.tol, args.workers)
            if s:
                print(f"{m:24s} {ds:10s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                      f"mIoU={s['miou']:.3f} ODS={s['ODS']:.3f} OIS={s['OIS']:.3f}"
                      + (f"  (missing {s['missing_preds']})" if s["missing_preds"] else ""))
    df = build_table()
    print(f"table: {len(df)} rows -> {RESULTS / 'tables' / 'results_table.md'}")


if __name__ == "__main__":
    main()
