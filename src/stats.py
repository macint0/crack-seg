"""Paired bootstrap over test images for the comparisons the report makes.

    python -m src.stats            -> results/tables/significance.{csv,md}

Why: seed repeats (results/tables/seed_repeats.md) show training noise, but not whether a gap would
survive a different sample of test images. Here every comparison resamples the test images with
replacement (B = 2000, the same resample for both sides, so it is paired) and recomputes the
dataset-level metrics exactly as src/evaluate.py does: tolerant P/R summed over images, F1 at the
method's binary mask, ODS = best F1 over the 99 thresholds of the score map.

A side with several seeds enters as the mean over its seeds; image resampling is shared across seeds.
So the CI covers test-image sampling; seed spread is reported separately in seed_repeats.md.
p is the two-sided bootstrap p (2 x the smaller tail, floor 1/B); 'holm' marks the comparisons that stay
below 0.05 after a Holm correction over all rows of one dataset.

Training ablations use the same number of seeds on both sides (the smaller count, seed 0 first), so
until a config is repeated its comparison is seed 0 vs seed 0. Headline rows compare a method against
every seed of the other side (SAM 3 and the black-hat chain are deterministic; MixerCSeg has one seed). Per-image counts are cached in results/.cache/counts/ (gitignored); delete it after re-predicting.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import list_pairs
from .evaluate import DATASETS, _one
from .metrics import thr_index
from .paths import RESULTS

CACHE = RESULTS / ".cache" / "counts"
OP = thr_index(0.5)          # binary masks: every threshold in (0, 1) gives the same counts


def seeds(name: str, alt: tuple[str, ...] = ("_s1", "_s2")) -> list[str]:
    """name plus whichever of its seed repeats exist (seed 0 = the run without a suffix)."""
    return [r for r in [name] + [name + a for a in alt] if (RESULTS / r).is_dir()]


# (group, label, A runs, B runs): the reported difference is A - B
def comparisons() -> list[tuple[str, str, list[str], list[str]]]:
    return [
        ("ladder", "ResNet34 architecture (random init) vs vanilla U-Net", seeds("ctrl_r34_random"), seeds("baseline")),
        ("ladder", "ImageNet pretraining (a) vs random init", seeds("a_resnet34"), seeds("ctrl_r34_random")),
        ("ladder", "Dice+BCE loss (b) vs BCE (a)", seeds("b_dicebce"), seeds("a_resnet34")),
        ("synth", "(c) synth v2 vs (b)", ["c_synthv2_s0", "c_synthv2_s1", "c_synthv2_s2"], seeds("b_dicebce")),
        ("synth", "(c) synth v1 vs (b)", seeds("c_synth"), seeds("b_dicebce")),
        ("low-data", "25 % data: + synth vs real only", seeds("low25_synth"), seeds("low25")),
        ("low-data", "10 % data: + synth vs real only", seeds("low10_synth"), seeds("low10")),
        ("preprocessing", "U-Net (b): CLAHE vs none (seed 0)", ["pre_clahe"], ["b_dicebce"]),
        ("preprocessing", "Black-hat chain: CLAHE vs none", ["classical_blackhat_pre_clahe"], ["classical_blackhat_pre_none"]),
        ("headline", "DEAP-evolved vs hand-tuned black-hat", ["gp_s0", "gp_s1", "gp_s2"], ["classical_blackhat"]),
        ("headline", "SAM 3 zero-shot vs U-Net (b)", ["sam3_crack"], seeds("b_dicebce")),
        ("headline", "MixerCSeg (retrained) vs U-Net (b)", ["mixercseg"], seeds("b_dicebce")),
        ("headline", "SAM 3 zero-shot vs U-Net (c) synth v2", ["sam3_crack"], ["c_synthv2_s0", "c_synthv2_s1", "c_synthv2_s2"]),
    ]


def counts(run: str, ds: str, split: str = "test", workers: int = 6) -> dict[str, np.ndarray]:
    """Per-image counts of one run on one dataset (cached). Arrays are n_images long (x 99 for 'p_*')."""
    f = CACHE / f"{run}__{ds}.npz"
    if f.exists():
        return dict(np.load(f))
    bin_dir, prob_dir = RESULTS / run / ds, RESULTS / "probs" / run / ds
    jobs = [(ip.stem, mp, bin_dir / f"{ip.stem}.png", prob_dir / f"{ip.stem}.png" if prob_dir.exists() else None, 2)
            for ip, mp in list_pairs(ds, split)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=16))
    cb, cp = [r[0] for r in res], [r[1] for r in res]
    out = {
        "ng": np.array([c.ng for c in cb], np.int64),
        "b_np": np.array([c.np_[OP] for c in cb], np.int64),
        "b_tpp": np.array([c.tp_pred[OP] for c in cb], np.int64),
        "b_tpg": np.array([c.tp_gt[OP] for c in cb], np.int64),
        "p_np": np.stack([c.np_ for c in cp]).astype(np.int64),
        "p_tpp": np.stack([c.tp_pred for c in cp]).astype(np.int64),
        "p_tpg": np.stack([c.tp_gt for c in cp]).astype(np.int64),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def _f1(tpp, np_, tpg, ng):
    p = np.divide(tpp, np_, out=np.zeros(np.shape(np_), float), where=np.asarray(np_) > 0)
    r = np.divide(tpg, ng, out=np.zeros(np.shape(tpg), float), where=np.asarray(ng) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def metrics_under(W: np.ndarray, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """F1 (binary mask) and ODS for every row of resampling weights W (B x n)."""
    ng = W @ c["ng"]
    f1 = _f1(W @ c["b_tpp"], W @ c["b_np"], W @ c["b_tpg"], ng)
    ods = _f1(W @ c["p_tpp"], W @ c["p_np"], W @ c["p_tpg"], ng[:, None]).max(1)
    return f1, ods


def holm(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    order, m = np.argsort(p), len(p)
    keep, ok = np.zeros(m, bool), True
    for i, j in enumerate(order):
        ok = ok and p[j] <= alpha / (m - i)
        keep[j] = ok
    return keep


def run(B: int = 2000, seed: int = 0, workers: int = 6) -> pd.DataFrame:
    rows = []
    for ds, split in DATASETS:
        n = len(list_pairs(ds, split))
        rng = np.random.default_rng(seed)
        W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
        ones = np.ones((1, n))
        for group, label, A, Bruns in comparisons():
            if group != "headline":              # training ablations: same seeds on both sides (seed 0 first)
                k = min(len(A), len(Bruns))
                A, Bruns = A[:k], Bruns[:k]
            if not A or not Bruns or not all((RESULTS / r / ds).is_dir() for r in A + Bruns):
                continue
            side = {}
            for k, runs in (("A", A), ("B", Bruns)):
                cs = [counts(r, ds, split, workers) for r in runs]
                obs = np.mean([metrics_under(ones, c) for c in cs], 0)[:, 0]     # (f1, ods) on the full set
                bs = np.mean([metrics_under(W, c) for c in cs], 0)               # (2, B)
                side[k] = (obs, bs)
            for mi, m in enumerate(("f1", "ODS")):
                d_obs = side["A"][0][mi] - side["B"][0][mi]
                d = side["A"][1][mi] - side["B"][1][mi]
                p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"dataset": ds, "group": group, "comparison": label, "metric": m,
                             "A": "+".join(A), "B": "+".join(Bruns), "seeds_A": len(A), "seeds_B": len(Bruns),
                             "A_value": side["A"][0][mi], "B_value": side["B"][0][mi],
                             "diff": d_obs, "ci_lo": lo, "ci_hi": hi, "p": min(p, 1.0)})
    df = pd.DataFrame(rows)
    df["holm"] = False
    for (ds, m), g in df.groupby(["dataset", "metric"]):
        df.loc[g.index, "holm"] = holm(g["p"].to_numpy())
    return df


def write(df: pd.DataFrame, B: int) -> None:
    out = RESULTS / "tables"
    df.to_csv(out / "significance.csv", index=False)
    md = ["# Paired bootstrap over test images (B = %d, 2 px tolerance)" % B, "",
          "Difference = A - B. 95 % CI from resampling test images (paired); a side with several seeds is the",
          "mean over its seeds. * = p < 0.05 after Holm correction over the rows of that dataset and metric.",
          "The CI covers test-image sampling only; seed spread: [seed_repeats.md](seed_repeats.md).", ""]
    for ds, _ in DATASETS:
        g = df[df.dataset == ds]
        if g.empty:
            continue
        md += [f"## {ds}", "", "| comparison | seeds A/B | F1 diff [95 % CI] | p | ODS diff [95 % CI] | p |",
               "|---|---|---|---|---|---|"]
        for label, h in g.groupby("comparison", sort=False):
            f, o = h[h.metric == "f1"].iloc[0], h[h.metric == "ODS"].iloc[0]
            cell = lambda r: (f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", f"{_p(r['p'], B)}{'*' if r['holm'] else ''}")
            md.append(f"| {label} | {f['seeds_A']}/{f['seeds_B']} | {cell(f)[0]} | {cell(f)[1]} | {cell(o)[0]} | {cell(o)[1]} |")
        md.append("")
    (out / "significance.md").write_text("\n".join(md), encoding="utf-8")


def _p(p: float, B: int) -> str:
    return f"<{1 / B:.4f}".rstrip("0") if p <= 1 / B else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    df = run(a.B, workers=a.workers)
    write(df, a.B)
    # sanity: the observed values must equal the results table (same counting as evaluate.py)
    tab = pd.read_csv(RESULTS / "tables" / "results_table.csv").set_index(["method", "dataset"])
    worst = 0.0
    for _, r in df[df.seeds_A + df.seeds_B == 2].iterrows():
        col = "f1" if r.metric == "f1" else "ODS"
        if (r.A, r.dataset) in tab.index:
            worst = max(worst, abs(tab.loc[(r.A, r.dataset), col] - r.A_value))
    print(df[["dataset", "comparison", "metric", "diff", "ci_lo", "ci_hi", "p", "holm"]].to_string(index=False))
    print(f"max |value - results_table| over single-run rows: {worst:.2e}")


if __name__ == "__main__":
    main()
