"""Final report tables + figures, rebuilt from results/tables/results_table.csv and the run logs.

    python -m src.figures          -> results/tables/headline.{csv,md}, results/figures/*.png

Everything here is derived from files src/evaluate.py already wrote, so it can be rerun at any time.
Test F1 is at the threshold picked on Crack500 val (2 px tolerance); ODS is threshold-free.
Error bars / ± are the sample std over seeds 0/1/2 where a config was repeated, otherwise single-seed.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .paths import RESULTS  # noqa: E402

FIG = RESULTS / "figures"
DS = ["crack500", "deepcrack", "cfd"]
DS_LABEL = {"crack500": "Crack500 (in-domain)", "deepcrack": "DeepCrack (unseen)", "cfd": "CFD (unseen)"}

# validated categorical slots 1-3 (dataviz reference palette, light; all-pairs CVD dE >= 9.2).
# Slot 3 is < 3:1 on white -> every chart that uses it carries direct value labels.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# One representative row per method family (seeded configs -> all seeds).
FAMILIES = [
    ("classical", "Black-hat chain (hand-tuned)", ["classical_blackhat"]),
    ("classical", "DEAP-evolved chain", ["gp_s0", "gp_s1", "gp_s2"]),
    ("learned", "U-Net baseline (scratch, BCE)", ["baseline", "baseline_s1", "baseline_s2"]),
    ("learned", "U-Net (b) ResNet34 + Dice/BCE", ["b_dicebce", "b_dicebce_s1", "b_dicebce_s2"]),
    ("learned", "U-Net (c) + synthetic cracks v2", ["c_synthv2_s0", "c_synthv2_s1", "c_synthv2_s2"]),
    ("learned", "MixerCSeg, retrained (CVPR'26)", ["mixercseg"]),
    ("zero-shot", "SAM 3, prompt 'crack'", ["sam3_crack"]),
]
GROUP_COLOR = {"classical": C1, "learned": C2, "zero-shot": C3}


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
        "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    })


def load() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "tables" / "results_table.csv")


def stat(df, runs, ds, col):
    v = df[(df.dataset == ds) & df.method.isin(runs)][col]
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def seeded(df, name):
    """name plus its seed repeats (name_s1, name_s2) that are in the results table."""
    return [r for r in (name, f"{name}_s1", f"{name}_s2") if r in set(df.method)]


def val(df, run, ds, col="f1"):
    v = df[(df.dataset == ds) & (df.method == run)][col]
    return float(v.iloc[0]) if len(v) else np.nan


# ---------------------------------------------------------------- headline table
def headline_table(df):
    rows = []
    for group, label, runs in FAMILIES:
        r = {"family": group, "method": label, "runs": " ".join(runs)}
        for ds in DS:
            for col in ("f1", "ODS", "miou"):
                m, s, n = stat(df, runs, ds, col)
                r[f"{ds}_{col}"], r[f"{ds}_{col}_std"] = m, s
            r["n_seeds"] = n
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "tables" / "headline.csv", index=False)

    def cell(r, ds, col):
        m, s = r[f"{ds}_{col}"], r[f"{ds}_{col}_std"]
        return f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"

    md = ["# Headline results (test, 2 px tolerance)", "",
          "F1 at the threshold chosen on Crack500 val; ODS = best F1 over a single dataset-wide threshold "
          "(threshold-free). ± = sample std over 3 seeds where repeated. Full table: `results_table.md`.", "",
          "| family | method | seeds | Crack500 F1 | DeepCrack F1 | CFD F1 | Crack500 ODS | DeepCrack ODS | CFD ODS |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        md.append(f"| {r['family']} | {r['method']} | {r['n_seeds']} | "
                  + " | ".join(cell(r, ds, "f1") for ds in DS) + " | "
                  + " | ".join(cell(r, ds, "ODS") for ds in DS) + " |")
    (RESULTS / "tables" / "headline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return t


# ---------------------------------------------------------------- figures
def fig_headline(t):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, ds in zip(axes, DS):
        m, s = t[f"{ds}_f1"].to_numpy(), t[f"{ds}_f1_std"].to_numpy()
        cols = [GROUP_COLOR[g] for g in t.family]
        ax.barh(y, m, height=0.62, color=cols, edgecolor="white", linewidth=1)
        ax.errorbar(m, y, xerr=np.nan_to_num(s), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
        for yi, mi, si in zip(y, m, s):
            ax.text(mi + (0 if np.isnan(si) else si) + 0.012, yi, f"{mi:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 1.05)
        ax.set_title(DS_LABEL[ds], loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("test F1")
    axes[0].set_yticks(y, t.method)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    fig.legend(handles, ["classical", "learned (trained on Crack500)", "zero-shot"], loc="lower center",
               ncol=3, bbox_to_anchor=(0.55, -0.08))
    fig.suptitle("Test F1 by method family (error bars: ±1 std over 3 seeds where repeated)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "headline_f1.png")
    plt.close(fig)


LADDER = [("baseline", "U-Net\nscratch, BCE"), ("ctrl_r34_random", "+ ResNet34\narchitecture"),
          ("a_resnet34", "+ ImageNet\npretraining"), ("b_dicebce", "+ Dice/BCE\nloss"),
          ("c_synth", "+ synthetic\ncracks (v1)")]


def fig_ladder(df):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(LADDER))
    runs = [seeded(df, r) for r, _ in LADDER]
    n = min(len(r) for r in runs)
    runs = [r[:n] for r in runs]          # same number of seeds at every step (seed 0 only until all repeated)
    # value labels: at each step the highest series is labelled above, the lowest below, and the middle one
    # on whichever side has more room once error bars are counted. Series are dodged a little in x so
    # error bars of near-equal points don't sit on top of each other.
    ms = {ds: [stat(df, r, ds, "f1") for r in runs] for ds in DS}
    v = {ds: [m for m, _, _ in ms[ds]] for ds in DS}
    e = {ds: [0 if np.isnan(sd) else sd for _, sd, _ in ms[ds]] for ds in DS}
    ends = {ds: v[ds][-1] for ds in DS}
    dodge = {"crack500": -0.08, "deepcrack": 0.0, "cfd": 0.08}
    side = {ds: [None] * len(x) for ds in DS}
    for i in range(len(x)):
        top, mid, bot = sorted(DS, key=lambda d: -v[d][i])
        side[top][i], side[bot][i] = True, False
        room_up = (v[top][i] - e[top][i]) - (v[mid][i] + e[mid][i])
        room_dn = (v[mid][i] - e[mid][i]) - (v[bot][i] + e[bot][i])
        side[mid][i] = room_up >= room_dn
    for ds, c in zip(DS, (C1, C2, C3)):
        xs = x + dodge[ds]
        ax.errorbar(xs, v[ds], yerr=e[ds], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, elinewidth=1.2,
                    capsize=3)
        for xi, vi, ei, up in zip(xs, v[ds], e[ds], side[ds]):
            ax.annotate(f"{vi:.2f}", (xi, vi + (ei if up else -ei)), textcoords="offset points",
                        xytext=(0, 5 if up else -13), ha="center", fontsize=7.5, color=INK)
    # end labels: Crack500 and CFD finish close together -> the higher one goes up, the other down
    hi_ds = "crack500" if ends["crack500"] >= ends["cfd"] else "cfd"
    for ds in DS:
        shift = 0.0 if ds == "deepcrack" else (0.011 if ds == hi_ds else -0.011)
        ax.text(x[-1] + 0.22, ends[ds] + shift, DS_LABEL[ds], va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [lbl for _, lbl in LADDER])
    ax.set_xlim(-0.3, len(LADDER) + 0.9)
    ax.set_ylim(0.62, 0.96)
    ax.set_ylabel("test F1")
    ax.grid(axis="x", visible=False)
    seeds_txt = "seed 0" if n == 1 else f"mean ± 1 std over {n} seeds"
    ax.set_title(f"U-Net ladder, one change at a time ({seeds_txt})", loc="left")
    fig.savefig(FIG / "ladder.png")
    plt.close(fig)


SEEDS = [("(b) no synth", ["b_dicebce", "b_dicebce_s1", "b_dicebce_s2"], C1),
         ("(c) synth v1", ["c_synth", "c_synth_s1", "c_synth_s2"], C2),
         ("(c) synth v2", ["c_synthv2_s0", "c_synthv2_s1", "c_synthv2_s2"], C3)]


def fig_synth_seeds(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, col, title in zip(axes, ("f1", "ODS"), ("F1 at the Crack500-val threshold", "ODS (threshold-free)")):
        for k, (lbl, runs, c) in enumerate(SEEDS):
            xs = np.arange(len(DS)) + (k - 1) * 0.22
            ms = [stat(df, runs, ds, col) for ds in DS]
            ax.errorbar(xs, [m for m, _, _ in ms], yerr=[s for _, s, _ in ms], fmt="o", color=c, ms=7,
                        mec="white", mew=1.2, elinewidth=1.6, capsize=3, label=lbl)
            for xi, (m, _, _) in zip(xs, ms):
                ax.annotate(f"{m:.3f}", (xi, m), textcoords="offset points", xytext=(9, -3), fontsize=7,
                            color=INK2, rotation=90)
        ax.set_xticks(np.arange(len(DS)), [DS_LABEL[d].replace(" (", "\n(") for d in DS])
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("test score (mean ± 1 std, 3 seeds)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Synthetic cracks: no gain at a fixed threshold; +0.01-0.02 ODS on unseen datasets",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "synth_seeds.png")
    plt.close(fig)


PRE = ["flatten", "median", "bilateral", "clahe", "all"]


def fig_preprocessing(df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    x = np.arange(len(PRE))
    for ax, ds in zip(axes, DS):
        cb, ub = val(df, "classical_blackhat_pre_none", ds), val(df, "b_dicebce", ds)
        dc = [val(df, f"classical_blackhat_pre_{p}", ds) - cb for p in PRE]
        du = [val(df, f"pre_{p}", ds) - ub for p in PRE]
        for off, d, c, lbl in ((-0.19, dc, C1, "classical black-hat"), (0.19, du, C2, "U-Net (b)")):
            ax.bar(x + off, d, width=0.36, color=c, edgecolor="white", linewidth=1, label=lbl)
            for xi, di in zip(x + off, d):
                ax.text(xi, di + (0.006 if di >= 0 else -0.006), "0" if abs(di) < 0.005 else f"{di:+.2f}", ha="center",
                        va="bottom" if di >= 0 else "top", fontsize=6.8, color=INK)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, ["flatten", "median", "bilateral", "CLAHE", "all"])
        ax.grid(axis="x", visible=False)
        ax.set_title(DS_LABEL[ds], loc="left")
    axes[0].set_ylabel("Δ test F1 vs no preprocessing")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Preprocessing helps the classical chain in places (CLAHE on CFD) and never helps the U-Net",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "preprocessing.png")
    plt.close(fig)


def fig_lowdata(df):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    frac = [10, 25, 100]
    real = [seeded(df, r) for r in ("low10", "low25", "b_dicebce")]
    syn = [seeded(df, r) for r in ("low10_synth", "low25_synth", "c_synth")]
    n = min(len(r) for r in real + syn)
    real, syn = [r[:n] for r in real], [r[:n] for r in syn]     # same seeds at every point
    for ax, ds in zip(axes, DS):
        sr, ss = [stat(df, r, ds, "f1") for r in real], [stat(df, r, ds, "f1") for r in syn]
        vr, vs = [m for m, _, _ in sr], [m for m, _, _ in ss]
        for st_, other, c, lbl, dx in ((sr, vs, C1, "real only", -0.03), (ss, vr, C2, "+ synthetic cracks (v1)", 0.03)):
            v = [m for m, _, _ in st_]
            e = [0 if np.isnan(s) else s for _, s, _ in st_]
            xf = [f * 10 ** dx for f in frac]           # small log-space dodge so the error bars don't overlap
            ax.errorbar(xf, v, yerr=e, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, elinewidth=1.2,
                        capsize=3, label=lbl)
            for f, vi, ei, oi in zip(xf, v, e, other):   # the higher of the two points is labelled above
                up = vi >= oi
                ax.annotate(f"{vi:.2f}", (f, vi + (ei if up else -ei)), textcoords="offset points",
                            xytext=(0, 5 if up else -12), ha="center", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(frac, [f"{f}%" for f in frac])
        ax.minorticks_off()
        ax.set_title(DS_LABEL[ds], loc="left")
        ax.set_xlabel("share of Crack500 train used")
    axes[0].set_ylabel("test F1 (seed 0)" if n == 1 else f"test F1 (mean ± 1 std, {n} seeds)")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - 0.03, hi + 0.015)   # room for the labels
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(LOWDATA_TITLE if n == 1 else f"Low data: synthetic cracks lift CFD at 10 % only ({n} seeds, a different subset per seed)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "lowdata.png")
    plt.close(fig)


LOWDATA_TITLE = "Low-data regime: synthetic cracks help CFD at 10 % only (single seed)"


def fig_mixercseg_curve():
    hm = pd.read_csv(RESULTS / "runs" / "mixercseg" / "history.csv")
    hb = pd.read_csv(RESULTS / "runs" / "b_dicebce" / "history.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for h, c, lbl, off in ((hb, C1, "U-Net (b), seed 0", (-150, 8)), (hm, C2, "MixerCSeg (authors' recipe)", (10, -60))):
        ax.plot(h.epoch, h.val_ODS, color=c, lw=2, label=lbl)
        i = h.val_ODS.idxmax()
        ax.plot(h.epoch[i], h.val_ODS[i], "o", color=c, ms=7, mec="white", mew=1.2)
        ax.annotate(f"best {h.val_ODS[i]:.3f} @ epoch {int(h.epoch[i])}", (h.epoch[i], h.val_ODS[i]),
                    textcoords="offset points", xytext=off, fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7) if off[1] < 0 else None)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val ODS (Crack500 val)")
    ax.set_ylim(0.74, 0.88)
    ax.legend(loc="lower right")
    ax.set_title("MixerCSeg peaks early and overfits; the selected checkpoint is the val-best epoch", loc="left")
    fig.savefig(FIG / "mixercseg_val_curve.png")
    plt.close(fig)


def main():
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    t = headline_table(df)
    fig_headline(t)
    fig_ladder(df)
    fig_synth_seeds(df)
    fig_preprocessing(df)
    fig_lowdata(df)
    fig_mixercseg_curve()
    print((RESULTS / "tables" / "headline.md").read_text(encoding="utf-8"))
    print(f"figures -> {FIG}: {sorted(p.name for p in FIG.glob('*.png'))}")


if __name__ == "__main__":
    main()
