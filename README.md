# crack-seg — concrete crack segmentation

Image Processing course project (Chulalongkorn 2110431 / 2147329).
**Classical filter chain (hand-designed + DEAP-evolved) vs deep learning (U-Net ladder) vs zero-shot SAM 3**,
plus a procedural synthetic-crack generator measured as data augmentation.

Status of the overnight runs: [`MORNING.md`](MORNING.md) · queues: [`results/status/`](results/status/)

## Layout

```
src/
  paths.py           data / results / checkpoint locations (env-overridable)
  download_data.py   fetch + normalise Crack500, DeepCrack, CrackForest (CFD); fixed split in splits/
  datasets.py        dataset index + PyTorch Dataset shared by training and evaluation
  crack_geometry.py  skeleton / local width / length from binary masks
  visualize_data.py  dataset statistics + figures                      -> results/data_viz/
  preprocess.py      toggleable illumination flattening / denoise / CLAHE (shared by every method)
  augment.py         standard augmentation (flips, rotation, brightness, noise, blur), toggleable
  synth_cracks.py    procedural cracks with exact masks                 -> results/synth/
  classical.py       flatten -> median -> black-hat/Frangi -> Otsu -> blob filter -> skeleton widths
  deap_evolve.py     genetic programming of the filter chain (after Nishikawa et al. 2012)
  models.py          vanilla U-Net, ResNet34-U-Net (pretrained / random), MixerCSeg (via mixercseg_wrap.py)
  mixercseg_wrap.py  MixerCSeg (CVPR 2026) official code at a pinned commit, built + patched for Colab's CUDA 13
  losses.py          BCE, Dice+BCE, Focal+Dice
  train_unet.py      training / validation / prediction (Colab)
  sam_zeroshot.py    SAM 3 text-prompted ("crack") zero-shot (Colab)
  metrics.py         tolerant P/R/F1, mIoU, ODS/OIS, confusion matrix
  evaluate.py        THE evaluation script for every method -> results/tables/results_table.md
  cases.py           best/worst grids, cross-method comparison, cause tags -> results/cases/
  figures.py         headline table + report figures                   -> results/tables/headline.md, results/figures/
  stats.py           paired bootstrap CIs / p-values for every compared pair -> results/tables/significance.md
scripts/
  colab/queue_runner.py   unattended Colab job queue via the Colab CLI (run from WSL)
  local_queue.py          sequential local job queue (DEAP etc.)
  night_wrapup.py         evaluate + case grids + MORNING.md at the end of a night
  morning_report.py       MORNING.md from status/metrics files
queue/                    job lists (one job per line)
notebooks/train_colab.ipynb   browser fallback for the Colab queue (checkpoints on Drive)
splits/crack500.json      the exact train/val/test ids
results/                  tables, figures, run logs (committed); per-image masks are regenerated
```

## Running things

```powershell
# setup (Windows)
python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m src.download_data
.\.venv\Scripts\python.exe -m src.visualize_data

# classical (tunes on Crack500 val, then runs on all test sets) and DEAP
.\.venv\Scripts\python.exe -m src.classical --tune
.\.venv\Scripts\python.exe -m src.deap_evolve --name gp_s0 --seed 0
.\.venv\Scripts\python.exe -m src.deap_evolve --name gp_s0 --apply

# synthetic cracks: figures, or a dataset of N image/mask pairs
.\.venv\Scripts\python.exe -m src.synth_cracks --gallery
.\.venv\Scripts\python.exe -m src.synth_cracks --n 2000 --out data\synth

# GPU jobs (U-Net, SAM): from WSL, a queue file drives a Colab VM
#   wsl -d Ubuntu -- python3 scripts/colab/queue_runner.py queue/night1.txt

# evaluate every method the same way, then the report tables / figures / case grids
.\.venv\Scripts\python.exe -m src.evaluate --all
.\.venv\Scripts\python.exe -m src.figures
.\.venv\Scripts\python.exe -m src.stats
.\.venv\Scripts\python.exe -m src.cases --methods classical_blackhat gp_s0 baseline b_dicebce c_synthv2_s0 mixercseg sam3_crack --compare
```

Queues used for the reported runs: `queue/night1.txt` (ladder, controls, SAM 3, low-data), `queue/night2.txt`
(preprocessing ablation, seed repeats, renderer v2), `queue/night3.txt` (MixerCSeg), `queue/night4.txt`
(seed repeats for the ladder and low-data); DEAP ran locally from `queue/local_night1.txt` via
`scripts/local_queue.py`. Finished jobs are skipped
on rerun, and every run's config, history and metrics are in `results/runs/<name>/`.

## Data

| dataset | role | images | source |
|---|---|---|---|
| Crack500 | train / val / test | 1898 / 346 / 1124 crops (~640×360) | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) (Google Drive) |
| DeepCrack | cross-dataset test | 237 | [yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack) |
| CrackForest (CFD) | cross-dataset test | 118 | [cuilimeng/CrackForest-dataset](https://github.com/cuilimeng/CrackForest-dataset) |

Crack500 validation is carved from the official train+val crops, grouped by source photo (no photo straddles
train and val; seed 0, 15 %). The official test split is untouched. Exact ids: `splits/crack500.json`.
Note the label convention gap: Crack500 masks are wide (median local width ~15 px), CFD masks are ~2 px.

## Experiments

| id | change (cumulative ladder) |
|---|---|
| baseline | vanilla U-Net from scratch, BCE |
| (a) a_resnet34 | ImageNet-pretrained ResNet34 encoder |
| (b) b_dicebce | + Dice+BCE loss (b_focaldice: Focal+Dice alternative) |
| (c) c_synth | + synthetic cracks pasted online (p = 0.5) |
| controls | ctrl_r34_random (architecture without pretraining), ctrl_noaug, c_synth_noaug, low-data (25 % / 10 %) ± synth |
| pre_* | preprocessing ablation on the (b) config, one stage at a time |
| seed repeats | seeds 0/1/2 for every ladder step, (c) renderers v1/v2 and low-data ± synth -> `results/tables/seed_repeats.md` |
| mixercseg | MixerCSeg (CVPR 2026) retrained from its official code on our split, authors' recipe |

Same schedule for every U-Net run: 60 epochs, AdamW 3e-4, cosine, 320² crops (crack-biased), batch 16, seed 0
unless stated. MixerCSeg uses its authors' recipe instead (whole image resized to 512², batch 1, AdamW 5e-4,
PolyLR, 0.87 BCE + 0.13 Dice, no augmentation, 50 epochs). Every learned method keeps the epoch with the best
**val** ODS, and binary masks use the threshold that maximises F1 on **val** (never test).

## Evaluation protocol

Every method writes `results/<method>/<dataset>/<id>.png` (binary) and, where it has one, a score map in
`results/probs/<method>/<dataset>/`. `src/evaluate.py` computes precision / recall / F1 with a **2-px
matching tolerance**, strict mIoU, ODS, OIS and a tolerant confusion matrix, and rebuilds the results table
from the per-run logs in `results/runs/`. MixerCSeg (CVPR 2026) was retrained from its official code on our split and scored the same way
(`mixercseg` in the table: Crack500 / DeepCrack / CFD F1 0.791 / 0.864 / 0.632, below U-Net (b));
its reported numbers, why they are not directly comparable, and the retrain details:
[`results/tables/mixercseg_reported.md`](results/tables/mixercseg_reported.md).

## Results

Test sets, 2 px tolerance. F1 is at the Crack500-val threshold; ODS is threshold-free. ± is the sample std over
3 seeds where a config was repeated. Generated by `src/figures.py` ([`headline.md`](results/tables/headline.md));
every method and ablation is in [`results_table.md`](results/tables/results_table.md).

| family | method | seeds | Crack500 F1 | DeepCrack F1 | CFD F1 | Crack500 ODS | DeepCrack ODS | CFD ODS |
|---|---|---|---|---|---|---|---|---|
| classical | Black-hat chain (hand-tuned) | 1 | 0.396 | 0.789 | 0.623 | 0.296 | 0.774 | 0.599 |
| classical | DEAP-evolved chain | 3 | 0.650 ± 0.016 | 0.663 ± 0.071 | 0.316 ± 0.076 | 0.626 ± 0.059 | 0.698 ± 0.051 | 0.399 ± 0.023 |
| learned | U-Net baseline (scratch, BCE) | 3 | 0.802 ± 0.001 | 0.810 ± 0.033 | 0.709 ± 0.006 | 0.803 ± 0.001 | 0.833 ± 0.031 | 0.711 ± 0.006 |
| learned | U-Net (b) ResNet34 + Dice/BCE | 3 | 0.813 ± 0.002 | 0.894 ± 0.008 | 0.810 ± 0.007 | 0.814 ± 0.002 | 0.895 ± 0.007 | 0.812 ± 0.007 |
| learned | U-Net (c) + synthetic cracks v2 | 3 | 0.814 ± 0.005 | 0.896 ± 0.025 | 0.812 ± 0.014 | 0.815 ± 0.005 | 0.908 ± 0.012 | 0.831 ± 0.002 |
| learned | MixerCSeg, retrained (CVPR'26) | 1 | 0.791 | 0.864 | 0.632 | 0.792 | 0.866 | 0.646 |
| zero-shot | SAM 3, prompt 'crack' | 1 | 0.602 | 0.929 | 0.870 | 0.703 | 0.939 | 0.897 |

![Test F1 by method family](results/figures/headline_f1.png)

Findings (details and caveats in [`MORNING.md`](MORNING.md) notes and `results/tables/`). Every comparison below has a
paired bootstrap over test images (95 % CI, Holm-corrected p) in
[`significance.md`](results/tables/significance.md); "significant" means it survives that test.
CFD has only 118 test images, so differences under ~0.02 there cannot be resolved.

- **Classical chain:** hand-tuned black-hat works on thin, clean cracks (DeepCrack F1 0.79) and fails on
  textured asphalt (Crack500 0.40). DEAP evolution produces a Crack500 specialist (0.65 ± 0.02) that loses
  hairlines (CFD 0.32 ± 0.08), so tuning on one dataset trades away generalisation.
- **U-Net ladder** ([figure](results/figures/ladder.png), 3 seeds per step): the ResNet34 architecture drives
  DeepCrack (+0.074 F1 [+0.038, +0.115]), ImageNet pretraining drives CFD hairlines (+0.093 [+0.061, +0.125]),
  and the Dice/BCE loss change is not significant on any test set. Each change helps exactly one kind of shift.
- **Synthetic cracks** ([figure](results/figures/synth_seeds.png), [table](results/tables/seed_repeats.md)):
  with full data, 3 seeds show no F1 gain at the transferred threshold. Threshold-free ODS rises on the unseen
  datasets, significantly on DeepCrack (renderer v2 +0.013 [+0.006, +0.021]) but not on CFD (+0.019
  [-0.007, +0.047]). The model ranks crack pixels a little better out of domain, but the Crack500-tuned
  threshold does not carry that over. Where synthetic data clearly pays off is **low data**
  ([figure](results/figures/lowdata.png), 3 seeds, a different training subset per seed): with 10 % of
  Crack500, synthetic cracks raise CFD F1 from 0.694 to 0.763 (+0.069 [+0.059, +0.079]; positive for every
  seed). At 25 % the effect is gone on CFD and slightly negative on DeepCrack (-0.017 F1).
- **Preprocessing** ([figure](results/figures/preprocessing.png)) helps the classical chain on CFD (CLAHE
  +0.14 F1) and never helps the U-Net (CLAHE -0.07 on CFD). Illumination flattening hurts both on Crack500.
- **SAM 3 zero-shot** is the best method on both unseen datasets (DeepCrack 0.93, CFD 0.87) and fails on
  Crack500's textured asphalt (0.60: 322 of 1124 images get no instance under any of 3 prompts), so its failure
  mode is texture, not crack width. Caveat: its web-scale training data may include public crack datasets.
- **MixerCSeg retrained on our split** reproduces its paper's Crack500 level (F1 0.791 vs 0.776 reported) but
  stays below a tuned U-Net and generalises much worse (CFD 0.632 vs 0.810). It overfits after about epoch 14
  ([figure](results/figures/mixercseg_val_curve.png)). Single seed; see
  [`mixercseg_reported.md`](results/tables/mixercseg_reported.md).

Qualitative grids: `results/cases/compare_<dataset>.png` show the same images across the 7 headline methods
(images where they disagree most). Overlay: green = predicted crack within 2 px of GT, red = false positive,
blue = missed GT. Per-method best/worst grids: `results/cases/<method>/`.

