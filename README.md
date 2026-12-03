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
  visualize_data.py  dataset statistics + figures                      -> results/data_viz/
  preprocess.py      toggleable illumination flattening / denoise / CLAHE (shared by every method)
  augment.py         standard augmentation (flips, rotation, brightness, noise, blur), toggleable
  synth_cracks.py    procedural cracks with exact masks                 -> results/synth/
  classical.py       flatten -> median -> black-hat/Frangi -> Otsu -> blob filter -> skeleton widths
  deap_evolve.py     genetic programming of the filter chain (after Nishikawa et al. 2012)
  models.py          vanilla U-Net, ResNet34-U-Net (pretrained / random)
  losses.py          BCE, Dice+BCE, Focal+Dice
  train_unet.py      training / validation / prediction (Colab)
  sam_zeroshot.py    SAM 3 text-prompted ("crack") zero-shot (Colab)
  metrics.py         tolerant P/R/F1, mIoU, ODS/OIS, confusion matrix
  evaluate.py        THE evaluation script for every method -> results/tables/results_table.md
  cases.py           best/worst grids, cross-method comparison, cause tags -> results/cases/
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

# evaluate every method the same way + case analysis
.\.venv\Scripts\python.exe -m src.evaluate --all
.\.venv\Scripts\python.exe -m src.cases --compare
```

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

Same schedule for every run: 60 epochs, AdamW 3e-4, cosine, 320² crops (crack-biased), batch 16, seed 0.
Binary masks use the threshold that maximises F1 on **val** (never test).

## Evaluation protocol

Every method writes `results/<method>/<dataset>/<id>.png` (binary) and, where it has one, a score map in
`results/probs/<method>/<dataset>/`. `src/evaluate.py` computes precision / recall / F1 with a **2-px
matching tolerance**, strict mIoU, ODS, OIS and a tolerant confusion matrix, and rebuilds the results table
from the per-run logs in `results/runs/`. MixerCSeg (CVPR 2026) was retrained from its official code on our split and scored the same way
(`mixercseg` in the table: Crack500 / DeepCrack / CFD F1 0.791 / 0.864 / 0.632, below U-Net (b));
its reported numbers, why they are not directly comparable, and the retrain details:
[`results/tables/mixercseg_reported.md`](results/tables/mixercseg_reported.md).
