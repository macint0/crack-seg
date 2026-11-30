# crack-seg — concrete crack segmentation

Image Processing course project (Chulalongkorn 2110431 / 2147329).
**Classical filter chain vs deep learning (U-Net) vs zero-shot SAM**, plus a procedural
synthetic-crack generator used as data augmentation.

## Layout

```
src/
  paths.py           data / results / checkpoint locations (env-overridable)
  download_data.py   fetch + normalise Crack500, DeepCrack, CrackForest (CFD)
  visualize_data.py  dataset statistics + figures -> results/data_viz/
  preprocess.py      toggleable illumination flattening / denoise / CLAHE
  crack_geometry.py  skeleton + local width
  datasets.py        pair indexing, augmentation, torch Dataset
  metrics.py         tolerant P/R/F1, mIoU, ODS/OIS, confusion matrix (shared by all methods)
  models.py          vanilla U-Net, ResNet34-U-Net
  losses.py          BCE, Dice+BCE, Focal+Dice
  train_unet.py      training / validation / prediction (runs on Colab)
notebooks/
  train_colab.ipynb  clone repo, pull data, train, checkpoint to Drive
results/             tables + figures (committed); results/preds/ is ignored
data/                datasets (gitignored)
```

## Setup (local, Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m src.download_data
.\.venv\Scripts\python.exe -m src.visualize_data
```

## Data

| dataset | role | images | source |
|---|---|---|---|
| Crack500 | train / val / test | 1898 / 346 / 1124 crops (640×360) | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) (Google Drive) |
| DeepCrack | cross-dataset test | 237 | [yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack) |
| CrackForest (CFD) | cross-dataset test | 118 | [cuilimeng/CrackForest-dataset](https://github.com/cuilimeng/CrackForest-dataset) |

Crack500 validation is carved from the official train+val crops, grouped by source photo so crops of one
photo never straddle train and val (seed 0, 15 %). The official test split is untouched.

## Evaluation protocol

Every method outputs a score map in [0, 1]. `src/metrics.py` sweeps 99 thresholds and reports
precision / recall / F1 with a **2-px matching tolerance**, strict mIoU, ODS, OIS and a tolerant confusion matrix.
