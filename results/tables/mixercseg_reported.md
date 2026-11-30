# MixerCSeg (CVPR 2026) — reported numbers

Source: Zhao et al., "MixerCSeg: An Efficient Mixer Architecture for Crack Segmentation via Decoupled
Mamba Attention", CVPR 2026, arXiv:2603.01361v1, **Table 1** (Sec. 4.3). Columns as in the paper (no P/R reported).

| method (as reported) | dataset | mIoU | ODS | OIS | F1 |
|---|---|---|---|---|---|
| MixerCSeg | Crack500 | 0.7824 | 0.7281 | 0.7483 | 0.7755 |
| SCSegamba | Crack500 | 0.7778 | 0.7244 | 0.7370 | 0.7553 |
| U-Net | Crack500 | 0.7105 | 0.6238 | 0.6610 | 0.5410 |
| MixerCSeg | DeepCrack | 0.9151 | 0.9094 | 0.9197 | 0.9205 |
| SCSegamba | DeepCrack | 0.9022 | 0.8938 | 0.8990 | 0.9110 |
| U-Net | DeepCrack | 0.8987 | 0.8868 | 0.8940 | 0.8999 |

## Why these are not directly comparable with our table

| | MixerCSeg paper | this project |
|---|---|---|
| Crack500 split | all 3368 crops pooled, **random 7:1:2** split | official crops: test = official 1124, val carved from train grouped by photo |
| resolution | resized to 512 x 512 | native 640 x 360 (no resize) |
| DeepCrack | trained **and** tested on DeepCrack (random split) | never trained on; cross-dataset test on the official 237 test images |
| matching tolerance | not stated | 2 px |
| ODS/OIS threshold rule, mIoU definition | not stated | 99-threshold sweep; mIoU = mean(crack IoU, background IoU), strict |

Their random split means MixerCSeg's Crack500 test images overlap our training images (and vice versa), so
their released prediction maps cannot be scored on our test set without leakage. A fair comparison needs
their released checkpoint re-run on our official test split (Dec 3 stretch goal; needs their VMamba CUDA kernels).
