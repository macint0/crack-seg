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
their released prediction maps cannot be scored on our test set without leakage. So instead of using their checkpoints we retrained MixerCSeg from its official code on our split (below).

## MixerCSeg retrained on OUR split, scored by OUR evaluation (Dec 3)

Official code @ `7ad3fd6`, authors' recipe (whole image resized to 512 x 512 inside the wrapper, batch 1, AdamW 5e-4,
wd 0.01, PolyLR, 0.87 BCE + 0.13 Dice, no augmentation, 50 epochs, seed 0). One change: the epoch is picked on our
val set (best val ODS = epoch 14), not on test as in their `main.py`. Threshold 0.28 from val. Same 2 px tolerance,
native-resolution scoring and 99-threshold sweep as every other method. One seed only. Run: `results/runs/mixercseg/`.

| test set | method | P | R | F1 | mIoU | ODS | OIS |
|---|---|---|---|---|---|---|---|
| Crack500 | **MixerCSeg (ours, retrained)** | 0.768 | 0.816 | 0.791 | 0.765 | 0.792 | 0.804 |
| Crack500 | U-Net (b) dice_bce, 3 seeds | | | 0.813 ± 0.002 | | | |
| Crack500 | MixerCSeg as reported (their split) | | | 0.776 | 0.782 | 0.728 | 0.748 |
| DeepCrack (unseen) | **MixerCSeg (ours, retrained)** | 0.832 | 0.897 | 0.864 | 0.800 | 0.866 | 0.881 |
| DeepCrack (unseen) | U-Net (b) dice_bce, 3 seeds | | | 0.894 ± 0.008 | | 0.895 ± 0.007 | |
| CFD (unseen) | **MixerCSeg (ours, retrained)** | 0.586 | 0.686 | 0.632 | 0.618 | 0.646 | 0.646 |
| CFD (unseen) | U-Net (b) dice_bce, 3 seeds | | | 0.810 ± 0.007 | | 0.812 ± 0.007 | |

Reading:
- **Reproduction is credible.** Retrained on our split, MixerCSeg's Crack500 F1 (0.791) is close to what the paper
  reports on its own split (0.776), so the integration is behaving like the authors' model.
- **Under one protocol our U-Net beats it.** Crack500 F1 0.813 vs 0.791. The paper's U-Net baseline (F1 0.54) is far
  below what a tuned U-Net gets here (0.80-0.82), so the paper's margin over U-Net reflects a weak baseline, not
  only the architecture.
- **It generalises worse.** DeepCrack -0.03 F1 and CFD -0.18 F1 vs U-Net (b). Likely causes (not separately
  ablated): no augmentation in the recipe, the non-uniform 640x360 -> 512x512 resize, and a 2.5M-param model
  that overfits after ~15 epochs (val ODS 0.841 at epoch 14 -> 0.820 at epoch 49 while train loss keeps falling).
- DeepCrack here is cross-dataset (never trained on); the paper's 0.92 is in-domain, so not comparable.

Engineering note: VMamba's selective-scan CUDA kernel does not build on Colab's 2026 image as shipped (CUDA 13
removed `cub::CTA_SYNC` / `cub::LaneId`; torch headers need C++20). `src/mixercseg_wrap.py` patches both with
exact equivalents; a 16-image check gives the same loss and val metrics as the pure-PyTorch scan, ~80x faster.
Training: ~17 min/epoch on an L4, 50 epochs ~ 11 h.
