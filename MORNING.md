# Morning report - Mon 30 Nov 22:37

## Jobs
- **done:** -
- **failed:** none
- **still queued / running:** baseline, a_resnet34, b_dicebce, ctrl_r34_random, b_focaldice, ctrl_noaug, c_synth, c_synth_noaug, pre_flatten, pre_median, pre_bilateral, pre_clahe, pre_all, gp_s0, gp_s0_apply, gp_s1, gp_s1_apply, gp_s2, gp_s2_apply

## Deep / zero-shot runs (F1 @ val threshold, 2 px tol.)

| run | val ODS | Crack500 | DeepCrack | CFD |
|---|---|---|---|---|
| baseline | 0.852 | 0.802 | 0.773 | 0.702 |


## DEAP genetic programming

| run | state | gen | train fit | val F1 | best tree |
|---|---|---|---|---|---|
| gp_s0 | running | 148/250 | 0.670 | 0.705 | `gauss1(sub(gauss2(open3(flat)), erode3(add(stretch(gauss2(gauss2(erode3(img)))), stretch(i` |

## Unified eval table (src/evaluate.py; F1 / ODS)

| method | dataset | F1 | ODS | mIoU |
|---|---|---|---|---|
| classical_frangi | cfd | 0.688 | 0.631 | 0.655 |
| classical_blackhat | cfd | 0.623 | 0.599 | 0.633 |
| classical_blackhat | crack500 | 0.396 | 0.296 | 0.555 |
| classical_frangi | crack500 | 0.128 | 0.137 | 0.472 |
| classical_blackhat | deepcrack | 0.789 | 0.774 | 0.748 |
| classical_frangi | deepcrack | 0.652 | 0.585 | 0.636 |

## Compute
- Colab: Current balance: 198.28 compute units | Usage rate: 1.24/hr

## Notes
- Colab reclaimed the first VM ~15 min after a test of mine disconnected its exec client; baseline restarted from scratch (~30 min T4 lost). Runner now keeps a client attached and mirrors last.pt every 10 min.
- Classical (tuned on Crack500 val) test F1, 2 px tol: black-hat Crack500 0.40 / DeepCrack 0.79 / CFD 0.62; Frangi 0.13 / 0.65 / 0.69. Preprocessing HURT classical on Crack500 val (0.27 with vs 0.40 without).
- Skeleton width estimates: median abs error 0.8 px (CFD), 2 px (DeepCrack), 13 px (Crack500: labels much wider than the dark crack core).
- SAM 3 (facebook/sam3, transformers) used instead of 3.1: the 3.1 release has no transformers weights and its update targets video tracking. CPU smoke test on 4 images: F1 0.92-0.96.
- Baseline U-Net (scratch, BCE) test F1 @ val threshold 0.41: Crack500 0.80 / DeepCrack 0.77 / CFD 0.70 (2 px tol). Note MixerCSeg's paper reports U-Net Crack500 F1 0.54 under a different split/protocol - see results/tables/mixercseg_reported.md.

## What I need from you tonight
- [ ] Skim the synthetic samples: results/synth/samples_procedural.png and samples_pasted.png (realistic enough?)
