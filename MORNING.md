# Morning report - Mon 30 Nov 22:05

## Jobs
- **done:** -
- **failed:** none
- **still queued / running:** baseline, a_resnet34, b_dicebce, ctrl_r34_random, b_focaldice, ctrl_noaug, c_synth, c_synth_noaug, gp_s0, gp_s0_apply, gp_s1, gp_s1_apply, gp_s2, gp_s2_apply

- baseline: training 22/60 (best val ODS 0.834)

## DEAP genetic programming

| run | state | gen | train fit | val F1 | best tree |
|---|---|---|---|---|---|
| gp_s0 | running | 81/250 | 0.667 | 0.701 | `gauss1(sub(open3(flat), erode3(add(stretch(gauss2(gauss2(erode3(img)))), stretch(img)))))` |

## Unified eval table (src/evaluate.py; F1 / ODS)

| method | dataset | F1 | ODS | mIoU |
|---|---|---|---|---|
| smoke_frangi | cfd | 0.359 | 0.280 | 0.553 |
| smoke_blackhat | cfd | 0.158 | 0.360 | 0.475 |
| smoke_blackhat | crack500 | 0.032 | 0.032 | 0.471 |
| smoke_frangi | crack500 | 0.007 | 0.031 | 0.473 |
| smoke_blackhat | deepcrack | 0.243 | 0.269 | 0.528 |
| smoke_frangi | deepcrack | 0.102 | 0.157 | 0.492 |

## Compute
- Colab: Current balance: 198.90 compute units | Usage rate: 1.24/hr

## Notes
- Colab reclaimed the first VM ~15 min after a test of mine disconnected its exec client; baseline restarted from scratch (~30 min T4 lost). Runner now keeps a client attached and mirrors last.pt every 10 min.

## What I need from you tonight
- [ ] Skim the synthetic samples: results/synth/samples_procedural.png and samples_pasted.png (realistic enough?)
