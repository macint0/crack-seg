# Morning report — Mon 30 Nov 21:41

## Jobs
- **done:** —
- **failed:** none
- **still queued / running:** baseline, a_resnet34, b_dicebce, ctrl_r34_random, b_focaldice, ctrl_noaug, c_synth, c_synth_noaug, gp_s0, gp_s0_apply, gp_s1, gp_s1_apply, gp_s2, gp_s2_apply

- baseline: training 37/60 (best val ODS 0.848)

## DEAP genetic programming

| run | state | gen | train fit | val F1 | best tree |
|---|---|---|---|---|---|
| gp_s0 | running | 33/250 | 0.637 | 0.640 | `gauss1(sub(med5(close3(invert(add(stretch(gauss2(img)), img)))), img))` |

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
- Colab: Current balance: 199.34 compute units | Usage rate: 0.00/hr

## What I need from you tonight
- nothing blocking — just read this
