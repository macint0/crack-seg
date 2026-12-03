# Headline results (test, 2 px tolerance)

F1 at the threshold chosen on Crack500 val; ODS = best F1 over a single dataset-wide threshold (threshold-free). ± = sample std over 3 seeds where repeated. Full table: `results_table.md`.

| family | method | seeds | Crack500 F1 | DeepCrack F1 | CFD F1 | Crack500 ODS | DeepCrack ODS | CFD ODS |
|---|---|---|---|---|---|---|---|---|
| classical | Black-hat chain (hand-tuned) | 1 | 0.396 | 0.789 | 0.623 | 0.296 | 0.774 | 0.599 |
| classical | DEAP-evolved chain | 3 | 0.650 ± 0.016 | 0.663 ± 0.071 | 0.316 ± 0.076 | 0.626 ± 0.059 | 0.698 ± 0.051 | 0.399 ± 0.023 |
| learned | U-Net baseline (scratch, BCE) | 3 | 0.802 ± 0.001 | 0.810 ± 0.033 | 0.709 ± 0.006 | 0.803 ± 0.001 | 0.833 ± 0.031 | 0.711 ± 0.006 |
| learned | U-Net (b) ResNet34 + Dice/BCE | 3 | 0.813 ± 0.002 | 0.894 ± 0.008 | 0.810 ± 0.007 | 0.814 ± 0.002 | 0.895 ± 0.007 | 0.812 ± 0.007 |
| learned | U-Net (c) + synthetic cracks v2 | 3 | 0.814 ± 0.005 | 0.896 ± 0.025 | 0.812 ± 0.014 | 0.815 ± 0.005 | 0.908 ± 0.012 | 0.831 ± 0.002 |
| learned | MixerCSeg, retrained (CVPR'26) | 1 | 0.791 | 0.864 | 0.632 | 0.792 | 0.866 | 0.646 |
| zero-shot | SAM 3, prompt 'crack' | 1 | 0.602 | 0.929 | 0.870 | 0.703 | 0.939 | 0.897 |
