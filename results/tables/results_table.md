# Results (tolerance 2 px; P/R/F1/mIoU from binary masks, ODS/OIS from score maps)

## cfd

| method                                 |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------------------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_blackhat_pre_clahe           |      0.7766 |   0.7430 | 0.7595 | 0.6773 |      0.3697 | 0.6011 | 0.6284 |        118 | True        |
| classical_blackhat_pre_all             |      0.7831 |   0.7064 | 0.7428 | 0.6776 |      0.3703 | 0.6109 | 0.6694 |        118 | True        |
| classical_frangi                       |      0.6461 |   0.7349 | 0.6876 | 0.6554 |      0.3285 | 0.6313 | 0.6893 |        118 | True        |
| classical_blackhat_pre_median          |      0.7083 |   0.6623 | 0.6845 | 0.6570 |      0.3310 | 0.6026 | 0.6598 |        118 | True        |
| classical_blackhat_pre_bilateral       |      0.5420 |   0.7501 | 0.6293 | 0.6276 |      0.2814 | 0.6135 | 0.6672 |        118 | True        |
| classical_blackhat_pre_flatten_closing |      0.7285 |   0.5521 | 0.6281 | 0.6351 |      0.2858 | 0.5923 | 0.6154 |        118 | True        |
| classical_blackhat_pre_flatten         |      0.7254 |   0.5472 | 0.6238 | 0.6334 |      0.2825 | 0.5930 | 0.6164 |        118 | True        |
| classical_blackhat                     |      0.6927 |   0.5659 | 0.6229 | 0.6329 |      0.2823 | 0.5991 | 0.6231 |        118 | True        |
| classical_blackhat_pre_none            |      0.6927 |   0.5659 | 0.6229 | 0.6329 |      0.2823 | 0.5991 | 0.6231 |        118 | True        |
| gp_s1                                  |      0.2526 |   0.6603 | 0.3654 | 0.5221 |      0.1195 | 0.3862 | 0.5037 |        118 | True        |
| gp_s0                                  |      0.2570 |   0.5722 | 0.3547 | 0.5282 |      0.1206 | 0.3842 | 0.4540 |        118 | True        |

## crack500

| method                                 |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------------------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| gp_s1                                  |      0.6526 |   0.6771 | 0.6647 | 0.6874 |      0.4223 | 0.6650 | 0.7228 |       1124 | True        |
| gp_s0                                  |      0.6119 |   0.6997 | 0.6528 | 0.6765 |      0.4048 | 0.6553 | 0.7220 |       1124 | True        |
| classical_blackhat                     |      0.3868 |   0.4050 | 0.3957 | 0.5548 |      0.1801 | 0.2961 | 0.3631 |       1124 | True        |
| classical_blackhat_pre_none            |      0.3868 |   0.4050 | 0.3957 | 0.5548 |      0.1801 | 0.2961 | 0.3631 |       1124 | True        |
| classical_blackhat_pre_median          |      0.3641 |   0.4330 | 0.3956 | 0.5563 |      0.1881 | 0.2979 | 0.3672 |       1124 | True        |
| classical_blackhat_pre_clahe           |      0.3194 |   0.4654 | 0.3788 | 0.5451 |      0.1735 | 0.2337 | 0.2964 |       1124 | True        |
| classical_blackhat_pre_bilateral       |      0.3059 |   0.4900 | 0.3766 | 0.5460 |      0.1831 | 0.2997 | 0.3764 |       1124 | True        |
| classical_blackhat_pre_flatten_closing |      0.3451 |   0.3071 | 0.3250 | 0.5335 |      0.1376 | 0.2468 | 0.3202 |       1124 | True        |
| classical_blackhat_pre_flatten         |      0.2853 |   0.2489 | 0.2658 | 0.5155 |      0.1043 | 0.2039 | 0.2897 |       1124 | True        |
| classical_blackhat_pre_all             |      0.2286 |   0.2781 | 0.2510 | 0.5086 |      0.1036 | 0.1764 | 0.2558 |       1124 | True        |
| classical_frangi                       |      0.1004 |   0.1777 | 0.1283 | 0.4721 |      0.0429 | 0.1366 | 0.1837 |       1124 | True        |

## deepcrack

| method                                 |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------------------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_blackhat                     |      0.8301 |   0.7519 | 0.7891 | 0.7481 |      0.5211 | 0.7742 | 0.8834 |        237 | True        |
| classical_blackhat_pre_none            |      0.8301 |   0.7519 | 0.7891 | 0.7481 |      0.5211 | 0.7742 | 0.8834 |        237 | True        |
| classical_blackhat_pre_flatten_closing |      0.8582 |   0.7134 | 0.7791 | 0.7402 |      0.5052 | 0.7498 | 0.8730 |        237 | True        |
| classical_blackhat_pre_median          |      0.8315 |   0.7240 | 0.7740 | 0.7393 |      0.5040 | 0.8032 | 0.8978 |        237 | True        |
| classical_blackhat_pre_bilateral       |      0.8088 |   0.7371 | 0.7713 | 0.7415 |      0.5088 | 0.8019 | 0.8990 |        237 | True        |
| classical_blackhat_pre_clahe           |      0.7288 |   0.8166 | 0.7702 | 0.7458 |      0.5206 | 0.6610 | 0.8085 |        237 | True        |
| classical_blackhat_pre_all             |      0.7912 |   0.7445 | 0.7671 | 0.7398 |      0.5068 | 0.6656 | 0.8150 |        237 | True        |
| classical_blackhat_pre_flatten         |      0.8298 |   0.6808 | 0.7480 | 0.7176 |      0.4625 | 0.6832 | 0.8338 |        237 | True        |
| gp_s0                                  |      0.7462 |   0.6957 | 0.7201 | 0.7107 |      0.4550 | 0.7315 | 0.8541 |        237 | True        |
| gp_s1                                  |      0.7964 |   0.6011 | 0.6851 | 0.6967 |      0.4255 | 0.7237 | 0.8274 |        237 | True        |
| classical_frangi                       |      0.7656 |   0.5680 | 0.6522 | 0.6359 |      0.3060 | 0.5853 | 0.7201 |        237 | True        |
