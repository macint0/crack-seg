# Results (tolerance 2 px; P/R/F1/mIoU from binary masks, ODS/OIS from score maps)

## cfd

| method             |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_frangi   |      0.6461 |   0.7349 | 0.6876 | 0.6554 |      0.3285 | 0.6313 | 0.6893 |        118 | True        |
| classical_blackhat |      0.6927 |   0.5659 | 0.6229 | 0.6329 |      0.2823 | 0.5991 | 0.6231 |        118 | True        |

## crack500

| method             |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_blackhat |      0.3868 |   0.4050 | 0.3957 | 0.5548 |      0.1801 | 0.2961 | 0.3631 |       1124 | True        |
| classical_frangi   |      0.1004 |   0.1777 | 0.1283 | 0.4721 |      0.0429 | 0.1366 | 0.1837 |       1124 | True        |

## deepcrack

| method             |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-------------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_blackhat |      0.8301 |   0.7519 | 0.7891 | 0.7481 |      0.5211 | 0.7742 | 0.8834 |        237 | True        |
| classical_frangi   |      0.7656 |   0.5680 | 0.6522 | 0.6359 |      0.3060 | 0.5853 | 0.7201 |        237 | True        |
