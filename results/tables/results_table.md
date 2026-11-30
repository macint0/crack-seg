# Results (tolerance 2 px; P/R/F1/mIoU from binary masks, ODS/OIS from score maps)

## cfd

| method           |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-----------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_frangi |      0.6461 |   0.7349 | 0.6876 | 0.6554 |      0.3285 | 0.6313 | 0.6893 |        118 | True        |

## crack500

| method           |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-----------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_frangi |      0.1004 |   0.1777 | 0.1283 | 0.4721 |      0.0429 | 0.1366 | 0.1837 |       1124 | True        |

## deepcrack

| method           |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:-----------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| classical_frangi |      0.7656 |   0.5680 | 0.6522 | 0.6359 |      0.3060 | 0.5853 | 0.7201 |        237 | True        |
