# Results (tolerance 2 px; P/R/F1/mIoU from binary masks, ODS/OIS from score maps)

## cfd

| method         |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| smoke_frangi   |      0.7638 |   0.2344 | 0.3587 | 0.5528 |      0.1212 | 0.2805 | 0.1742 |        118 | True        |
| smoke_blackhat |      0.0998 |   0.3830 | 0.1583 | 0.4749 |      0.0521 | 0.3598 | 0.2316 |        118 | True        |

## crack500

| method         |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| smoke_blackhat |      0.0737 |   0.0201 | 0.0316 | 0.4715 |      0.0129 | 0.0319 | 0.0137 |       1124 | True        |
| smoke_frangi   |      0.1567 |   0.0035 | 0.0069 | 0.4725 |      0.0013 | 0.0315 | 0.0056 |       1124 | True        |

## deepcrack

| method         |   precision |   recall |     f1 |   miou |   iou_crack |    ODS |    OIS |   n_images | has_probs   |
|:---------------|------------:|---------:|-------:|-------:|------------:|-------:|-------:|-----------:|:------------|
| smoke_blackhat |      0.2824 |   0.2125 | 0.2425 | 0.5276 |      0.1187 | 0.2687 | 0.1286 |        237 | True        |
| smoke_frangi   |      0.7666 |   0.0545 | 0.1018 | 0.4921 |      0.0268 | 0.1567 | 0.0565 |        237 | True        |
