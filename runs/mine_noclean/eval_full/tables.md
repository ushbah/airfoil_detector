# Full evaluation: train / validation / test

224 airfoils per split; noisy conditions use 5 noisy copies per airfoil (1,120 queries).
Confidence intervals are Wilson 95 % intervals counted over airfoils (conservative).

## Identification, 0.5% jitter, 30% dropout

| Model | Split | Top-1 % (95 % CI) | Top-5 % | Within one % | MRR | Macro P | Macro R | Macro F1 | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-NN baseline | train | 31.8 (26.0–38.1) | 60.2 | 70.4 | 0.441 | 0.704 | 0.318 | 0.414 | 0.411 |
| k-NN baseline | val | 36.5 (30.5–43.0) | 63.2 | 76.8 | 0.481 | 0.748 | 0.365 | 0.463 | 0.361 |
| k-NN baseline | test | 35.1 (29.1–41.5) | 64.1 | 73.6 | 0.467 | 0.719 | 0.351 | 0.444 | 0.378 |
| CNN regressor | train | 41.9 (35.6–48.4) | 71.1 | 80.3 | 0.542 | 0.751 | 0.419 | 0.510 | 0.298 |
| CNN regressor | val | 44.4 (38.0–50.9) | 71.4 | 82.0 | 0.564 | 0.742 | 0.444 | 0.532 | 0.270 |
| CNN regressor | test | 46.0 (39.6–52.5) | 71.8 | 80.3 | 0.573 | 0.771 | 0.460 | 0.548 | 0.260 |
| CNN classifier | train | 58.4 (51.8–64.7) | 87.7 | 84.8 | 0.708 | 0.877 | 0.584 | 0.672 | 0.112 |
| CNN classifier | val | 60.7 (54.2–66.9) | 88.8 | 86.2 | 0.725 | 0.867 | 0.607 | 0.684 | 0.090 |
| CNN classifier | test | 62.1 (55.6–68.2) | 89.2 | 84.5 | 0.738 | 0.872 | 0.621 | 0.700 | 0.085 |

## Macro F1 on the test split, every condition

| Condition | k-NN baseline | CNN regressor | CNN classifier |
| --- | --- | --- | --- |
| clean | 0.908 | 0.932 | 0.929 |
| 0.25% jitter, 30% dropout | 0.645 | 0.706 | 0.855 |
| 0.5% jitter, 30% dropout | 0.444 | 0.548 | 0.700 |
| 1% jitter, 30% dropout | 0.166 | 0.234 | 0.326 |
| 0.5% jitter + 3% TE cut | 0.156 | 0.289 | 0.587 |

## Top-1 accuracy (%) on the test split, every condition

| Condition | k-NN baseline | CNN regressor | CNN classifier |
| --- | --- | --- | --- |
| clean | 91.1 (86.6–94.1) | 93.3 (89.2–95.9) | 92.9 (88.7–95.6) |
| 0.25% jitter, 30% dropout | 56.1 (49.5–62.4) | 63.7 (57.3–69.8) | 81.3 (75.7–85.9) |
| 0.5% jitter, 30% dropout | 35.1 (29.1–41.5) | 46.0 (39.6–52.5) | 62.1 (55.6–68.2) |
| 1% jitter, 30% dropout | 11.4 (7.9–16.3) | 17.1 (12.8–22.6) | 24.6 (19.5–30.7) |
| 0.5% jitter + 3% TE cut | 11.2 (7.7–16.1) | 21.8 (16.9–27.6) | 49.9 (43.4–56.4) |

## CNN regressor parameter error, 0.5% jitter, 30% dropout (% chord)

| Split | m MAE | m RMSE | m R² | p MAE | p RMSE | p R² | t MAE | t RMSE | t R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0.372 | 0.522 | 0.951 | 4.491 | 7.840 | 0.908 | 0.419 | 0.546 | 0.990 |
| val | 0.368 | 0.509 | 0.963 | 4.334 | 7.317 | 0.931 | 0.465 | 0.601 | 0.988 |
| test | 0.394 | 0.546 | 0.954 | 3.991 | 7.308 | 0.926 | 0.429 | 0.546 | 0.990 |

## Open set ("no close match"), threshold 1.21 % chord

| Model | Split | ROC-AUC | Precision | Recall | F1 | False-positive rate |
| --- | --- | --- | --- | --- | --- | --- |
| k-NN baseline | train | 0.855 | 87.6 | 63.7 | 73.7 | 4.0 |
| k-NN baseline | val | 0.842 | 83.4 | 63.7 | 72.2 | 5.7 |
| k-NN baseline | test | 0.851 | 88.8 | 63.7 | 74.2 | 3.6 |
| CNN regressor | train | 0.855 | 87.6 | 63.7 | 73.7 | 4.0 |
| CNN regressor | val | 0.842 | 83.4 | 63.7 | 72.2 | 5.7 |
| CNN regressor | test | 0.851 | 88.8 | 63.7 | 74.2 | 3.6 |
| CNN classifier | train | 0.855 | 85.0 | 64.0 | 73.0 | 5.1 |
| CNN classifier | val | 0.841 | 80.0 | 64.0 | 71.1 | 7.1 |
| CNN classifier | test | 0.851 | 85.3 | 64.0 | 73.1 | 4.9 |

## Significance on the test split (exact McNemar test)

| Condition | Comparison | B right, A wrong | A right, B wrong | p-value |
| --- | --- | --- | --- | --- |
| clean | k-NN (A) vs regressor (B) | 5 | 0 | 6.25e-02 |
| clean | regressor (A) vs classifier (B) | 13 | 14 | 1.00e+00 |
| 0.25% jitter, 30% dropout | k-NN (A) vs regressor (B) | 130 | 44 | 4.67e-11 |
| 0.25% jitter, 30% dropout | regressor (A) vs classifier (B) | 247 | 50 | 1.77e-32 |
| 0.5% jitter, 30% dropout | k-NN (A) vs regressor (B) | 183 | 61 | 2.41e-15 |
| 0.5% jitter, 30% dropout | regressor (A) vs classifier (B) | 271 | 90 | 3.40e-22 |
| 1% jitter, 30% dropout | k-NN (A) vs regressor (B) | 128 | 64 | 4.50e-06 |
| 1% jitter, 30% dropout | regressor (A) vs classifier (B) | 182 | 98 | 5.85e-07 |
| 0.5% jitter + 3% TE cut | k-NN (A) vs regressor (B) | 159 | 41 | 1.33e-17 |
| 0.5% jitter + 3% TE cut | regressor (A) vs classifier (B) | 380 | 65 | 3.27e-55 |
