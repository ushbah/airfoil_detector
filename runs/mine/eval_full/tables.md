# Full evaluation: train / validation / test

224 airfoils per split; noisy conditions use 5 noisy copies per airfoil (1,120 queries).
Confidence intervals are Wilson 95 % intervals counted over airfoils (conservative).

## Identification, 0.5% jitter, 30% dropout

| Model | Split | Top-1 % (95 % CI) | Top-5 % | Within one % | MRR | Macro P | Macro R | Macro F1 | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-NN baseline | train | 31.8 (26.0–38.1) | 60.2 | 70.4 | 0.441 | 0.704 | 0.318 | 0.414 | 0.405 |
| k-NN baseline | val | 36.5 (30.5–43.0) | 63.2 | 76.8 | 0.481 | 0.748 | 0.365 | 0.463 | 0.355 |
| k-NN baseline | test | 35.1 (29.1–41.5) | 64.1 | 73.6 | 0.467 | 0.719 | 0.351 | 0.444 | 0.372 |
| CNN regressor | train | 42.2 (35.9–48.8) | 70.4 | 80.9 | 0.543 | 0.759 | 0.422 | 0.512 | 0.288 |
| CNN regressor | val | 45.1 (38.7–51.6) | 72.9 | 80.9 | 0.568 | 0.750 | 0.451 | 0.536 | 0.258 |
| CNN regressor | test | 45.4 (39.1–52.0) | 72.3 | 78.9 | 0.566 | 0.766 | 0.454 | 0.541 | 0.258 |
| CNN classifier | train | 58.1 (51.6–64.4) | 87.2 | 84.8 | 0.708 | 0.895 | 0.581 | 0.673 | 0.112 |
| CNN classifier | val | 58.7 (52.1–64.9) | 87.8 | 86.4 | 0.714 | 0.847 | 0.587 | 0.667 | 0.101 |
| CNN classifier | test | 62.2 (55.7–68.3) | 88.9 | 84.8 | 0.735 | 0.876 | 0.622 | 0.698 | 0.077 |

## Macro F1 on the test split, every condition

| Condition | k-NN baseline | CNN regressor | CNN classifier |
| --- | --- | --- | --- |
| clean | 0.908 | 0.932 | 0.942 |
| 0.25% jitter, 30% dropout | 0.645 | 0.703 | 0.862 |
| 0.5% jitter, 30% dropout | 0.444 | 0.541 | 0.698 |
| 1% jitter, 30% dropout | 0.166 | 0.230 | 0.338 |
| 0.5% jitter + 3% TE cut | 0.156 | 0.278 | 0.592 |

## Top-1 accuracy (%) on the test split, every condition

| Condition | k-NN baseline | CNN regressor | CNN classifier |
| --- | --- | --- | --- |
| clean | 91.1 (86.6–94.1) | 93.3 (89.2–95.9) | 94.2 (90.3–96.6) |
| 0.25% jitter, 30% dropout | 56.1 (49.5–62.4) | 63.2 (56.7–69.3) | 81.9 (76.3–86.4) |
| 0.5% jitter, 30% dropout | 35.1 (29.1–41.5) | 45.4 (39.1–52.0) | 62.2 (55.7–68.3) |
| 1% jitter, 30% dropout | 11.4 (7.9–16.3) | 16.8 (12.5–22.2) | 25.6 (20.4–31.7) |
| 0.5% jitter + 3% TE cut | 11.2 (7.7–16.1) | 21.2 (16.4–27.1) | 50.3 (43.8–56.8) |

## CNN regressor parameter error, 0.5% jitter, 30% dropout (% chord)

| Split | m MAE | m RMSE | m R² | p MAE | p RMSE | p R² | t MAE | t RMSE | t R² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0.385 | 0.520 | 0.952 | 4.668 | 7.369 | 0.919 | 0.337 | 0.414 | 0.994 |
| val | 0.379 | 0.519 | 0.962 | 4.465 | 7.262 | 0.932 | 0.333 | 0.409 | 0.994 |
| test | 0.406 | 0.555 | 0.952 | 4.223 | 7.066 | 0.930 | 0.322 | 0.403 | 0.995 |

## Open set ("no close match"), threshold 1.18 % chord

| Model | Split | ROC-AUC | Precision | Recall | F1 | False-positive rate |
| --- | --- | --- | --- | --- | --- | --- |
| k-NN baseline | train | 0.855 | 86.1 | 64.0 | 73.4 | 4.6 |
| k-NN baseline | val | 0.842 | 80.3 | 64.0 | 71.2 | 7.0 |
| k-NN baseline | test | 0.851 | 85.7 | 64.0 | 73.3 | 4.8 |
| CNN regressor | train | 0.855 | 86.1 | 64.0 | 73.4 | 4.6 |
| CNN regressor | val | 0.842 | 80.3 | 64.0 | 71.2 | 7.0 |
| CNN regressor | test | 0.851 | 85.7 | 64.0 | 73.3 | 4.8 |
| CNN classifier | train | 0.855 | 81.9 | 64.7 | 72.3 | 6.4 |
| CNN classifier | val | 0.841 | 77.3 | 64.7 | 70.4 | 8.5 |
| CNN classifier | test | 0.850 | 82.2 | 64.7 | 72.4 | 6.2 |

## Significance on the test split (exact McNemar test)

| Condition | Comparison | B right, A wrong | A right, B wrong | p-value |
| --- | --- | --- | --- | --- |
| clean | k-NN (A) vs regressor (B) | 6 | 1 | 1.25e-01 |
| clean | regressor (A) vs classifier (B) | 14 | 12 | 8.45e-01 |
| 0.25% jitter, 30% dropout | k-NN (A) vs regressor (B) | 128 | 48 | 1.36e-09 |
| 0.25% jitter, 30% dropout | regressor (A) vs classifier (B) | 253 | 44 | 7.90e-37 |
| 0.5% jitter, 30% dropout | k-NN (A) vs regressor (B) | 174 | 58 | 1.19e-14 |
| 0.5% jitter, 30% dropout | regressor (A) vs classifier (B) | 276 | 88 | 1.03e-23 |
| 1% jitter, 30% dropout | k-NN (A) vs regressor (B) | 119 | 59 | 8.11e-06 |
| 1% jitter, 30% dropout | regressor (A) vs classifier (B) | 184 | 85 | 1.52e-09 |
| 0.5% jitter + 3% TE cut | k-NN (A) vs regressor (B) | 152 | 40 | 1.43e-16 |
| 0.5% jitter + 3% TE cut | regressor (A) vs classifier (B) | 374 | 49 | 4.74e-63 |
