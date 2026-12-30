# Evaluation on 224 held-out airfoils

Accuracy: top-1 exact / top-1 within one designation digit / top-5 (%).

| Condition | knn | regressor | regressor (rms rank) | regressor (model rank) | classifier (rms rank) | classifier |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 91.1 / 98.7 / 97.3 | 95.1 / 98.7 / 98.7 | 91.1 / 98.7 / 97.3 | 71.4 / 85.3 / 91.5 | 91.1 / 98.2 / 97.8 | 93.8 / 97.3 / 100.0 |
| 0.25% jitter, 30% dropout | 56.1 / 84.1 / 78.6 | 66.3 / 88.0 / 86.1 | 56.1 / 84.1 / 78.6 | 59.1 / 75.1 / 79.5 | 56.2 / 84.8 / 80.7 | 79.8 / 91.9 / 96.7 |
| 0.5% jitter, 30% dropout | 35.1 / 73.6 / 64.1 | 47.4 / 81.0 / 72.9 | 35.1 / 73.6 / 64.1 | 42.1 / 72.4 / 66.8 | 35.6 / 75.0 / 67.0 | 61.3 / 84.8 / 89.0 |
| 1% jitter, 30% dropout | 11.4 / 51.8 / 30.8 | 17.9 / 63.5 / 43.7 | 11.4 / 51.8 / 30.8 | 16.3 / 60.2 / 40.8 | 12.1 / 56.5 / 37.8 | 24.3 / 68.8 / 58.2 |
| 0.5% jitter + 3% TE cut | 11.2 / 59.3 / 33.8 | 24.2 / 70.3 / 53.8 | 11.2 / 59.3 / 33.8 | 31.1 / 66.0 / 56.8 | 11.8 / 62.9 / 41.4 | 51.0 / 80.3 / 82.2 |

## Parameter error (regressor, 0.5% jitter)
MAE: camber 0.392 % c, camber position 4.18 % c, thickness 0.299 % c.

## Geometric fidelity (median RMS of top-1 match, % chord)
- clean: knn 0.070, regressor 0.070, regressor (rms rank) 0.070, regressor (model rank) 0.098, classifier (rms rank) 0.070, classifier 0.076
- 0.25% jitter, 30% dropout: knn 0.323, regressor 0.329, regressor (rms rank) 0.323, regressor (model rank) 0.393, classifier (rms rank) 0.323, classifier 0.349
- 0.5% jitter, 30% dropout: knn 0.526, regressor 0.541, regressor (rms rank) 0.526, regressor (model rank) 0.616, classifier (rms rank) 0.527, classifier 0.576
- 1% jitter, 30% dropout: knn 0.965, regressor 1.034, regressor (rms rank) 0.965, regressor (model rank) 1.110, classifier (rms rank) 0.975, classifier 1.091
- 0.5% jitter + 3% TE cut: knn 0.645, regressor 0.675, regressor (rms rank) 0.645, regressor (model rank) 0.786, classifier (rms rank) 0.648, classifier 0.763

## Open set (threshold 1.180 % chord)
| Method | Precision | Recall | False alarms on NACA | Recall by kind |
| --- | --- | --- | --- | --- |
| knn | 85.3% | 64.0% | 4.9% | bump 2%, camber 90%, thick 100% |
| regressor | 85.3% | 64.0% | 4.9% | bump 2%, camber 90%, thick 100% |
| classifier | 82.8% | 64.3% | 6.0% | bump 3%, camber 90%, thick 100% |

## Query time (CPU, single profile)
- knn: 1.9 ms
- regressor: 3.1 ms
- classifier: 1.7 ms

## Most confused pairs (regressor, 0.5% jitter)
- 42006 -> 33006 (4x)
- 43107 -> 33107 (4x)
- 25121 -> 34121 (4x)
- 1606 -> 1506 (3x)
- 43106 -> 33106 (3x)
- 1809 -> 1709 (3x)
- 9210 -> 8210 (3x)
- 11010 -> 12010 (3x)
- 21010 -> 11010 (3x)
- 2811 -> 2711 (3x)
