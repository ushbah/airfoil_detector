# Results against the proposal's evaluation criteria

Reference run: `runs/final`. 2,242 NACA sections (1,558 four-digit, 684 five-digit), split 80/10/10
by airfoil, evaluated on the 224 held-out sections with fresh noise (5 noisy copies each per
condition). CPU training: regressor about 15 min, classifier about 35 min.

"Regressor" below is the proposed model: 1D CNN predicting (m, p, t), ranked by the hybrid score.

## Scorecard

| Criterion | Target (proposal) | Result | Met? |
| --- | --- | --- | --- |
| Top-1 / Top-5, clean | ≥ 90 % / ≥ 98 % | **95.1 % / 98.7 %** | Yes |
| Robustness: Top-1 at 1 % jitter, 30 % dropout | ≥ 80 % | 17.9 % exact, **63.5 % within one digit**, 43.7 % top-5 | No |
| Geometric fidelity: RMS of correct match | ≤ 0.5 % chord | 0.07 % clean; about 0.5 % at 0.5 % jitter (equal to the noise) | Clean yes; noisy, bounded by noise |
| Parameter error | within one digit | MAE at 0.5 % jitter: camber 0.39 %, position 4.2 %, thickness 0.30 % chord | Yes |
| Open set: precision / recall | ≥ 85 % | 85.3 % / 64.0 % (false alarms on NACA 4.9 %) | Precision yes, recall no |
| CNN beats k-NN on noisy inputs | — | Yes, at every noise level (table below) | Yes |
| Query time | < 1 s | 3 ms on CPU | Yes |
| Real-world sections | 3 of 3 | Not yet run: needs your extracted sections | Pending |

## Accuracy by condition (top-1 exact / top-1 within one digit / top-5, %)

| Condition | k-NN baseline | CNN regressor (proposed) | CNN classifier* |
| --- | --- | --- | --- |
| Clean (re-discretised) | 91.1 / 98.7 / 97.3 | **95.1 / 98.7 / 98.7** | 93.8 / 97.3 / 100.0 |
| 0.25 % jitter, 30 % dropout | 56.1 / 84.1 / 78.6 | **66.3 / 88.0 / 86.1** | 79.8 / 91.9 / 96.7 |
| 0.5 % jitter, 30 % dropout | 35.1 / 73.6 / 64.1 | **47.4 / 81.0 / 72.9** | 61.3 / 84.8 / 89.0 |
| 1 % jitter, 30 % dropout | 11.4 / 51.8 / 30.8 | **17.9 / 63.5 / 43.7** | 24.3 / 68.8 / 58.2 |
| 0.5 % jitter + 3 % TE cut | 11.2 / 59.3 / 33.8 | **24.2 / 70.3 / 53.8** | 51.0 / 80.3 / 82.2 |

\* The classifier trained on noisy copies of *every* catalogue section, test sections
included (a classifier can only output labels it has seen). The regressor never saw the test
sections. The classifier's lead under noise is therefore partly memorisation of those exact
shapes, and the comparison is not like for like.

![accuracy vs noise](docs/accuracy_vs_noise.png)

## What the numbers mean

* **Exact top-1 under noise is limited by physics, not the model.** Neighbouring designations
  (2412 vs 2512, 43106 vs 33106) differ by less than 0.1 % chord in shape. At 0.5–1 % chord
  measurement noise they cannot be told apart reliably, which is why the ≥ 80 % target at 1 %
  jitter is not met. "Within one digit" and top-5 are the realistic measures for noisy
  extractions; the ≥ 80 % target is met at 0.25 % jitter on the within-one-digit measure.
* **Ranking by residual alone does not work under noise.** With the proposal's pure RMS
  ranking, the CNN scores exactly like k-NN (35.1 % at 0.5 % jitter). Adding the predicted
  parameters to the score lifts it to 47.4 %. This is the main design change from the proposal.
* **Truncated trailing edges** were the worst case: k-NN fell to 7.5 % before a fix that
  extrapolates the surfaces to close the edge before normalising. The regressor now reaches
  24 % exact / 70 % within one digit on 3 %-truncated, noisy profiles.
* **Open set** catches over-thick (100 %) and over-cambered (90 %) shapes, but not a 1–2 %
  bump on a NACA shape (2 %): such a bump is the same size as the measurement noise.

## Next steps for the report

1. Extract 3 real wing sections (e.g. from published three-view drawings) and run
   `python -m airfoil_detector.cli identify section.csv --plot section.png`.
2. Consider the real extraction noise: if your digitised splines are around 0.1–0.25 % chord,
   expect roughly 65–90 % exact top-1; at 0.5 % or above, report top-5 and within-one-digit.
