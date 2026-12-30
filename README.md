# ML-Based Airfoil Detector

Identify which NACA airfoil an extracted wing-section profile is. Input: the (x, y) points of
a profile taken from a drawing, scan or CAD model, at any scale, angle and point count.
Output: a ranked top-5 list of NACA 4- and 5-digit designations, the predicted camber and
thickness parameters, a geometric residual per candidate, and a "no close match" flag when
the profile is not a NACA section.

## Install

```bash
pip install -r requirements.txt        # web app and identification
pip install -r requirements-dev.txt    # also training logs and tests
```

Python 3.9 to 3.12. Everything runs on a laptop CPU; a GPU only shortens training.

## Quick start

```bash
# 1. train (regressor ~20 min on a 2-core CPU; add --with-classifier for the 3-model setup)
python -m airfoil_detector.cli train --out runs/final --with-classifier

# 2. evaluate against the proposal's criteria -> runs/final/eval/results.md + plots
python -m airfoil_detector.cli evaluate --model runs/final

# 3. identify your own profile
python -m airfoil_detector.cli make-examples --out examples          # noisy test profiles
python -m airfoil_detector.cli identify examples/extracted_2412.csv --plot overlay.png
python -m airfoil_detector.cli identify my_section.dat --method knn  # baseline instead

# 4. web demo
streamlit run app.py
```

### Share the web demo on your network

```bash
./serve.sh          # or ./serve.sh 8600 for another port
```

It prints an address such as `http://192.168.1.20:8501`. Open it on any phone or computer on
the same network. Ctrl+C stops it. There is no login and traffic is plain HTTP, so anyone on
that network can use the app while it runs. If the address does not load, the network may block
device-to-device traffic (common on campus and guest Wi-Fi); use a phone hotspot instead.

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io with GitHub, then choose **Create app** and
   **Yup, I have an app**.
3. Select the repository, branch `main` and file `app.py`. Under **Advanced settings**, keep
   Python **3.12**: the CPU-only PyTorch build in `requirements.txt` is for that version.

Later pushes to `main` update the app automatically.

Accepted input files: Selig `.dat` (TE → upper → LE → lower → TE, the Airfoil Tools / UIUC
convention), Lednicer `.dat`, or a CSV/TXT of `x,y` rows in contour order. Header lines are
skipped. The points must trace the outline in order; an unordered point cloud is not supported.

## Pipeline

```
extracted points ──► canonicalise ──► model ──► candidates ──► rank by RMS ──► top-5 + flag
                     (2 × 128 vector)   │          (30)
                                        ├─ CNN regressor → (m, p, t) → nearest designations
                                        ├─ k-NN baseline → nearest shapes
                                        └─ CNN classifier (optional) → highest softmax
```

| Stage | File | What it does |
| --- | --- | --- |
| Generator | `naca.py` | NACA 4-digit and 5-digit (standard and reflexed) equations; 2,242-section catalogue |
| Preprocessing | `geometry.py` | Load files, find LE/TE, rotate chord onto x-axis, unit chord, resample each surface at 128 cosine stations |
| Augmentation | `augment.py` | Uneven resampling, 10–40 % point dropout, 0.1–1 % chord jitter, ±5° rotation, scale/offset, 2–5 % TE truncation |
| Dataset | `dataset.py` | Catalogue, 80/10/10 split **by airfoil**, augmented samples, off-catalogue shapes for open-set tests |
| Models | `models.py` | 1D CNN (4 conv blocks + dense head); 3 outputs as regressor, 2,242 as classifier |
| Matching | `matcher.py` | k-NN baseline, candidate retrieval for every method, RMS ranking, confidence, open-set flag, save/load |
| Training | `train.py` | AdamW, cosine LR, early stopping, open-set threshold calibration, optional MLflow |
| Evaluation | `evaluate.py` | All proposal criteria, noise sweep, plots, `results.md` |
| Interfaces | `cli.py`, `app.py` | Command line and Streamlit demo |

### Catalogue

* 4-digit: M 0–9, P 1–9, XX 06–24 → 1,558 sections (P is meaningless for symmetric 00XX, so each appears once)
* 5-digit: L 1–4; standard mean lines 210–250 and reflexed 221–251; XX 06–24 → 684 sections

The regression targets are the *geometric* parameters (max camber m, its chordwise position p,
thickness t). For 4-digit sections they equal M/100, P/10 and XX/100 exactly; for 5-digit
sections they are measured from the generated mean line. One regressor therefore covers both
families.

### Design decisions worth knowing

* **Split by airfoil.** No noisy copy of a test airfoil is seen when training the regressor.
  Test profiles are fresh noise realisations of the 224 held-out sections.
* **The classifier is trained differently.** A classifier can only output labels it was trained
  on, so it trains on noisy copies of *all* 2,242 sections. It is evaluated on the same held-out
  sections with new noise seeds, so it has seen other noisy copies of those sections and the
  regressor has not. This favours the classifier, so read its scores with that in mind.
* **Leading edge at sub-sample precision.** The LE is the contour point farthest from the TE,
  refined with a parabola fit. Without this the chord tilts with the point spacing, which
  costs about 0.08 % chord of residual, enough to confuse neighbouring designations.
* **Truncated trailing edges are closed before normalising.** A profile cut short at the TE
  would otherwise be stretched to unit chord. When the end gap exceeds 4× the estimated
  measurement noise, both surfaces are extrapolated to their intersection and the chord is
  measured to that point.
* **Ranking (the main change from the proposal).** Each method proposes candidates (the
  regressor: the 30 nearest designations in parameter space plus the 10 nearest shapes).
  Ranking by RMS residual alone, as first proposed, throws away what the CNN learned: under
  extraction noise the residual is mostly noise, and every method collapses to k-NN accuracy.
  The default `--rerank hybrid` scores each candidate as RMS / best RMS + 1.0 × standardised
  distance between predicted and catalogue (m, p, t). The weight 1.0 was tuned on the
  validation split only. Camber position is ignored for symmetric sections. `--rerank rms` and
  `--rerank model` are kept for comparison.
* **Symmetric sections are oversampled ×8 in training.** 00XX sections are 19 of 2,242
  catalogue entries but very common in practice. Without oversampling, the regressor predicts
  about 1 % camber for them and they are misidentified.
* **Confidence and open set.** Confidence = 0.5^(RMS / threshold), so it is 0.5 at the
  threshold. The threshold is the 95th percentile of the best residual on noisy in-catalogue
  validation profiles, so about 5 % of genuine NACA queries are flagged by construction.

## Results

A trained model is included in `runs/final`, so `identify`, `evaluate` and the app work
without training. The full evaluation is in `runs/final/eval/results.md`; `RESULTS.md`
compares it with the proposal's targets.

## Tests

```bash
python -m pytest -q tests
```

The tests cover the generator against textbook values (2412: 12 % thick, 2 % camber at 40 %;
23012: maximum camber at 15 %), invariance to drawing frame, .dat round trip, k-NN
identification and the open-set flag.

## Limitations

* NACA 4- and 5-digit only. A non-NACA section is reported as "no close match" with its
  nearest NACA neighbour, not identified.
* Neighbouring designations (2412 vs 2413) differ by less than typical extraction noise, so
  exact top-1 accuracy is bounded by the noise. "Within one designation digit" and top-5 are
  the realistic measures.
* Symmetric sections under heavy noise remain the weakest case: the regressor still predicts
  0.7–1 % camber for them at 0.5–1 % jitter, so a 00XX section can come back as a low-camber
  5-digit section (e.g. 0009 → 21009).
* Small local deviations (a 1–2 % bump on an otherwise NACA shape) are below the noise
  threshold and are not flagged as "no close match".
* Input must be an ordered contour. Splines from drawings usually are; raw scanned point
  clouds need ordering first.

## References

1. Jacobs, Ward & Pinkerton, *The Characteristics of 78 Related Airfoil Sections from Tests in the Variable-Density Wind Tunnel*, NACA Report 460, 1933.
2. Jacobs & Pinkerton, *Tests in the Variable-Density Wind Tunnel of Related Airfoils Having the Maximum Camber Unusually Far Forward*, NACA Report 537, 1935.
3. Abbott & von Doenhoff, *Theory of Wing Sections*, Dover, 1959, Ch. 6 and Appendix II (5-digit mean-line constants).
