"""Checks for dataset mismatch: bookkeeping, train/test coverage, synthetic vs real."""
import json
from pathlib import Path
import numpy as np
import torch
from airfoil_detector.dataset import Catalogue
from airfoil_detector.matcher import Identifier
from airfoil_detector.geometry import load_profile, align, estimate_noise, canonicalize

torch.set_num_threads(4)
MODEL, REAL = "runs/final", Path("real_profiles")
cat = Catalogue.build()
meta = json.loads(Path(MODEL, "identifier.json").read_text())
split = np.load(f"{MODEL}/split.npz")
ident = Identifier.load(MODEL, cat)

print("1. Code vs saved model")
print(f"   catalogue {len(cat)} vs model classes {meta['n_classes']}:",
      "OK" if len(cat) == meta["n_classes"] else "MISMATCH, retrain")
all_idx = np.concatenate([split["train"], split["val"], split["test"]])
print("   split covers catalogue exactly:",
      "OK" if np.array_equal(np.sort(all_idx), np.arange(len(cat))) else "MISMATCH, retrain")
top, _, best, _ = ident.rank(cat.vectors, "knn")
print(f"   k-NN self-identification of clean catalogue: {(top[:, 0] == np.arange(len(cat))).mean()*100:.1f} % (expect 100)")
top, _, _, _ = ident.rank(cat.vectors, "regressor")
print(f"   regressor top-5 on clean catalogue: {(top == np.arange(len(cat))[:, None]).any(1).mean()*100:.1f} % (expect ~99)")

print("\n2. Train vs test coverage (mean ± std)")
for name in ("train", "test"):
    p = cat.params[split[name]] * 100
    fam5 = (cat.family[split[name]] == "5").mean() * 100
    print(f"   {name:5s}: camber {p[:,0].mean():.2f}±{p[:,0].std():.2f}%  "
          f"position {p[:,1].mean():.1f}±{p[:,1].std():.1f}%  "
          f"thickness {p[:,2].mean():.1f}±{p[:,2].std():.1f}%  five-digit {fam5:.0f}%")

print("\n3. Real profiles vs training conditions")
files = sorted(f for f in REAL.glob("*") if f.suffix.lower() in (".dat", ".csv", ".txt")) if REAL.exists() else []
if not files:
    print(f"   no files in {REAL}/ (add traced sections or downloaded .dat files)")
for f in files:
    try:
        pts = load_profile(f)
        aligned, le = align(pts)
        sigma = estimate_noise(aligned, le) * 100
        r = ident.identify(pts)
        m, p, t = r.predicted_params * 100
        notes = []
        if sigma > 1.0:
            notes.append("noise above training range")
        if not (6 <= t <= 24) or m > 9.5:
            notes.append("parameters outside catalogue range")
        if not r.is_match:
            notes.append("no close match")
        print(f"   {f.name:30s} noise≈{sigma:.2f}%c  best {r.best.name:6s} RMS {r.best.rms*100:.3f}%c  "
              f"m={m:.2f}% p={p:.0f}% t={t:.1f}%  {'; '.join(notes) or 'within training conditions'}")
    except ValueError as e:
        print(f"   {f.name:30s} could not read: {e}")
print(f"\n   training noise range 0.1-1.0 % chord; open-set threshold {ident.threshold*100:.2f} % chord")