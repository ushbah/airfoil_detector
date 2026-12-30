"""Train the CNN regressor (proposed model) and, optionally, the CNN classifier.

    python -m airfoil_detector.cli train --out runs/final --epochs 60 --copies 30
    python -m airfoil_detector.cli train --out runs/final --with-classifier
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .augment import NoiseConfig
from .dataset import Catalogue, make_samples, split_by_airfoil
from .matcher import Identifier
from .models import AirfoilCNN, count_parameters

try:  # experiment tracking is optional
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None


def _loader(X, y, batch, shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                      batch_size=batch, shuffle=shuffle, drop_last=False)


def fit(model, train, val, loss_fn, epochs, lr, patience, device, log, name):
    """Generic loop: AdamW, cosine LR schedule, early stopping on validation loss."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, wait, history = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr = 0.0
        for xb, yb in train:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tr += loss.item() * len(xb)
        tr /= len(train.dataset)
        model.eval()
        va = 0.0
        with torch.no_grad():
            for xb, yb in val:
                va += loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb)
        va /= len(val.dataset)
        sched.step()
        history.append(dict(epoch=ep, train_loss=tr, val_loss=va))
        if mlflow is not None and mlflow.active_run():
            mlflow.log_metrics({f"{name}_train_loss": tr, f"{name}_val_loss": va}, step=ep)
        improved = va < best - 1e-6
        if improved:
            best, wait = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        log(f"[{name}] epoch {ep:3d}  train {tr:.5f}  val {va:.5f}"
            f"{'  *' if improved else ''}  ({time.time() - t0:.1f}s)")
        if wait >= patience:
            log(f"[{name}] early stop at epoch {ep}, best val {best:.5f}")
            break
    model.load_state_dict(best_state)
    return model, history


def calibrate_threshold(ident: Identifier, X_val: np.ndarray, quantile: float = 0.95) -> float:
    """Open-set threshold = 95th percentile of the best RMS residual on noisy, *in-catalogue*
    validation profiles: 95 % of genuine NACA queries are accepted by construction."""
    _, _, best, _ = ident.rank(X_val, "regressor" if ident.regressor else "knn")
    return float(np.quantile(best, quantile))


def train(out: str, epochs: int = 60, copies: int = 30, batch: int = 256, lr: float = 2e-3,
          patience: int = 10, seed: int = 0, with_classifier: bool = False,
          symmetric_weight: int = 8, device: str | None = None, log=print) -> Identifier:
    """symmetric_weight: symmetric 00XX sections are <1 % of the catalogue but among the
    most used in practice; repeating them in training removes the regressor's bias towards
    ~1 % camber at m = 0."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available()
                    else "cpu")
    torch.manual_seed(seed)
    noise = NoiseConfig()

    log("Building catalogue ...")
    cat = Catalogue.build()
    tr_idx, va_idx, te_idx = split_by_airfoil(len(cat), seed)
    np.savez(out / "split.npz", train=tr_idx, val=va_idx, test=te_idx)
    log(f"  {len(cat)} airfoils: {len(tr_idx)} train / {len(va_idx)} val / {len(te_idx)} test")

    p_mean, p_std = cat.params[tr_idx].mean(0), cat.params[tr_idx].std(0)

    log(f"Generating augmented data ({copies} noisy copies per airfoil) ...")
    t0 = time.time()
    sym = tr_idx[cat.params[tr_idx, 0] == 0]
    tr_weighted = np.sort(np.r_[tr_idx, np.repeat(sym, max(symmetric_weight - 1, 0))])
    Xtr, Ptr, _ = make_samples(cat, tr_weighted, copies, noise, seed=seed + 1)
    Xva, Pva, _ = make_samples(cat, va_idx, max(copies // 3, 5), noise, seed=seed + 2)
    log(f"  train {len(Xtr)}, val {len(Xva)} samples ({time.time() - t0:.0f}s)")

    if mlflow is not None:
        mlflow.set_tracking_uri(f"file:{(out / 'mlruns').resolve()}")
        mlflow.start_run(run_name=out.name)
        mlflow.log_params(dict(epochs=epochs, copies=copies, batch=batch, lr=lr, seed=seed))

    # ------------------------------------------------------------- regressor
    reg = AirfoilCNN(3)
    log(f"Regressor: {count_parameters(reg):,} parameters, device {device}")
    zt = ((Ptr - p_mean) / p_std).astype(np.float32)
    zv = ((Pva - p_mean) / p_std).astype(np.float32)
    reg, hist_reg = fit(reg, _loader(Xtr, zt, batch, True), _loader(Xva, zv, 1024, False),
                        nn.MSELoss(), epochs, lr, patience, device, log, "regressor")

    # ------------------------------------------------------------- classifier (optional)
    clf, hist_clf = None, []
    if with_classifier:
        # A classifier can only output designations it was trained on, so it trains on
        # noisy copies of *every* catalogue airfoil; evaluation uses fresh noise seeds.
        log("Generating classifier data (all catalogue airfoils) ...")
        all_idx = np.arange(len(cat))
        Xc, _, Yc = make_samples(cat, all_idx, copies, noise, seed=seed + 11)
        Xcv, _, Ycv = make_samples(cat, all_idx, 3, noise, seed=seed + 12, include_clean=False)
        clf = AirfoilCNN(len(cat))
        log(f"Classifier: {count_parameters(clf):,} parameters, {len(cat)} classes")
        clf, hist_clf = fit(clf, _loader(Xc, Yc, batch, True), _loader(Xcv, Ycv, 1024, False),
                            nn.CrossEntropyLoss(label_smoothing=0.05), epochs, lr, patience,
                            device, log, "classifier")

    ident = Identifier(cat, reg.cpu(), clf.cpu() if clf is not None else None, p_mean, p_std)
    ident.threshold = calibrate_threshold(ident, Xva)
    log(f"Open-set threshold (95th pct of in-catalogue val residual): "
        f"{ident.threshold * 100:.3f} % chord")
    ident.save(out)
    (out / "history.json").write_text(json.dumps(dict(regressor=hist_reg, classifier=hist_clf)))
    if mlflow is not None:
        mlflow.log_metric("threshold", ident.threshold)
        mlflow.end_run()
    log(f"Saved to {out}")
    return ident
