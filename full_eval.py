"""Full evaluation: train / validation / test comparison of all three models.

    python -m airfoil_detector.full_eval --model runs/final

Writes <model>/eval_full/: metrics.json, tables.md and figures.

Metrics, per split x noise condition x model:
  identification  top-1/3/5/10 accuracy, within-one-digit, mean reciprocal rank (MRR),
                  macro precision / recall / F1, expected calibration error (ECE),
                  Wilson 95 % confidence interval on top-1 (counted over airfoils, conservative)
  regression      MAE, RMSE and R^2 of camber m, camber position p, thickness t (regressor)
  open set        ROC-AUC, precision / recall / F1 / false-positive rate at the threshold
  significance    McNemar exact test on the test split (paired, same queries)

Splits: 224 airfoils from each of train, validation and test (the train split is a fixed
random subsample of its 1,794 airfoils so every split has the same size). Test uses the
same noise seeds as evaluate.py, so its numbers reproduce runs/<model>/eval/results.md.
"""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (f1_score, precision_score, r2_score, recall_score,  # noqa: E402
                             roc_auc_score, roc_curve)

from .augment import NoiseConfig, corrupt  # noqa: E402
from .dataset import Catalogue, make_samples, off_catalogue_shapes  # noqa: E402
from .evaluate import CONDITIONS, within_one_digit  # noqa: E402
from .geometry import canonicalize  # noqa: E402
from .matcher import Identifier  # noqa: E402

SPLITS = ("train", "val", "test")
SEED_BASE = {"test": 1000, "val": 3000, "train": 5000}   # test matches evaluate.py
PARAMS = ("m", "p", "t")
COLORS = {"knn": "#9AABB8", "regressor": "#2A9DBF", "classifier": "#5FAE85"}
LABELS = {"knn": "k-NN baseline", "regressor": "CNN regressor", "classifier": "CNN classifier"}
INK = "#1F3A4D"


def wilson(p: float, n: int, z: float = 1.96):
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(c - h, 0.0), min(c + h, 1.0))


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * np.mean(idx == b)
                     for b in range(bins) if np.any(idx == b)))


def identification_metrics(ident, cat, X, cls, method, rerank, n_airfoils):
    top, top_rms, _, p = ident.rank(X, method, rerank, top_k=10)
    hit = top == cls[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, np.inf)
    pred, labels = top[:, 0], np.unique(cls)
    kw = dict(labels=labels, average="macro", zero_division=0)
    t1 = float(hit[:, 0].mean())
    lo, hi = wilson(t1, n_airfoils)
    out = dict(
        top1=t1, top3=float(hit[:, :3].any(1).mean()), top5=float(hit[:, :5].any(1).mean()),
        top10=float(hit.any(1).mean()),
        within_one=float(np.mean([within_one_digit(cat.names[a], cat.names[b]) for a, b in zip(pred, cls)])),
        mrr=float(np.mean(1.0 / rank)),
        precision_macro=float(precision_score(cls, pred, **kw)),
        recall_macro=float(recall_score(cls, pred, **kw)),
        f1_macro=float(f1_score(cls, pred, **kw)),
        ece=ece(ident.confidence(top_rms[:, 0]), hit[:, 0].astype(float)),
        top1_ci95=[lo, hi], n_queries=int(len(X)), n_airfoils=int(n_airfoils),
    )
    return out, hit[:, 0], p


def regression_metrics(p_pred: np.ndarray, P: np.ndarray):
    out = {}
    for j, name in enumerate(PARAMS):
        mask = P[:, 0] > 0 if name == "p" else np.ones(len(P), bool)   # p undefined if symmetric
        err = (p_pred[mask, j] - P[mask, j]) * 100                      # % chord
        out[name] = dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
                         r2=float(r2_score(P[mask, j], p_pred[mask, j])), n=int(mask.sum()))
    return out


def open_set_metrics(ident, cat, idx, X_out, method, seed):
    X_in, _, _ = make_samples(cat, idx, 3, NoiseConfig(), seed=seed, include_clean=False)
    _, _, b_in, _ = ident.rank(X_in, method)
    _, _, b_out, _ = ident.rank(X_out, method)
    y = np.r_[np.zeros(len(b_in)), np.ones(len(b_out))]     # 1 = "no close match"
    s = np.r_[b_in, b_out]
    flag = s > ident.threshold
    tp, fp = int(np.sum(flag & (y == 1))), int(np.sum(flag & (y == 0)))
    fn, tn = int(np.sum(~flag & (y == 1))), int(np.sum(~flag & (y == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr, tpr, _ = roc_curve(y, s)
    return dict(roc_auc=float(roc_auc_score(y, s)), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12), false_positive_rate=fp / max(fp + tn, 1),
                n_in=int(len(b_in)), n_out=int(len(b_out))), (fpr, tpr)


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray):
    """Exact McNemar test: b right & a wrong vs a right & b wrong."""
    b_only, a_only = int(np.sum(b_correct & ~a_correct)), int(np.sum(a_correct & ~b_correct))
    pv = binomtest(b_only, b_only + a_only, 0.5).pvalue if b_only + a_only else 1.0
    return dict(b_right_a_wrong=b_only, a_right_b_wrong=a_only, p_value=float(pv))


# ----------------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3EAEF", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


def fig_split_comparison(R, methods, cond, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (key, title) in zip(axes, [("top1", "Top-1 accuracy"), ("f1_macro", "Macro F1"),
                                       ("within_one", "Within one digit")]):
        w = 0.8 / len(methods)
        for k, m in enumerate(methods):
            vals = [R["identification"][s][cond][m][key] * 100 for s in SPLITS]
            x = np.arange(3) + (k - (len(methods) - 1) / 2) * w
            bars = ax.bar(x, vals, w * 0.92, color=COLORS[m], label=LABELS[m])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Train", "Validation", "Test"])
        ax.set_ylim(0, 105)
        ax.set_title(title, color=INK)
        _style(ax)
    axes[0].set_ylabel("%", color=INK)
    axes[0].legend(frameon=False, fontsize=10)
    fig.suptitle(f"Train / validation / test comparison  ({cond})", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_noise(R, methods, path):
    conds = [c[0] for c in CONDITIONS]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for m in methods:
        v = np.array([R["identification"]["test"][c][m]["top1"] for c in conds]) * 100
        ci = np.array([R["identification"]["test"][c][m]["top1_ci95"] for c in conds]) * 100
        err = [v - ci[:, 0], ci[:, 1] - v]
        n = len(conds) - 1   # last condition (TE cut) is not on the jitter scale: no joining line
        ax.errorbar(range(n), v[:n], yerr=[e[:n] for e in err], marker="o", capsize=4,
                    color=COLORS[m], label=LABELS[m], lw=1.8)
        ax.errorbar([n], v[n:], yerr=[e[n:] for e in err], marker="s", capsize=4, color=COLORS[m], ls="none")
    ax.axvline(len(conds) - 1.5, color="#C5D0D7", lw=1, ls=":")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace(", ", "\n") for c in conds], fontsize=9)
    ax.set_ylabel("Top-1 accuracy on test split (%)", color=INK)
    ax.set_title("Test accuracy vs noise, with 95 % confidence intervals", color=INK)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_roc(curves, R, methods, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m in methods:
        fpr, tpr = curves[m]
        ax.plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{LABELS[m]} (AUC {R['open_set']['test'][m]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#C5D0D7", lw=1)
    ax.set_xlabel("False-positive rate (NACA flagged)", color=INK)
    ax.set_ylabel("True-positive rate (non-NACA flagged)", color=INK)
    ax.set_title("Open-set ROC, test split", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_topk(R, methods, cond, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ks = [1, 3, 5, 10]
    for m in methods:
        d = R["identification"]["test"][cond][m]
        ax.plot(ks, [d[f"top{k}"] * 100 for k in ks], marker="o", color=COLORS[m], lw=2, label=LABELS[m])
    ax.set_xticks(ks)
    ax.set_xlabel("k (size of the shortlist)", color=INK)
    ax.set_ylabel("Top-k accuracy (%)", color=INK)
    ax.set_title(f"Top-k accuracy, test split ({cond})", color=INK)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_regression(R, cond, path):
    names = {"m": "camber m", "p": "camber position p", "t": "thickness t"}
    shades = {"train": "#BFE1EC", "val": "#7FC4D8", "test": "#2A9DBF"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    for ax, n in zip(axes[:3], PARAMS):
        vals = [R["regression"][s][cond][n]["rmse"] for s in SPLITS]
        bars = ax.bar(range(3), vals, 0.65, color=[shades[s] for s in SPLITS])
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v * 1.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Train", "Val", "Test"])
        ax.set_ylim(0, max(vals) * 1.25)
        ax.set_title(f"RMSE, {names[n]} (% chord)", color=INK, fontsize=11)
        _style(ax)
    ax = axes[3]
    w = 0.26
    for k, s in enumerate(SPLITS):
        ax.bar(np.arange(3) + (k - 1) * w, [R["regression"][s][cond][n]["r2"] for n in PARAMS], w * 0.92,
               color=shades[s], label=s.capitalize())
    ax.set_xticks(range(3))
    ax.set_xticklabels(["m", "p", "t"])
    ax.set_ylim(0.8, 1.0)
    ax.set_title("R² (1 = perfect)", color=INK, fontsize=11)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper right", ncol=3)
    fig.suptitle(f"CNN regressor parameter error by split ({cond})", color=INK, x=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_loss(history_path, path):
    h = json.loads(Path(history_path).read_text())["regressor"]
    ep = [r["epoch"] for r in h]
    tr, va = [r["train_loss"] for r in h], [r["val_loss"] for r in h]
    best = int(np.argmin(va))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ep, tr, color="#2A9DBF", lw=2, label="Training loss")
    ax.plot(ep, va, color="#E8954A", lw=2, label="Validation loss")
    ax.axvline(ep[best], color="#9AABB8", ls="--", lw=1)
    ax.text(ep[best] + 0.4, max(va) * 0.97, f"best epoch {ep[best]}\n(val {va[best]:.4f}, weights kept)",
            fontsize=9, color=INK, va="top")
    ax.set_xlabel("Epoch", color=INK)
    ax.set_ylabel("MSE on standardised (m, p, t)", color=INK)
    ax.set_title("CNN regressor training curve", color=INK)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- tables
def _pct(x):
    return f"{x * 100:.1f}"


def tables_md(R, methods, main_cond):
    L = [f"# Full evaluation: train / validation / test\n",
         f"224 airfoils per split; noisy conditions use 5 noisy copies per airfoil (1,120 queries).",
         "Confidence intervals are Wilson 95 % intervals counted over airfoils (conservative).\n"]
    L.append(f"## Identification, {main_cond}\n")
    L.append("| Model | Split | Top-1 % (95 % CI) | Top-5 % | Within one % | MRR | Macro P | Macro R | Macro F1 | ECE |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for m in methods:
        for s in SPLITS:
            d = R["identification"][s][main_cond][m]
            lo, hi = d["top1_ci95"]
            L.append(f"| {LABELS[m]} | {s} | {_pct(d['top1'])} ({_pct(lo)}–{_pct(hi)}) | {_pct(d['top5'])} | "
                     f"{_pct(d['within_one'])} | {d['mrr']:.3f} | {d['precision_macro']:.3f} | "
                     f"{d['recall_macro']:.3f} | {d['f1_macro']:.3f} | {d['ece']:.3f} |")
    L.append("\n## Macro F1 on the test split, every condition\n")
    L.append("| Condition | " + " | ".join(LABELS[m] for m in methods) + " |")
    L.append("| --- |" + " --- |" * len(methods))
    for c, _, _ in CONDITIONS:
        L.append(f"| {c} | " + " | ".join(f"{R['identification']['test'][c][m]['f1_macro']:.3f}" for m in methods) + " |")
    L.append("\n## Top-1 accuracy (%) on the test split, every condition\n")
    L.append("| Condition | " + " | ".join(LABELS[m] for m in methods) + " |")
    L.append("| --- |" + " --- |" * len(methods))
    for c, _, _ in CONDITIONS:
        L.append(f"| {c} | " + " | ".join(
            f"{_pct(R['identification']['test'][c][m]['top1'])} ({_pct(R['identification']['test'][c][m]['top1_ci95'][0])}–"
            f"{_pct(R['identification']['test'][c][m]['top1_ci95'][1])})" for m in methods) + " |")
    L.append(f"\n## CNN regressor parameter error, {main_cond} (% chord)\n")
    L.append("| Split | m MAE | m RMSE | m R² | p MAE | p RMSE | p R² | t MAE | t RMSE | t R² |")
    L.append("| --- |" + " --- |" * 9)
    for s in SPLITS:
        r = R["regression"][s][main_cond]
        L.append(f"| {s} | " + " | ".join(f"{r[n]['mae']:.3f} | {r[n]['rmse']:.3f} | {r[n]['r2']:.3f}" for n in PARAMS) + " |")
    L.append("\n## Open set (\"no close match\"), threshold "
             f"{R['threshold_pct']:.2f} % chord\n")
    L.append("| Model | Split | ROC-AUC | Precision | Recall | F1 | False-positive rate |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for m in methods:
        for s in SPLITS:
            o = R["open_set"][s][m]
            L.append(f"| {LABELS[m]} | {s} | {o['roc_auc']:.3f} | {_pct(o['precision'])} | {_pct(o['recall'])} | "
                     f"{_pct(o['f1'])} | {_pct(o['false_positive_rate'])} |")
    L.append("\n## Significance on the test split (exact McNemar test)\n")
    L.append("| Condition | Comparison | B right, A wrong | A right, B wrong | p-value |")
    L.append("| --- | --- | --- | --- | --- |")
    for c, comps in R["mcnemar_test"].items():
        for name, d in comps.items():
            L.append(f"| {c} | {name} | {d['b_right_a_wrong']} | {d['a_right_b_wrong']} | {d['p_value']:.2e} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def full_eval(model_dir: str, n_per_split: int = 224, log=print) -> dict:
    model_dir = Path(model_dir)
    out = model_dir / "eval_full"
    out.mkdir(parents=True, exist_ok=True)
    cat = Catalogue.build()
    ident = Identifier.load(model_dir, cat)
    split = np.load(model_dir / "split.npz")
    rng = np.random.default_rng(0)
    idx = {s: (np.sort(rng.choice(split[s], n_per_split, replace=False)) if len(split[s]) > n_per_split
               else split[s]) for s in SPLITS}
    methods = [("knn", "rms"), ("regressor", "hybrid")]
    if ident.classifier is not None:
        methods.append(("classifier", "model"))
    mnames = [m for m, _ in methods]

    R = dict(threshold_pct=ident.threshold * 100, n_per_split={s: int(len(v)) for s, v in idx.items()},
             identification={s: {} for s in SPLITS}, regression={s: {} for s in SPLITS},
             open_set={s: {} for s in SPLITS}, mcnemar_test={},
             notes=["The classifier was trained on noisy copies of all catalogue airfoils, so for it "
                    "every split is 'seen'; only the regressor has a truly unseen test split.",
                    "Macro recall equals top-1 accuracy here because every airfoil has the same number of queries."])
    correct_test = {}
    for s in SPLITS:
        for ci, (cond, cfg, copies) in enumerate(CONDITIONS):
            X, P, cls = make_samples(cat, idx[s], copies, cfg, seed=SEED_BASE[s] + ci,
                                     include_clean=(cond == "clean"))
            if cond == "clean":
                X, P, cls = X[1::2], P[1::2], cls[1::2]
            R["identification"][s][cond] = {}
            for m, rr in methods:
                met, correct, p = identification_metrics(ident, cat, X, cls, m, rr, len(idx[s]))
                R["identification"][s][cond][m] = met
                if p is not None:
                    R["regression"][s][cond] = regression_metrics(p, P)
                if s == "test":
                    correct_test.setdefault(cond, {})[m] = correct
            log(f"{s:5s} {cond:28s} " + "  ".join(
                f"{m}: top1 {R['identification'][s][cond][m]['top1'] * 100:5.1f} "
                f"F1 {R['identification'][s][cond][m]['f1_macro']:.3f}" for m in mnames))
        if s == "test":
            for cond, c in correct_test.items():
                R["mcnemar_test"][cond] = {"k-NN (A) vs regressor (B)": mcnemar(c["knn"], c["regressor"])}
                if "classifier" in c:
                    R["mcnemar_test"][cond]["regressor (A) vs classifier (B)"] = mcnemar(c["regressor"], c["classifier"])

    contours, _ = off_catalogue_shapes(cat)
    r2 = np.random.default_rng(8)
    X_out = np.stack([canonicalize(corrupt(c, NoiseConfig(), r2)) for c in contours])
    curves = {}
    for s in SPLITS:
        for m in mnames:
            o, curve = open_set_metrics(ident, cat, idx[s], X_out, m, seed=SEED_BASE[s] + 50)
            R["open_set"][s][m] = o
            if s == "test":
                curves[m] = curve
        log(f"{s:5s} open set " + "  ".join(f"{m}: AUC {R['open_set'][s][m]['roc_auc']:.3f}" for m in mnames))

    main_cond = CONDITIONS[2][0]   # 0.5 % jitter, 30 % dropout
    fig_split_comparison(R, mnames, main_cond, out / "split_comparison.png")
    fig_noise(R, mnames, out / "test_accuracy_vs_noise.png")
    fig_roc(curves, R, mnames, out / "open_set_roc.png")
    fig_topk(R, mnames, main_cond, out / "topk_test.png")
    fig_regression(R, main_cond, out / "regression_by_split.png")
    if (model_dir / "history.json").exists():
        fig_loss(model_dir / "history.json", out / "training_curve.png")
    (out / "metrics.json").write_text(json.dumps(R, indent=2))
    (out / "tables.md").write_text(tables_md(R, mnames, main_cond))
    log(f"Wrote {out}")
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/final")
    ap.add_argument("--per-split", type=int, default=224)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    full_eval(a.model, a.per_split)


if __name__ == "__main__":
    main()
