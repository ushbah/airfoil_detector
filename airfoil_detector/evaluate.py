"""Evaluate every method against the proposal's criteria and write results + plots.

    python -m airfoil_detector.cli evaluate --model runs/final

Criteria (proposal section 4): Top-1 / Top-5 accuracy on held-out airfoils, robustness
(accuracy vs noise), geometric fidelity (RMS of the returned match), parameter error,
open-set precision / recall, and query time.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .augment import NoiseConfig, corrupt  # noqa: E402
from .dataset import Catalogue, make_samples, off_catalogue_shapes  # noqa: E402
from .geometry import canonicalize, to_contour  # noqa: E402
from .matcher import Identifier  # noqa: E402

CONDITIONS = [  # (label, config, noisy copies per test airfoil)
    ("clean", NoiseConfig.clean(), 1),
    ("0.25% jitter, 30% dropout", NoiseConfig.fixed(0.0025, 0.30), 5),
    ("0.5% jitter, 30% dropout", NoiseConfig.fixed(0.005, 0.30), 5),
    ("1% jitter, 30% dropout", NoiseConfig.fixed(0.010, 0.30), 5),
    ("0.5% jitter + 3% TE cut", NoiseConfig.fixed(0.005, 0.30, te_cut=0.03), 5),
]


def _digits(name: str):
    return [int(c) for c in name]


def within_one_digit(a: str, b: str) -> bool:
    """Same family and each designation field differs by at most one step
    (4-digit: M, P, XX; 5-digit: L, P, XX with the same Q). P is ignored when either
    section is symmetric (M = 0), because it has no meaning there."""
    if len(a) != len(b):
        return False
    da, db = _digits(a), _digits(b)
    t_ok = abs(int(a[-2:]) - int(b[-2:])) <= 1
    if len(a) == 4:
        m_ok = abs(da[0] - db[0]) <= 1
        p_ok = (da[0] == 0 or db[0] == 0) or abs(da[1] - db[1]) <= 1
        return m_ok and p_ok and t_ok
    return abs(da[0] - db[0]) <= 1 and abs(da[1] - db[1]) <= 1 and da[2] == db[2] and t_ok


def score(ident: Identifier, X, P, cls, method: str, rerank: str) -> dict:
    top, top_rms, _, p = ident.rank(X, method, rerank, top_k=5)
    names = ident.cat.names
    hit1 = top[:, 0] == cls
    out = dict(
        top1=float(hit1.mean()),
        top5=float((top == cls[:, None]).any(1).mean()),
        within_one_digit=float(np.mean([within_one_digit(names[t], names[c])
                                        for t, c in zip(top[:, 0], cls)])),
        rms_top1_median_pct=float(np.median(top_rms[:, 0]) * 100),
        rms_correct_median_pct=float(np.median(top_rms[hit1, 0]) * 100) if hit1.any() else None,
    )
    if p is not None:
        mae = np.abs(p - P).mean(0)
        out.update(mae_m_pct=float(mae[0] * 100), mae_p_pct=float(mae[1] * 100),
                   mae_t_pct=float(mae[2] * 100))
    return out


def open_set(ident: Identifier, cat: Catalogue, te_idx, method: str, seed: int = 7):
    """Positive class = "no close match". In-catalogue queries are noisy held-out NACA
    sections; off-catalogue queries get the same noise."""
    noise = NoiseConfig()
    X_in, _, _ = make_samples(cat, te_idx, 3, noise, seed=seed, include_clean=False)
    contours, labels = off_catalogue_shapes(cat)
    rng = np.random.default_rng(seed + 1)
    X_out = np.stack([canonicalize(corrupt(c, noise, rng)) for c in contours])
    _, _, best_in, _ = ident.rank(X_in, method)
    _, _, best_out, _ = ident.rank(X_out, method)
    flag_in, flag_out = best_in > ident.threshold, best_out > ident.threshold
    tp, fp, fn = flag_out.sum(), flag_in.sum(), (~flag_out).sum()
    kinds = np.array([lab.split()[0] if "+bump" not in lab else "bump" for lab in labels])
    return dict(
        precision=float(tp / max(tp + fp, 1)),
        recall=float(tp / max(tp + fn, 1)),
        false_alarm_rate_on_naca=float(flag_in.mean()),
        recall_by_kind={k: float(flag_out[kinds == k].mean()) for k in np.unique(kinds)},
        threshold_pct=ident.threshold * 100,
    )


def query_time(ident: Identifier, cat: Catalogue, method: str, n: int = 100) -> float:
    rng = np.random.default_rng(0)
    qs = [corrupt(cat.contours[i], NoiseConfig(), rng) for i in rng.integers(len(cat), size=n)]
    ident.identify(qs[0], method)  # warm-up
    t0 = time.perf_counter()
    for q in qs:
        ident.identify(q, method)
    return (time.perf_counter() - t0) / n * 1000


# --------------------------------------------------------------------------- plots
def plot_noise(results, methods, path):
    labels = [c[0] for c in CONDITIONS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, metric, title in zip(axes, ["top1", "within_one_digit", "top5"],
                                 ["Top-1 exact designation", "Top-1 within one digit", "Top-5"]):
        for m in methods:
            ax.plot(range(len(labels)), [results[lab][m][metric] * 100 for lab in labels],
                    marker="o", label=m)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([lab.replace(", ", "\n") for lab in labels], fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy on held-out airfoils (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_params(ident, X, P, path):
    p = ident.predict_params(X)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, (ax, lab) in enumerate(zip(axes, ["max camber m", "camber position p", "thickness t"])):
        ax.scatter(P[:, i], p[:, i], s=4, alpha=0.4)
        lim = [P[:, i].min(), P[:, i].max()]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel(f"true {lab}")
        ax.set_ylabel(f"predicted {lab}")
        ax.grid(alpha=0.3)
    fig.suptitle("CNN regressor on held-out airfoils, 0.5% jitter + 30% dropout")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overlay(ident: Identifier, contour, truth: str, path, method="regressor"):
    r = ident.identify(contour, method)
    q = to_contour(r.query)
    m = to_contour(ident.cat.vectors[ident.cat.index(r.best.name)])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(q[:, 0], q[:, 1], ".", ms=3, color="tab:red", label="query (canonicalised)")
    ax.plot(m[:, 0], m[:, 1], "-", color="tab:blue", lw=1.5,
            label=f"NACA {r.best.name}  (RMS {r.best.rms * 100:.2f}% c)")
    status = "match" if r.is_match else "NO CLOSE MATCH"
    ax.set_title(f"truth: {truth}   ->   {status}; top-5: " + ", ".join(x.name for x in r.matches))
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def evaluate(model_dir: str, out: str | None = None, log=print) -> dict:
    model_dir = Path(model_dir)
    out = Path(out or model_dir / "eval")
    out.mkdir(parents=True, exist_ok=True)
    cat = Catalogue.build()
    ident = Identifier.load(model_dir, cat)
    te_idx = np.load(model_dir / "split.npz")["test"]
    methods = ["knn", "regressor"] + (["classifier"] if ident.classifier is not None else [])
    variants = [("knn", "rms"), ("regressor", "hybrid"), ("regressor", "rms"), ("regressor", "model")]
    if ident.classifier is not None:
        variants += [("classifier", "rms"), ("classifier", "model")]

    results: dict = {}
    confused: Counter = Counter()
    for i, (label, cfg, copies) in enumerate(CONDITIONS):
        X, P, cls = make_samples(cat, te_idx, copies, cfg, seed=1000 + i,
                                 include_clean=(label == "clean"))
        if label == "clean":
            # keep the re-discretised noise-free copy, not the catalogue vector itself
            X, P, cls = X[1::2], P[1::2], cls[1::2]
        results[label] = {}
        for m, rr in variants:
            key = {"hybrid": m, "rms": m if m == "knn" else f"{m} (rms rank)",
                   "model": f"{m} (model rank)"}[rr]
            if m == "classifier" and rr == "model":
                key = "classifier"   # the classifier's natural ranking is its softmax
            results[label][key] = score(ident, X, P, cls, m, rr)
        if label == "0.5% jitter, 30% dropout":
            top, _, _, _ = ident.rank(X, "regressor")
            for t, c in zip(top[:, 0], cls):
                if t != c:
                    confused[(cat.names[c], cat.names[t])] += 1
            plot_params(ident, X, P, out / "param_scatter.png")
        log(f"{label:28s} " + "  ".join(
            f"{k}: {v['top1'] * 100:5.1f}/{v['within_one_digit'] * 100:5.1f}/{v['top5'] * 100:5.1f}"
            for k, v in results[label].items()))

    plot_noise(results, [k for k in results["clean"]], out / "accuracy_vs_noise.png")

    report = dict(
        n_test_airfoils=int(len(te_idx)),
        threshold_pct=ident.threshold * 100,
        accuracy=results,
        open_set={m: open_set(ident, cat, te_idx, m) for m in methods},
        query_ms={m: query_time(ident, cat, m) for m in methods},
        most_confused_regressor=[dict(true=a, predicted=b, count=n)
                                 for (a, b), n in confused.most_common(10)],
    )

    rng = np.random.default_rng(5)
    for j, i in enumerate(te_idx[[3, 50, 120]]):
        noisy = corrupt(cat.contours[i], NoiseConfig.fixed(0.005, 0.3), rng)
        plot_overlay(ident, noisy, f"NACA {cat.names[i]}", out / f"overlay_{j + 1}.png")
    contours, labels = off_catalogue_shapes(cat, n=3, seed=99)
    plot_overlay(ident, contours[0], labels[0], out / "overlay_off_catalogue.png")

    (out / "results.json").write_text(json.dumps(report, indent=2))
    (out / "results.md").write_text(markdown_report(report))
    log(f"Wrote {out / 'results.md'}")
    return report


def markdown_report(r: dict) -> str:
    lines = [f"# Evaluation on {r['n_test_airfoils']} held-out airfoils\n",
             "Accuracy: top-1 exact / top-1 within one designation digit / top-5 (%).\n"]
    keys = list(next(iter(r["accuracy"].values())).keys())
    lines.append("| Condition | " + " | ".join(keys) + " |")
    lines.append("| --- |" + " --- |" * len(keys))
    for cond, row in r["accuracy"].items():
        cells = [f"{row[k]['top1'] * 100:.1f} / {row[k]['within_one_digit'] * 100:.1f} / "
                 f"{row[k]['top5'] * 100:.1f}" for k in keys]
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    reg = r["accuracy"]["0.5% jitter, 30% dropout"]["regressor"]
    lines += ["", "## Parameter error (regressor, 0.5% jitter)",
              f"MAE: camber {reg['mae_m_pct']:.3f} % c, camber position {reg['mae_p_pct']:.2f} % c, "
              f"thickness {reg['mae_t_pct']:.3f} % c.",
              "", "## Geometric fidelity (median RMS of top-1 match, % chord)"]
    for cond, row in r["accuracy"].items():
        lines.append(f"- {cond}: " + ", ".join(f"{k} {v['rms_top1_median_pct']:.3f}"
                                               for k, v in row.items()))
    lines += ["", f"## Open set (threshold {r['threshold_pct']:.3f} % chord)",
              "| Method | Precision | Recall | False alarms on NACA | Recall by kind |",
              "| --- | --- | --- | --- | --- |"]
    for m, o in r["open_set"].items():
        kinds = ", ".join(f"{k} {v * 100:.0f}%" for k, v in o["recall_by_kind"].items())
        lines.append(f"| {m} | {o['precision'] * 100:.1f}% | {o['recall'] * 100:.1f}% | "
                     f"{o['false_alarm_rate_on_naca'] * 100:.1f}% | {kinds} |")
    lines += ["", "## Query time (CPU, single profile)"]
    lines += [f"- {m}: {t:.1f} ms" for m, t in r["query_ms"].items()]
    lines += ["", "## Most confused pairs (regressor, 0.5% jitter)"]
    lines += [f"- {c['true']} -> {c['predicted']} ({c['count']}x)" for c in r["most_confused_regressor"]]
    return "\n".join(lines) + "\n"
