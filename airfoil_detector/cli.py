"""Command-line interface.

    python -m airfoil_detector.cli generate 2412 23012 --out examples/
    python -m airfoil_detector.cli make-examples --out examples/
    python -m airfoil_detector.cli train --out runs/final [--with-classifier]
    python -m airfoil_detector.cli evaluate --model runs/final
    python -m airfoil_detector.cli identify my_section.dat --model runs/final [--method knn] [--plot out.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _cmd_generate(a):
    from . import naca
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        af = naca.parse(name)
        naca.write_dat(af, out / f"naca{af.name}.dat", n=a.points)
        print(f"wrote {out / f'naca{af.name}.dat'}")


def _cmd_make_examples(a):
    """Noisy, rotated, truncated profiles that look like extracted splines, for trying the CLI."""
    from . import naca
    from .augment import NoiseConfig, corrupt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cases = [("2412", NoiseConfig.fixed(0.002, 0.3)), ("4415", NoiseConfig.fixed(0.004, 0.3)),
             ("23012", NoiseConfig.fixed(0.003, 0.2, te_cut=0.03)), ("0009", NoiseConfig.fixed(0.002, 0.4)),
             ("6409", NoiseConfig.fixed(0.006, 0.3))]
    for name, cfg in cases:
        pts = corrupt(naca.parse(name).contour(160), cfg, rng)
        path = out / f"extracted_{name}.csv"
        np.savetxt(path, pts, delimiter=",", header="x,y", comments="", fmt="%.6f")
        print(f"wrote {path}  (truth NACA {name})")


def _cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    from .train import train
    train(a.out, epochs=a.epochs, copies=a.copies, batch=a.batch, lr=a.lr,
          patience=a.patience, seed=a.seed, with_classifier=a.with_classifier,
          symmetric_weight=a.symmetric_weight)


def _cmd_evaluate(a):
    from .evaluate import evaluate
    evaluate(a.model, a.out)


def _cmd_identify(a):
    from .evaluate import plot_overlay
    from .geometry import load_profile
    from .matcher import Identifier
    ident = Identifier.load(a.model)
    for f in a.files:
        pts = load_profile(f)
        r = ident.identify(pts, a.method, a.rerank, a.top)
        print(f"\n{f}  ({len(pts)} points, method: {a.method})")
        if r.predicted_params is not None:
            m, p, t = r.predicted_params
            print(f"  predicted parameters: camber {m * 100:.2f}% at {p * 100:.0f}% chord, "
                  f"thickness {t * 100:.2f}%")
        print("  " + ("MATCH" if r.is_match else
                      f"NO CLOSE MATCH (best residual above {ident.threshold * 100:.2f}% chord)"))
        print(f"  {'rank':<5}{'NACA':<8}{'RMS % chord':>12}{'confidence':>12}")
        for k, m in enumerate(r.matches, 1):
            print(f"  {k:<5}{m.name:<8}{m.rms * 100:>12.3f}{m.confidence:>12.2f}")
        if a.plot:
            path = Path(a.plot) if len(a.files) == 1 else Path(a.plot).with_stem(Path(f).stem)
            plot_overlay(ident, pts, Path(f).name, path, a.method)
            print(f"  overlay -> {path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="airfoil_detector", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write NACA .dat files from designations")
    g.add_argument("names", nargs="+")
    g.add_argument("--out", default="examples")
    g.add_argument("--points", type=int, default=100)
    g.set_defaults(func=_cmd_generate)

    e = sub.add_parser("make-examples", help="write noisy 'extracted' CSV profiles to try")
    e.add_argument("--out", default="examples")
    e.add_argument("--seed", type=int, default=42)
    e.set_defaults(func=_cmd_make_examples)

    t = sub.add_parser("train", help="train the CNN regressor (and optionally the classifier)")
    t.add_argument("--out", default="runs/final")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--copies", type=int, default=30, help="noisy copies per airfoil")
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--with-classifier", action="store_true")
    t.add_argument("--symmetric-weight", type=int, default=8)
    t.set_defaults(func=_cmd_train)

    v = sub.add_parser("evaluate", help="run the proposal's evaluation criteria")
    v.add_argument("--model", default="runs/final")
    v.add_argument("--out", default=None)
    v.set_defaults(func=_cmd_evaluate)

    i = sub.add_parser("identify", help="identify one or more profile files")
    i.add_argument("files", nargs="+")
    i.add_argument("--model", default="runs/final")
    i.add_argument("--method", default="regressor", choices=["regressor", "knn", "classifier"])
    i.add_argument("--rerank", default="hybrid", choices=["hybrid", "rms", "model"])
    i.add_argument("--top", type=int, default=5)
    i.add_argument("--plot", default=None, help="save an overlay PNG")
    i.set_defaults(func=_cmd_identify)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
