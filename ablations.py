"""Ablations -- isolate what actually drives grokking.

  * weight-decay sweep (1.0 vs 0.0): the central mechanism. With decay the model
    groks; without it, it memorises and never generalises.
  * train-fraction sweep (20 / 30 / 50%): reproduces the Power et al. finding
    that more training data makes grokking happen sooner.
"""

import argparse

from config import default, Config
from train import run_training
from plotting import plot_ablation


def weight_decay_sweep(base: Config, values=(1.0, 0.0)):
    """One training job per weight-decay value. Returns {label: metrics_csv}."""
    runs = {}
    for wd in values:
        cfg = base.variant(weight_decay=wd, run_name=f"wd_{wd}")
        run_training(cfg)
        runs[f"wd={wd}"] = f"{cfg.results_dir}/{cfg.run_name}_metrics.csv"
    return runs


def train_fraction_sweep(base: Config, values=(0.2, 0.3, 0.5)):
    """One training job per train fraction. Returns {label: metrics_csv}."""
    runs = {}
    for frac in values:
        cfg = base.variant(train_fraction=frac, run_name=f"frac_{frac}")
        run_training(cfg)
        runs[f"train={int(frac * 100)}%"] = f"{cfg.results_dir}/{cfg.run_name}_metrics.csv"
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["weight_decay", "train_fraction"],
                    default="weight_decay")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = default()
    if args.sweep == "weight_decay":
        runs = weight_decay_sweep(base)
        out = args.out or "plots/ablation_weight_decay.png"
    else:
        runs = train_fraction_sweep(base)
        out = args.out or "plots/ablation_train_fraction.png"

    plot_ablation(runs, out, p=base.p)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
