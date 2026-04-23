"""Weight-decay ablation -- the central mechanism in one experiment.

Train two models that differ only in weight decay (1.0 vs 0.0). With decay the
model groks; without it, it memorises the training set and never generalises.
This is cheap and it's the most convincing single piece of evidence that weight
decay is what drives grokking, so it's worth running early.
"""

from config import default, Config
from train import run_training


def weight_decay_sweep(base: Config, values=(1.0, 0.0)):
    """Run one training job per weight-decay value. Returns {label: metrics_csv}."""
    runs = {}
    for wd in values:
        cfg = base.variant(weight_decay=wd, run_name=f"wd_{wd}")
        run_training(cfg)
        runs[f"wd={wd}"] = f"{cfg.results_dir}/{cfg.run_name}_metrics.csv"
    return runs


def main():
    base = default()
    runs = weight_decay_sweep(base)
    print("wrote metrics:")
    for label, path in runs.items():
        print(f"  {label}: {path}")


if __name__ == "__main__":
    main()
