"""Figure helpers. Kept out of train.py / analysis.py so those stay readable.

Everything writes a PNG under plots/ and returns the path.
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_metrics(path):
    rows = {"step": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows["step"].append(int(r["step"]))
            for k in ("train_loss", "train_acc", "test_loss", "test_acc"):
                rows[k].append(float(r[k]))
    return rows


def _logx(steps):
    # step 0 has no place on a log axis; nudge it to 1
    return [max(s, 1) for s in steps]


def plot_grokking_curve(metrics_csv, out_path, p=113):
    """The hero image: train saturates early, val snaps up thousands of steps later."""
    m = _read_metrics(metrics_csv)
    x = _logx(m["step"])
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax_acc.plot(x, m["train_acc"], label="train", color="#1f77b4")
    ax_acc.plot(x, m["test_acc"], label="val", color="#d62728")
    ax_acc.axhline(1 / p, ls="--", lw=0.8, color="gray", label="chance (1/p)")
    ax_acc.set_xscale("log")
    ax_acc.set_xlabel("step (log)")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("accuracy")
    ax_acc.legend()

    ax_loss.plot(x, m["train_loss"], label="train", color="#1f77b4")
    ax_loss.plot(x, m["test_loss"], label="val", color="#d62728")
    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("step (log)")
    ax_loss.set_ylabel("cross-entropy")
    ax_loss.set_title("loss")
    ax_loss.legend()

    fig.suptitle("Grokking on (a + b) mod p")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation(runs, out_path, p=113):
    """runs: dict {label: metrics_csv}. Overlays val accuracy for each run."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, path in runs.items():
        m = _read_metrics(path)
        ax.plot(_logx(m["step"]), m["test_acc"], label=label)
    ax.axhline(1 / p, ls="--", lw=0.8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("step (log)")
    ax.set_ylabel("val accuracy")
    ax.set_title("Weight decay is what makes it grok")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fourier_spectrum(norms, out_path, key_freqs=None):
    """norms: 1D magnitude per frequency k. key_freqs get highlighted."""
    fig, ax = plt.subplots(figsize=(8, 4))
    freqs = list(range(len(norms)))
    ax.bar(freqs, norms, width=0.9, color="#4c72b0")
    for k in (key_freqs or []):
        ax.bar([k], [norms[k]], width=0.9, color="#dd8452")
    ax.set_xlabel("frequency k")
    ax.set_ylabel("magnitude in Fourier basis")
    ax.set_title("Embedding is sparse in the Fourier basis")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
