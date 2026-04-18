"""Figure helpers. Kept out of train.py so it stays readable.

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
