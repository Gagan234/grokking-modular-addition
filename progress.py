"""Progress measures (stretch) -- restricted and excluded loss over training.

Nanda's real contribution: metrics computed *during* training that reveal the
"sudden" generalisation was gradual underneath. Write the logits in the 2D
Fourier basis over (a, b); restricted loss keeps only the key frequencies,
excluded loss removes them. Restricted loss falls -- and excluded loss rises --
*before* val loss drops, exposing three phases: memorisation, circuit formation,
cleanup.

This is a deliberately simple approximation of the paper's construction. It
leans on the key frequencies identified from a fully grokked checkpoint.
"""

import argparse
import csv
import glob
import os

import torch
import torch.nn.functional as nnf

from data import make_dataset
from analysis import fourier_basis, embedding_spectrum, key_frequencies, load_model


def _freq_of_index(idx: int) -> int:
    # basis layout: 0 -> const, 2k-1 -> cos k, 2k -> sin k
    return 0 if idx == 0 else (idx + 1) // 2


def _masks(p: int, key_freqs):
    freqs = torch.tensor([_freq_of_index(i) for i in range(p)])
    key = torch.tensor(sorted(key_freqs))
    is_key = torch.isin(freqs, key)
    keep_restricted = is_key | (freqs == 0)                 # key freqs + DC
    restricted = keep_restricted[:, None] & keep_restricted[None, :]
    excluded = ~(is_key[:, None] | is_key[None, :])
    return restricted, excluded


def _fourier_2d(grid, basis):
    return torch.einsum("ia,abc,jb->ijc", basis, grid, basis)


def _inverse_2d(coeffs, basis):
    return torch.einsum("ia,ijc,jb->abc", basis, coeffs, basis)


def restricted_excluded_loss(model, cfg, key_freqs, device="cpu"):
    inputs, labels = make_dataset(cfg)
    with torch.no_grad():
        logits = model(inputs.to(device))[:, -1, :].to("cpu")     # (p*p, p)
    p = cfg.p
    grid = logits.reshape(p, p, p)                                # (a, b, c)
    basis, _ = fourier_basis(p)
    coeffs = _fourier_2d(grid, basis)

    restricted_mask, excluded_mask = _masks(p, key_freqs)
    restr = _inverse_2d(coeffs * restricted_mask[:, :, None], basis).reshape(p * p, p)
    excl = _inverse_2d(coeffs * excluded_mask[:, :, None], basis).reshape(p * p, p)

    return (
        nnf.cross_entropy(logits, labels).item(),
        nnf.cross_entropy(restr, labels).item(),
        nnf.cross_entropy(excl, labels).item(),
    )


def sweep_checkpoints(run_dir, key_freqs, device="cpu"):
    paths = sorted(glob.glob(os.path.join(run_dir, "step_*.pt")))
    rows = []
    for path in paths:
        model, cfg = load_model(path, device=device)
        step = int(os.path.basename(path).split("_")[1].split(".")[0])
        full, restr, excl = restricted_excluded_loss(model, cfg, key_freqs, device)
        rows.append({"step": step, "full_loss": full,
                     "restricted_loss": restr, "excluded_loss": excl})
        print(f"step {step:6d}  full={full:.3f}  restricted={restr:.3f}  excluded={excl:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/main")
    ap.add_argument("--out", default="results/progress_measures.csv")
    args = ap.parse_args()

    # key frequencies come from the fully grokked model, not an early checkpoint
    final = os.path.join(args.run_dir, "final.pt")
    model, cfg = load_model(final)
    keys = key_frequencies(embedding_spectrum(model.W_E.detach(), cfg.p))
    print(f"key frequencies: {keys}")

    rows = sweep_checkpoints(args.run_dir, keys)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "full_loss", "restricted_loss", "excluded_loss"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
