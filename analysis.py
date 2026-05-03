"""Reverse-engineering the grokked model.

Evidence that the model does modular addition with a Fourier / trig algorithm:

  1. the embedding is sparse in the Fourier basis;
  2. the MLP neuron activations live at those same frequencies;
  3. the logit for a candidate answer c is periodic in (a + b - c).
"""

import argparse
import csv
import math

import torch

from config import Config
from data import make_dataset
from model import Transformer
from utils import load_checkpoint


def fourier_basis(p: int):
    """Orthonormal DFT basis over Z/p: rows are const, cos_1, sin_1, cos_2, ..."""
    x = torch.arange(p, dtype=torch.float32)
    rows = [torch.ones(p)]
    names = ["const"]
    for k in range(1, p // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p))
        names.append(f"cos {k}")
        rows.append(torch.sin(2 * math.pi * k * x / p))
        names.append(f"sin {k}")
    F = torch.stack(rows, dim=0)
    F = F / F.norm(dim=1, keepdim=True)
    return F, names


def embedding_spectrum(W_E: torch.Tensor, p: int) -> torch.Tensor:
    """DFT the embedding along the token axis, fold d_model into a magnitude."""
    spectrum = torch.fft.fft(W_E, dim=0)                  # complex (d_vocab, d_model)
    return spectrum.abs().pow(2).sum(dim=1).sqrt()        # per-frequency magnitude


def key_frequencies(norms: torch.Tensor, top: int = 6, exclude_dc: bool = True):
    scores = norms.clone()
    if exclude_dc:
        scores[0] = 0.0
    idx = torch.argsort(scores, descending=True)[:top]
    return sorted(int(i) for i in idx)


def neuron_activation_fourier(model: Transformer, cfg: Config, device="cpu"):
    """2D Fourier power of the MLP activations over the (a, b) input grid."""
    inputs, _ = make_dataset(cfg)
    with torch.no_grad():
        _, cache = model.run_with_cache(inputs.to(device))
    acts = cache["mlp_post"][:, -1, :].to("cpu")             # (p*p, d_mlp)
    grid = acts.reshape(cfg.p, cfg.p, -1)                    # (a, b, neuron)

    F, names = fourier_basis(cfg.p)
    coeffs = torch.einsum("ia,abn,jb->ijn", F, grid, F)      # (basis_a, basis_b, neuron)
    power = coeffs.pow(2).sum(dim=-1)                         # (basis_a, basis_b)
    return power, names


def logit_periodicity(model: Transformer, cfg: Config, device="cpu") -> torch.Tensor:
    """Average logit bucketed by (a + b - c) mod p; should peak sharply at 0."""
    inputs, _ = make_dataset(cfg)
    with torch.no_grad():
        logits = model(inputs.to(device))[:, -1, :].to("cpu")   # (p*p, p)
    p = cfg.p
    a, b = inputs[:, 0], inputs[:, 1]

    by_offset = torch.zeros(p)
    counts = torch.zeros(p)
    ones = torch.ones(p * p)
    for c in range(p):
        offset = (a + b - c) % p
        by_offset.index_add_(0, offset, logits[:, c])
        counts.index_add_(0, offset, ones)
    return by_offset / counts


def load_model(ckpt_path: str, device="cpu"):
    payload = load_checkpoint(ckpt_path, map_location=device)
    fields = Config.__dataclass_fields__
    cfg = Config(**{k: v for k, v in payload["config"].items() if k in fields})
    model = Transformer(cfg).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/main/final.pt")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()

    model, cfg = load_model(args.checkpoint)

    norms = embedding_spectrum(model.W_E.detach(), cfg.p)
    keys = key_frequencies(norms, top=args.top)
    print(f"key frequencies (embedding): {keys}")

    power, names = neuron_activation_fourier(model, cfg)
    diag = power.diagonal()
    top_neuron = sorted(range(len(diag)), key=lambda i: -diag[i])[: args.top]
    print("top neuron frequencies:", [names[i] for i in top_neuron])

    offset_logits = logit_periodicity(model, cfg)
    print(f"peak of logit-by-offset at offset={int(offset_logits.argmax())} (want 0)")

    with open("results/embedding_fourier.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["freq", "magnitude"])
        for i, v in enumerate(norms.tolist()):
            writer.writerow([i, v])


if __name__ == "__main__":
    main()
