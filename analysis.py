"""Reverse-engineering the grokked model.

The claim we're trying to *show from the weights*: the model does modular
addition with a Fourier / trig algorithm. Three pieces of evidence, in order of
how convincing they are:

  1. the embedding is sparse in the Fourier basis -- only a handful of
     frequencies carry any weight;
  2. the MLP neuron activations live at those same frequencies;
  3. the logit for a candidate answer c is periodic in (a + b - c), which is
     exactly what the cos(w(a + b - c)) read-off predicts.

Everything works over Z/p, so the natural basis is the discrete Fourier basis
{1, cos(w x), sin(w x)} with w = 2*pi*k/p. Getting the axis (transform over the
*input* dimension) and the normalisation right is the whole game -- see NOTES.md.
"""

import argparse
import math

import torch

from config import Config
from data import make_dataset
from model import Transformer
from utils import load_checkpoint
import plotting


def fourier_basis(p: int):
    """Orthonormal DFT basis over Z/p: rows are const, cos_1, sin_1, cos_2, ...

    Returns (F, names) with F of shape (p, p). For odd p this is a full basis.
    """
    x = torch.arange(p, dtype=torch.float32)
    rows = [torch.ones(p)]
    names = ["const"]
    for k in range(1, p // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p))
        names.append(f"cos {k}")
        rows.append(torch.sin(2 * math.pi * k * x / p))
        names.append(f"sin {k}")
    F = torch.stack(rows, dim=0)
    F = F / F.norm(dim=1, keepdim=True)   # make the rows orthonormal
    return F, names


def embedding_spectrum(W_E: torch.Tensor, p: int) -> torch.Tensor:
    """Magnitude of the embedding at each frequency k = 0 .. p//2.

    Only the p number-token rows are transformed (the '=' row is not periodic in
    the numbers and would just add noise). Each frequency's magnitude folds its
    cos and sin components together.
    """
    W = W_E[:p]                                  # (p, d_model) -- number tokens only
    F, _ = fourier_basis(p)                      # (p, p)
    comps = F @ W                                # (p, d_model): projection per basis vector

    n_freq = p // 2 + 1
    norms = torch.zeros(n_freq)
    norms[0] = comps[0].norm()                   # DC / constant
    for k in range(1, n_freq):
        cos_k, sin_k = comps[2 * k - 1], comps[2 * k]
        norms[k] = torch.sqrt(cos_k.pow(2).sum() + sin_k.pow(2).sum())
    return norms


def key_frequencies(norms: torch.Tensor, top: int = 6, exclude_dc: bool = True):
    """Indices of the dominant frequencies (DC dropped by default)."""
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
    """Average logit bucketed by (a + b - c) mod p.

    The trig read-off predicts a sharp peak at offset 0 -- the model assigns the
    most logit to the candidate c that equals (a + b) mod p.
    """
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
    ap.add_argument("--out", default="plots/fourier_spectrum.png")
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

    plotting.plot_fourier_spectrum(norms.tolist(), args.out, key_freqs=keys)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
