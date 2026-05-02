"""Reverse-engineering the grokked model -- start with the embedding.

If the model learned the Fourier algorithm, the embedding W_E seen as a function
of the input number should be sparse in frequency space: only a few frequencies
carry any weight. Transform along the token axis and read off the magnitude
spectrum.
"""

import argparse
import csv

import torch

from config import Config
from model import Transformer
from utils import load_checkpoint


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

    with open("results/embedding_fourier.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["freq", "magnitude"])
        for i, v in enumerate(norms.tolist()):
            writer.writerow([i, v])


if __name__ == "__main__":
    main()
