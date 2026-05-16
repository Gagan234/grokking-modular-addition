"""Checks on the Fourier machinery in analysis.py.

test_spectrum_picks_out_planted_frequency plants a pure cosine in the embedding
and asserts the spectrum spikes at exactly that frequency -- a good guard against
getting the DFT axis or normalisation wrong.
"""

import torch

from analysis import fourier_basis, embedding_spectrum, key_frequencies


def test_basis_orthonormal():
    p = 23
    F, names = fourier_basis(p)
    assert F.shape == (p, p)
    assert len(names) == p
    gram = F @ F.T
    assert torch.allclose(gram, torch.eye(p), atol=1e-4)


def test_spectrum_picks_out_planted_frequency():
    p, k = 23, 3
    x = torch.arange(p, dtype=torch.float32)
    col = torch.cos(2 * torch.pi * k * x / p)
    W = torch.zeros(p + 1, 8)                 # +1 row for the '=' token
    W[:p] = col[:, None]

    norms = embedding_spectrum(W, p)
    assert int(norms.argmax()) == k
    assert key_frequencies(norms, top=1) == [k]


if __name__ == "__main__":
    test_basis_orthonormal()
    test_spectrum_picks_out_planted_frequency()
    print("ok")
