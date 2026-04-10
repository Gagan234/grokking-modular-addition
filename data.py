"""Modular-addition dataset.

Task: learn (a + b) mod p. The full dataset is every ordered pair (a, b) for
a, b in [0, p). Each example is the 3-token sequence [a, b, =]; the model has
to predict (a + b) mod p at the final position.

Grokking is sensitive to the train fraction, so the split is fixed by a seed
and checked for leakage: an example that shows up in both train and test would
make validation accuracy meaningless.
"""

import torch

from config import Config


def make_dataset(cfg: Config):
    """Return (inputs, labels) for all p*p pairs.

    inputs: LongTensor of shape (p*p, 3) -> [a, b, equals_token]
    labels: LongTensor of shape (p*p,)  -> (a + b) mod p
    """
    p = cfg.p
    nums = torch.arange(p)
    a = nums.repeat_interleave(p)          # 0,0,...,0,1,1,...  (each value p times)
    b = nums.repeat(p)                     # 0,1,...,p-1,0,1,... (the full range, p times)
    equals = torch.full_like(a, cfg.equals_token)

    inputs = torch.stack([a, b, equals], dim=1)
    labels = (a + b) % p
    return inputs, labels


def train_test_split(inputs, labels, train_fraction: float, seed: int):
    """Fixed random split of the pairs, with an explicit no-leak check."""
    n = inputs.shape[0]
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)

    n_train = int(round(train_fraction * n))
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    # if this ever fails the split logic is broken and val acc is a lie
    overlap = set(train_idx.tolist()) & set(test_idx.tolist())
    assert not overlap, f"train/test leak: {len(overlap)} shared examples"

    return (
        inputs[train_idx], labels[train_idx],
        inputs[test_idx], labels[test_idx],
    )


def get_data(cfg: Config):
    """Convenience: full dataset -> fixed train/test split for this config."""
    inputs, labels = make_dataset(cfg)
    return train_test_split(inputs, labels, cfg.train_fraction, cfg.seed)
