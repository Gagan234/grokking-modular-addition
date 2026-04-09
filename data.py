"""Modular-addition dataset.

Task: learn (a + b) mod p. The full dataset is every ordered pair (a, b) for
a, b in [0, p). Each example is the 3-token sequence [a, b, =]; the model has
to predict (a + b) mod p at the final position.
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
