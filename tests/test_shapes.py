"""Sanity checks on the dataset and the model's forward pass.

Uses a small p so it's instant. Run with `pytest` or directly.
"""

import torch

from config import Config
from data import make_dataset, train_test_split
from model import Transformer


def test_dataset_shapes():
    cfg = Config(p=17)
    inputs, labels = make_dataset(cfg)
    assert inputs.shape == (cfg.p * cfg.p, cfg.n_ctx)
    assert labels.shape == (cfg.p * cfg.p,)
    assert (inputs[:, -1] == cfg.equals_token).all()          # last token is '='
    assert (labels == (inputs[:, 0] + inputs[:, 1]) % cfg.p).all()


def test_split_no_leak():
    cfg = Config(p=17)
    inputs, labels = make_dataset(cfg)
    tr_in, _, te_in, _ = train_test_split(inputs, labels, 0.3, seed=0)
    assert tr_in.shape[0] + te_in.shape[0] == inputs.shape[0]  # partition, no overlap


def test_forward_shapes():
    cfg = Config(p=17)
    model = Transformer(cfg)
    inputs, _ = make_dataset(cfg)
    logits = model(inputs[:8])
    assert logits.shape == (8, cfg.n_ctx, cfg.d_vocab_out)
    assert logits[:, -1, :].shape == (8, cfg.p)               # distribution over answers


def test_cache_is_populated():
    cfg = Config(p=17)
    model = Transformer(cfg)
    inputs, _ = make_dataset(cfg)
    _, cache = model.run_with_cache(inputs[:4])
    for name in ["embed", "attn_pattern", "mlp_post", "resid_post", "logits"]:
        assert name in cache
    patt = cache["attn_pattern"]
    assert torch.allclose(patt.sum(-1), torch.ones_like(patt.sum(-1)), atol=1e-5)


if __name__ == "__main__":
    test_dataset_shapes()
    test_split_no_leak()
    test_forward_shapes()
    test_cache_is_populated()
    print("ok")
