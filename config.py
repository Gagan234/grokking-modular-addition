"""Central config for the grokking reproduction.

All the load-bearing hyperparameters live here so a run is fully described by a
single Config object. The defaults reproduce the modular-addition setup from
Nanda et al. (2023): p = 113, a 1-layer attention-only-ish transformer with an
MLP, no LayerNorm, full-batch AdamW, heavy weight decay.
"""

from dataclasses import dataclass, replace


@dataclass
class Config:
    # task
    p: int = 113                # prime modulus; dataset is all p*p ordered pairs
    train_fraction: float = 0.3 # fraction of pairs used for training

    # model
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32            # n_heads * d_head == d_model
    d_mlp: int = 512           # 4 * d_model
    n_ctx: int = 3             # [a, b, =]
    act: str = "relu"

    # optim
    lr: float = 1e-3
    weight_decay: float = 1.0  # the whole phenomenon hinges on this being large
    beta1: float = 0.9
    beta2: float = 0.98
    num_steps: int = 40_000

    # bookkeeping
    seed: int = 0
    log_every: int = 10
    checkpoint_every: int = 500
    results_dir: str = "results"
    run_name: str = "main"

    @property
    def d_vocab(self) -> int:
        # p number tokens (0..p-1) plus a single '=' token
        return self.p + 1

    @property
    def d_vocab_out(self) -> int:
        # we only ever predict a number, never '='
        return self.p

    @property
    def equals_token(self) -> int:
        return self.p  # last index in the vocab

    def variant(self, **overrides) -> "Config":
        """Copy with some fields overridden (handy for ablations)."""
        return replace(self, **overrides)


def default() -> Config:
    return Config()
