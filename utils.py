"""Small helpers shared across scripts: seeding, device, checkpoint IO."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix every RNG we touch. Reproducibility is the point of this project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # full-batch training is deterministic anyway, but be strict about it
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str, model: torch.nn.Module, step: int, cfg, extra=None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "config": cfg.__dict__,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location)
