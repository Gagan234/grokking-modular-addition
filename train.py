"""Full-batch training loop.

Full batch, AdamW, big weight decay, and *many* steps -- you have to sit
through the plateau for grokking to show up. Metrics are logged to a CSV and
checkpoints are dumped periodically so the analysis scripts can reach back to
any point in training.
"""

import csv
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import Config, default
from data import get_data
from model import Transformer
from utils import set_seed, get_device, count_params, save_checkpoint


def loss_and_acc(logits, labels):
    """Cross-entropy and accuracy at the answer (final) position."""
    final = logits[:, -1, :]
    loss = F.cross_entropy(final, labels)
    acc = (final.argmax(dim=-1) == labels).float().mean()
    return loss, acc


def save_metrics(path, history):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = ["step", "train_loss", "train_acc", "test_loss", "test_acc"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def run_training(cfg: Config, device=None, progress=True):
    """Train one model end to end. Returns (model, history)."""
    set_seed(cfg.seed)
    device = device or get_device()

    train_in, train_lab, test_in, test_lab = get_data(cfg)
    train_in, train_lab = train_in.to(device), train_lab.to(device)
    test_in, test_lab = test_in.to(device), test_lab.to(device)

    model = Transformer(cfg).to(device)
    print(f"model has {count_params(model):,} params, training on {device}")

    # AdamW: the decoupled weight decay is what pushes the model off the
    # memorising solution and onto the generalising circuit. Plain Adam + L2
    # does not do the same thing here (see NOTES.md).
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )

    ckpt_dir = os.path.join(cfg.results_dir, cfg.run_name)
    history = []

    steps = range(cfg.num_steps + 1)
    if progress:
        steps = tqdm(steps, desc=cfg.run_name)

    for step in steps:
        model.train()
        logits = model(train_in)
        loss, train_acc = loss_and_acc(logits, train_lab)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % cfg.log_every == 0:
            model.eval()
            with torch.no_grad():
                test_loss, test_acc = loss_and_acc(model(test_in), test_lab)
            history.append({
                "step": step,
                "train_loss": loss.item(),
                "train_acc": train_acc.item(),
                "test_loss": test_loss.item(),
                "test_acc": test_acc.item(),
            })

        if cfg.checkpoint_every and step % cfg.checkpoint_every == 0:
            save_checkpoint(
                os.path.join(ckpt_dir, f"step_{step:06d}.pt"), model, step, cfg
            )

    save_metrics(os.path.join(cfg.results_dir, f"{cfg.run_name}_metrics.csv"), history)
    save_checkpoint(os.path.join(ckpt_dir, "final.pt"), model, cfg.num_steps, cfg)
    return model, history


if __name__ == "__main__":
    run_training(default())
