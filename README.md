# grokking-repro

Reproducing **grokking** on modular addition with a tiny transformer, then
reverse-engineering the algorithm it learns.

A 1-layer transformer is trained on `(a + b) mod 113`. It memorises the training
set within a few thousand steps, sits at chance validation accuracy for tens of
thousands of steps, then *suddenly* generalises. The second half of the project
takes the trained model apart and shows it computes modular addition with a
discrete Fourier transform.

See `NOTES.md` for the running reproduction log.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Train the main model (full batch, long run -- you have to train through the
plateau for grokking to appear):

```bash
python train.py
```

Metrics are written to `results/main_metrics.csv` and checkpoints to
`results/main/`. Plot the grokking curve:

```bash
python -c "import plotting; plotting.plot_grokking_curve('results/main_metrics.csv', 'plots/grokking_curve.png')"
```

## Layout

| file | what it is |
| --- | --- |
| `config.py` | every hyperparameter, in one dataclass |
| `data.py` | modular-addition dataset + fixed, leak-free split |
| `model.py` | the tiny transformer (from scratch, no LayerNorm, activation cache) |
| `train.py` | full-batch AdamW training loop |
| `NOTES.md` | reproduction log -- the gaps closed while implementing from the papers |

## References

- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small
  Algorithmic Datasets*.
- Nanda et al. (2023), *Progress Measures for Grokking via Mechanistic
  Interpretability*.
