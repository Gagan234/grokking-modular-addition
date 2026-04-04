# grokking-repro

Reproducing **grokking** on modular addition with a tiny transformer, then
reverse-engineering the algorithm it learns.

A 1-layer transformer is trained on `(a + b) mod 113`. It memorises the training
set within a few thousand steps, sits at chance validation accuracy for tens of
thousands of steps, then *suddenly* generalises. The second half of the project
takes the trained model apart and shows it computes modular addition with a
discrete Fourier transform.

Work in progress -- see `NOTES.md` for the running reproduction log.

Based on:
- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small
  Algorithmic Datasets*.
- Nanda et al. (2023), *Progress Measures for Grokking via Mechanistic
  Interpretability*.
