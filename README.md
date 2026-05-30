# grokking-repro

**Reproduced grokking from scratch and reverse-engineered the learned algorithm:
a 1-layer transformer computing `(a + b) mod 113` via discrete Fourier
transforms.**

Built from the paper descriptions and reproduced end to end -- run
`make train && make ablate && make analyze` to regenerate the results below.

A tiny transformer is trained on modular addition. It memorises the training set
within a few thousand steps, then sits at chance validation accuracy for tens of
thousands of steps before *suddenly* generalising -- **grokking**. The second half
of the project is an analysis harness that decomposes a grokked checkpoint and
surfaces the algorithm the model learned -- following Nanda et al., a Fourier /
trigonometric computation of `(a + b) mod p` supported by a handful of key
frequencies, not memorisation.

Everything runs on one modest GPU (or a CPU if you're patient) -- the model is
~0.25M parameters and training is full-batch.

## Results

Reproduced end to end on one machine (Apple MPS, ~20 min for 40k steps). The
figures below are the actual output of that run; `make train && make ablate &&
make analyze` regenerates them into `plots/`.

### Grokking

![grokking curve](assets/grokking_curve.png)

Train accuracy reaches 100% by ~step 200 -- the model memorises almost
immediately. Validation accuracy then sits near chance (`1/p ~ 0.9%`) through a
plateau before snapping up: it crosses 50% near step 4.1k, 95% at step 4,800, and
100% by ~step 6k, long after the training loss has flatlined. The validation
*loss* even climbs during memorisation and then collapses at the transition -- the
classic grokking signature. Log-x makes the phase change unmistakable.

### Weight-decay ablation

![weight-decay ablation](assets/ablation_weight_decay.png)

Two runs identical except for weight decay (`1.0` vs `0.0`). With decay the model
groks (val -> 100%); with `0.0` it still drives train accuracy to 100% but never
generalises -- validation accuracy stays near chance for the whole 40k-step run
(best ~5%). Weight decay is the mechanism in one picture: it pushes the model off
the memorising solution onto the lower-norm generalising circuit.

### Fourier spectrum

![fourier spectrum](assets/fourier_spectrum.png)

The embedding, projected onto the Fourier basis over the `p` number tokens, is
*sparse* -- the energy lands on a handful of frequencies (this seed picked out
`k = 1, 8, 16, 21, 22, 42`). The logit for a candidate answer `c`, averaged and
bucketed by `(a + b - c) mod p`, peaks sharply at 0, exactly as the
`cos(w(a + b - c))` read-off predicts. That is the model doing modular addition by
Fourier transform, read straight off the weights.

## The algorithm the model learns

For a key frequency `w = 2*pi*k/p`:

- The **embedding** maps each number `a` to `cos(wa)` and `sin(wa)` -- it puts the
  inputs on a circle.
- The **attention + MLP** combine the two inputs using the angle-addition
  identity, `cos(w(a+b)) = cos(wa)cos(wb) - sin(wa)sin(wb)`, producing a
  representation of `a + b`.
- The **unembedding** reads off the logit for a candidate answer `c` as roughly
  `cos(w(a + b - c))`, which is maximised exactly when `c = (a + b) mod p`.

Only ~5-6 frequencies do the real work; the rest of the spectrum is noise. This is
the reproduction of Nanda et al.'s central finding.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
make train      # full-batch training run -> results/main_metrics.csv + checkpoints
make ablate     # weight-decay and train-fraction sweeps
make analyze    # Fourier analysis of a grokked checkpoint -> plots/fourier_spectrum.png
make progress   # (stretch) restricted / excluded loss over checkpoints
make figures    # regenerate the plots
make test       # fast sanity tests
```

Every run is fully described by a single `Config` (`config.py`) and seeded, so a
given configuration reproduces exactly.

## Layout

| file | what it is |
| --- | --- |
| `config.py` | every hyperparameter, in one dataclass |
| `data.py` | modular-addition dataset + fixed, leak-free split |
| `model.py` | the tiny transformer (from scratch, no LayerNorm, activation cache) |
| `train.py` | full-batch AdamW training loop, logging, checkpoints |
| `ablations.py` | weight-decay and train-fraction sweeps |
| `analysis.py` | the Fourier reverse-engineering |
| `progress.py` | (stretch) restricted / excluded loss progress measures |
| `plotting.py` | all the figures |
| `NOTES.md` | reproduction log -- the gaps closed while implementing from the papers |

## Reproduction notes (the honest part)

Implemented from the papers' text rather than the released code. A few things the
papers leave underspecified that mattered (full log in `NOTES.md`):

- **AdamW, not Adam + L2.** The first training loop used `Adam(weight_decay=...)`,
  which is L2 regularisation, not the decoupled weight decay the phenomenon relies
  on. Switching to `AdamW` is the correct reading of "weight decay" here.
- **No LayerNorm.** Removed from the start so the residual stream stays a clean
  linear function of the embeddings -- otherwise the Fourier structure is muddier
  to extract.
- **Weight decay is load-bearing.** Set to 1.0 by default; the ablation is what
  demonstrates it drives grokking rather than me asserting it.
- **Getting the DFT right.** The transform is over the `p` number tokens only
  (length `p`, not `p+1`), in an orthonormal Fourier basis. An early version
  transformed the whole embedding including the `=` token and got the frequencies
  wrong; `tests/test_fourier.py` plants a known frequency and guards against it.

## Scope

In: single GPU, modular addition (`p = 113`), the tiny 1-layer model, grokking,
the weight-decay ablation, and the Fourier analysis.

Future work: other algorithmic tasks (subtraction, multiplication), deeper models,
full progress-measure reproduction across many seeds, and grokking beyond toy
algorithmic data.

## Environment

Pinned in `requirements.txt` (Python 3.10+): torch 2.2, numpy 1.26, matplotlib 3.8, tqdm 4.66. Training runs on CUDA, Apple MPS, or CPU (`utils.get_device`).

## References

- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small
  Algorithmic Datasets*.
- Nanda et al. (2023), *Progress Measures for Grokking via Mechanistic
  Interpretability*.

## License

MIT -- see `LICENSE`.
