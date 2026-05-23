# NOTES -- reproduction log

Running log of everything the papers left underspecified and how I pinned it
down. Newest entries at the bottom. The point of this project is as much this log
as the code: the honest account of the gaps closed is the deliverable.

Primary reference: Nanda et al., *Progress Measures for Grokking via Mechanistic
Interpretability* (2023). Phenomenon: Power et al. (2022). I'm implementing from
the papers' descriptions, not from the released code, and only checking their
code when genuinely stuck (noted below when I do).

## 2026-04-04 -- setup and open questions

Task fixed: (a + b) mod p, p = 113, full dataset is all p*p = 12769 ordered pairs.
Sequence is [a, b, =], predict at the final position. Vocab is p number tokens
plus one '=' token (114 total); output is only over the p number tokens.

Things the papers don't fully pin down that I'll have to settle myself:

- **Weight-decay value.** The papers make clear weight decay is essential but the
  exact magnitude isn't stated cleanly. Starting at 1.0 (Nanda's ballpark); needs
  a sweep to find where grokking actually kicks in.
- **Train fraction.** "About 30%" is the number that floats around. Too small and
  it never groks, too large and there's no plateau to speak of. Will confirm.
- **LayerNorm.** Nanda drops it for interpretability. Deciding whether to include
  it at all (leaning no).
- **Init scheme.** Not specified; using a simple normal init scaled by 1/sqrt(d).

Plan: get data + model + training loop up first (memorisation), then sit through
the plateau, then the ablations, then the Fourier analysis.

## 2026-04-10 -- train/test split

Went with a fixed 30% train split, seeded, and an explicit assert that the train
and test index sets don't overlap. Easy to get this wrong and then val accuracy
is measuring nothing. The split has to be *fixed* -- reshuffling it between runs
would leak information across the plateau.

Chance-level val accuracy is 1/p ~= 0.9%, which is the number to expect during the
plateau. Anything hovering there means "not generalising yet", not "broken".

## 2026-04-12 -- no LayerNorm

Building the model without LayerNorm. For just *observing* grokking it wouldn't
matter much, but the whole second half of this project is reading the Fourier
structure out of the weights, and LayerNorm's per-token rescaling muddies that --
the residual stream stops being a clean linear function of the embeddings. Leaving
it out from the start so I don't have to retrain later for the analysis.

Model is 1 layer: attention (4 heads, d_head 32, d_model 128) + MLP (d_mlp 512,
ReLU). Roughly a quarter of a million parameters. Forward pass caches every
intermediate via run_with_cache() so the analysis can reach in later.

## 2026-04-19 -- AdamW, not Adam + L2

Caught a real mistake. The first version of the training loop used
`torch.optim.Adam(..., weight_decay=1.0)`. That's L2 regularisation folded into
the gradient, which is *not* the same as decoupled weight decay. For grokking the
decoupling is load-bearing -- the point is that weight decay pulls the parameters
toward a low-norm solution independently of the loss gradient. Switched to
`torch.optim.AdamW`, which is what the paper's setup actually means by "weight
decay".

Flagging this as the kind of gap the paper glosses: it says "weight decay" and
leaves you to know that Adam-with-L2 and AdamW behave differently here. The
weight-decay ablation (wd = 1.0 vs 0.0) should make the effect visible; that's
next.

## 2026-04-26 -- what the ablations are for

Set up two sweeps so the claims in the writeup are things I can point at rather
than assert:

- **weight decay 1.0 vs 0.0** (everything else identical). The expectation from
  the papers is grokking with decay and pure memorisation without it. This is the
  single cheapest, highest-signal experiment, so it runs first.
- **train fraction 20 / 30 / 50%.** Power et al.'s finding is that more data makes
  grokking happen sooner. The sweep is here to check that on this setup and to
  find the low end where it stops generalising at all.

Deliberately *not* writing down numbers I haven't measured yet -- the sweeps
produce the CSVs, `plotting.plot_ablation` turns them into the side-by-side
figure, and the conclusions go in the README once they're actually in front of me.
Weight decay is set to 1.0 as the default; the sweep is what confirms the
threshold rather than me guessing it.

## 2026-05-15 -- the DFT axis was wrong

The first cut of the embedding analysis just did `torch.fft.fft(W_E, dim=0)` over
the whole embedding matrix and took the magnitude. Two problems, both the kind of
thing Section 8 of my own notes warned about:

1. It transformed all 114 rows, '=' token included. The periodicity is over the
   *numbers* 0..p-1, so the transform length has to be p = 113, not 114. Including
   the '=' row gives a length-114 DFT whose bins don't line up with the actual
   frequencies at all.
2. No normalisation, so the "spectrum" wasn't in a basis I could interpret
   cleanly.

Rewrote it to project the p number-token rows onto an explicit orthonormal
Fourier basis {1, cos(wx), sin(wx)} with w = 2*pi*k/p, and fold each frequency's
cos/sin parts into one magnitude. Added test_fourier.py, which plants a pure
cosine at a known frequency and asserts the spectrum spikes exactly there -- that
test is what caught the off-by-one in the first place. This is the fiddly step and
it's worth the guard.

## 2026-05-16 -- ran it end to end, and it groks

Full run on the default config (p=113, 30% train, wd=1.0, lr=1e-3, AdamW, full
batch), 40k steps, ~20 min on an Apple GPU (mps). It reproduces the phenomenon
cleanly:

- train accuracy hits 100% by ~step 200 -- memorisation is almost immediate;
- validation accuracy then sits near chance (~1%) through a plateau, with the
  validation *loss* actually climbing (to ~24 nats) while it overfits;
- around step 3-5k it snaps up: val crosses 50% near step 4.1k, 95% at step 4,800,
  and 100% by ~step 6k -- long after the train loss flatlined. Val loss collapses
  to ~0 at the same point.

Analysis on the grokked checkpoint:

- the embedding is sparse in the Fourier basis; the energy lands on a handful of
  frequencies (this seed: k = 1, 8, 16, 21, 22, 42);
- the logit for a candidate answer c, bucketed by (a + b - c) mod p, peaks at 0 --
  the model really is reading off cos(w(a + b - c)).

Saved the curve and the spectrum (copied into assets/ for the README). One seed so
far; the exact grok step will move with the seed, but the shape is robust.

## 2026-05-23 -- gaps closed, reproducibility checklist

The full run (see the 2026-05-16 entry) reproduced grokking and the sparse Fourier
spectrum, so the writeup is backed by an actual run rather than the papers alone.

Summary of the underspecified bits and where they landed:

- **Weight decay**: has to be decoupled (AdamW), set to 1.0 by default; the wd
  ablation is what demonstrates it's load-bearing rather than me asserting it.
- **Train fraction**: 30% as the default, with the sweep covering 20/30/50%.
- **LayerNorm**: removed entirely, on purpose, for a clean residual stream.
- **Optimiser**: AdamW, betas (0.9, 0.98), lr 1e-3, full-batch.
- **Analysis**: transform over the p number tokens only, orthonormal Fourier
  basis, cos/sin folded per frequency.

Reproducibility:

- every run is fully described by a single `Config`; seeds fixed in `utils.set_seed`.
- full-batch training is deterministic, so a given config reproduces exactly.
- metrics go to `results/<run>_metrics.csv`, checkpoints to `results/<run>/`.
- `make train ablate analyze` regenerates everything; figures land in `plots/`.

Still honest about scope: single seed, single task (modular addition), and the
progress-measures script is an approximation of Nanda's construction rather than a
full reproduction. Called out as such in the README.
