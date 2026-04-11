"""A tiny 1-layer transformer, written from scratch so it can be taken apart.

Deliberately minimal and, crucially, **no LayerNorm** -- that keeps the residual
stream linear in the embeddings, which is what makes the Fourier structure fall
out cleanly in analysis.py. Every intermediate activation can be captured with
run_with_cache(), which is all the interpretability work needs.

Shapes use single-letter einsum indices throughout:
    b = batch, p/q/k = position, m = d_model, h = head, d = d_head, o = d_vocab_out
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d_model, d_head = cfg.d_model, cfg.d_head
        assert cfg.n_heads * d_head == d_model, "n_heads * d_head must equal d_model"

        # token + learned positional embeddings
        self.W_E = nn.Parameter(torch.empty(cfg.d_vocab, d_model))
        self.W_pos = nn.Parameter(torch.empty(cfg.n_ctx, d_model))

        # attention, one weight per head stacked along dim 0
        self.W_Q = nn.Parameter(torch.empty(cfg.n_heads, d_model, d_head))
        self.W_K = nn.Parameter(torch.empty(cfg.n_heads, d_model, d_head))
        self.W_V = nn.Parameter(torch.empty(cfg.n_heads, d_model, d_head))
        self.W_O = nn.Parameter(torch.empty(cfg.n_heads, d_head, d_model))

        # mlp
        self.W_in = nn.Parameter(torch.empty(d_model, cfg.d_mlp))
        self.b_in = nn.Parameter(torch.zeros(cfg.d_mlp))
        self.W_out = nn.Parameter(torch.empty(cfg.d_mlp, d_model))
        self.b_out = nn.Parameter(torch.zeros(d_model))

        # unembed -> only the p number tokens, never '='
        self.W_U = nn.Parameter(torch.empty(d_model, cfg.d_vocab_out))

        self._reset_parameters()

    def _reset_parameters(self):
        std = 1.0 / (self.cfg.d_model ** 0.5)
        for name, param in self.named_parameters():
            if param.dim() >= 2:
                nn.init.normal_(param, mean=0.0, std=std)

    @staticmethod
    def _cache(store, name, tensor):
        if store is not None:
            store[name] = tensor.detach()

    def forward(self, tokens: torch.Tensor, cache=None) -> torch.Tensor:
        """tokens: (batch, n_ctx) longs. Returns logits (batch, n_ctx, d_vocab_out).

        The answer lives at the final position; callers use logits[:, -1, :].
        """
        cfg = self.cfg
        n_ctx = tokens.shape[1]

        embed = self.W_E[tokens]                     # (b, p, m)
        pos = self.W_pos[:n_ctx][None]               # (1, p, m)
        resid = embed + pos
        self._cache(cache, "embed", embed)
        self._cache(cache, "resid_pre", resid)

        q = torch.einsum("bpm,hmd->bphd", resid, self.W_Q)
        k = torch.einsum("bpm,hmd->bphd", resid, self.W_K)
        v = torch.einsum("bpm,hmd->bphd", resid, self.W_V)

        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / (cfg.d_head ** 0.5)
        causal = torch.triu(
            torch.ones(n_ctx, n_ctx, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        pattern = scores.softmax(dim=-1)             # (b, h, q, k)
        self._cache(cache, "attn_scores", scores)
        self._cache(cache, "attn_pattern", pattern)

        z = torch.einsum("bhqk,bkhd->bqhd", pattern, v)
        attn_out = torch.einsum("bqhd,hdm->bqm", z, self.W_O)
        self._cache(cache, "z", z)
        resid_mid = resid + attn_out
        self._cache(cache, "resid_mid", resid_mid)

        pre = torch.einsum("bpm,mn->bpn", resid_mid, self.W_in) + self.b_in
        post = F.relu(pre)
        self._cache(cache, "mlp_pre", pre)
        self._cache(cache, "mlp_post", post)
        mlp_out = torch.einsum("bpn,nm->bpm", post, self.W_out) + self.b_out
        resid_post = resid_mid + mlp_out
        self._cache(cache, "resid_post", resid_post)

        logits = torch.einsum("bpm,mo->bpo", resid_post, self.W_U)
        self._cache(cache, "logits", logits)
        return logits

    def run_with_cache(self, tokens: torch.Tensor):
        """Forward pass that also returns a dict of every intermediate activation."""
        store: dict = {}
        logits = self.forward(tokens, cache=store)
        return logits, store
