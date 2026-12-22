"""Decoder-only transformer over column tokens (design section 7).

Each input position is the sum of four learned embeddings: the token, its
three feature channels (voice, beat, sub; design 4.8) and its absolute
position. The blocks are pre-norm (LayerNorm, causal self-attention,
LayerNorm, GELU MLP) and the output head shares its matrix with the token
embedding.

Notes
-----
* Sequences are padded on the right and attention is causal, so a real token
  never attends to padding and no padding mask is needed. The loss ignores
  ``PAD`` targets.
* Dropout is applied to the summed embeddings and to the output of every
  attention and MLP sub-layer. Attention weights are not dropped: on the
  non-fused attention path that would keep two more ``[B, heads, T, T]``
  tensors per layer for the backward pass, which is what limits the batch
  size on an 11 GB card.
* Only long-standing PyTorch APIs are used (the newest is
  ``scaled_dot_product_attention`` from 2.0), everything is FP32 and nothing
  is device specific.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0  # design 4.2; kept here so that this module does not need cpoint.tokens


@dataclass
class ModelConfig:
    vocab_size: int = 207
    feature_sizes: Tuple[int, ...] = (9, 25, 49)
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_len: int = 1024

    def __post_init__(self) -> None:
        self.feature_sizes = tuple(int(n) for n in self.feature_sizes)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout={self.dropout} must be in [0, 1)")
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_len"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feature_sizes"] = list(self.feature_sizes)
        return d


class KVCache:
    """Keys and values of the positions seen so far, one pair per layer.

    Create it with ``CpointModel.new_cache()`` and pass it to ``forward``
    together with the new tokens only; it is extended in place.
    """

    def __init__(self, n_layers: int) -> None:
        self.layers: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * n_layers

    @property
    def length(self) -> int:
        first = self.layers[0]
        return 0 if first is None else int(first[0].size(2))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor, cache: Optional[KVCache] = None, layer: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)  # [B, H, T, C/H]
        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            past = cache.layers[layer]
            if past is not None:
                k = torch.cat([past[0], k], dim=2)
                v = torch.cat([past[1], v], dim=2)
            cache.layers[layer] = (k, v)
            n_past = k.size(2) - T
            if n_past == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif T == 1:
                # a single new position sees every cached position and itself.
                # (is_causal=True would be wrong here: its mask assumes that
                # query i is position i.)
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                # new position i (absolute n_past + i) sees columns 0 .. n_past + i
                mask = torch.ones(T, n_past + T, dtype=torch.bool, device=x.device).tril(diagonal=n_past)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.act = nn.GELU()
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cache: Optional[KVCache] = None, layer: int = 0) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), cache, layer))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class CpointModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.feat_emb = nn.ModuleList([nn.Embedding(n, cfg.d_model) for n in cfg.feature_sizes])
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        # There is no separate output layer: the head is tok_emb.weight (see forward).
        self._init_weights()

    def _init_weights(self) -> None:
        """GPT-2 style: N(0, 0.02) weights, zero biases, and the last linear
        layer of every residual branch scaled down by sqrt(2 * n_layers)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layers)

    def forward(self, tokens: torch.Tensor, feats: torch.Tensor, cache: Optional[KVCache] = None) -> torch.Tensor:
        """tokens ``[B, T]`` and feats ``[B, T, 3]`` (int64) -> logits ``[B, T, vocab]``.

        With ``cache`` (generation only, model in eval mode), ``tokens`` and
        ``feats`` hold just the positions that follow the cached ones, and the
        logits returned are for those positions.
        """
        if tokens.dim() != 2:
            raise ValueError(f"tokens must be [B, T], got {tuple(tokens.shape)}")
        B, T = tokens.shape
        n_feat = len(self.cfg.feature_sizes)
        if feats.shape != (B, T, n_feat):
            raise ValueError(f"feats must be [{B}, {T}, {n_feat}], got {tuple(feats.shape)}")
        start = 0
        if cache is not None:
            if self.training:
                raise RuntimeError("the key-value cache is for generation only; call model.eval() first")
            start = cache.length
        if start + T > self.cfg.max_len:
            raise ValueError(f"sequence of {start + T} positions exceeds max_len={self.cfg.max_len}")

        pos = torch.arange(start, start + T, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        for channel, emb in enumerate(self.feat_emb):
            x = x + emb(feats[:, :, channel])
        x = self.drop(x)
        for layer, block in enumerate(self.blocks):
            x = block(x, cache, layer)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    @staticmethod
    def loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        return loss(logits, targets, reduction)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy in nats over the targets that are not ``PAD``.

    ``"mean"`` is the average per real token (0 if there is none) and
    ``"sum"`` the total, so that averages can be pooled over batches.
    """
    total = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD, reduction="sum"
    )
    if reduction == "sum":
        return total
    if reduction == "mean":
        return total / (targets != PAD).sum().clamp(min=1)
    raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
