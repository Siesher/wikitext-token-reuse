"""FP32 hierarchical language-model head and Muon blocks from the project's reference runs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from token_reuse.cache import Array

from .row_cache import WeightRowCache

VOCAB = 151936


@dataclass(frozen=True)
class Geometry:
    """Hold all architecture and update parameters shared by every placement arm."""

    vocab: int = VOCAB
    width: int = 896
    context: int = 128
    group: int = 512
    heads: int = 8


class Body(nn.Module):
    """Causal Transformer operating only on active weights supplied by the cache."""

    position_ids: Tensor
    mask: Tensor
    leaves: Tensor

    def __init__(self, g: Geometry) -> None:
        super().__init__()
        self.g = g
        self.position = nn.Embedding(g.context, g.width)
        self.block = nn.TransformerEncoderLayer(
            g.width,
            g.heads,
            dim_feedforward=g.width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(g.width)
        groups = (g.vocab + g.group - 1) // g.group
        self.group_head = nn.Linear(g.width, groups)
        self.leaf_head = nn.Linear(g.width, g.group)
        self.group_scale = nn.Embedding(groups, g.width)
        self.group_bias = nn.Embedding(groups, g.group)
        nn.init.zeros_(self.group_bias.weight)
        nn.init.zeros_(self.group_scale.weight)
        self.register_buffer("position_ids", torch.arange(g.context), persistent=False)
        self.register_buffer("mask", torch.ones(g.context, g.context, dtype=torch.bool).triu(1), persistent=False)
        self.register_buffer("leaves", torch.arange(g.group), persistent=False)

    def forward(self, weights: Tensor, inverse: Tensor, tokens: Tensor) -> Tensor:
        """Calculate a normalized next-token NLL without materializing the full input embedding."""
        g = self.g
        emb = weights.index_select(0, inverse).reshape(-1, g.context, g.width)
        x = emb + self.position(self.position_ids)
        hidden = self.norm(self.block(x, src_mask=self.mask, is_causal=True))[:, :-1].reshape(-1, g.width)
        y = tokens.reshape(-1, g.context)[:, 1:].reshape(-1)
        group_ids, leaf_ids = y // g.group, y % g.group
        logits = self.leaf_head(hidden * (1 + self.group_scale(group_ids))) + self.group_bias(group_ids)
        invalid = group_ids[:, None] * g.group + self.leaves >= g.vocab
        return F.cross_entropy(self.group_head(hidden), group_ids) + F.cross_entropy(
            logits.masked_fill(invalid, -torch.inf), leaf_ids
        )


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward_cached(
    body: Body, cache: WeightRowCache, row: Array, device: torch.device, update: bool
) -> tuple[Tensor, Tensor]:
    """Look up each distinct row exactly once and restore original token order for attention."""
    ids, inverse = np.unique(row, return_inverse=True)
    inverse_gpu = torch.from_numpy(inverse.astype(np.int64, copy=False)).to(device)
    tokens_gpu = torch.from_numpy(row.astype(np.int64, copy=False)).to(device)
    leaf = cache.lookup(ids) if update else cache.peek(ids)
    return body(leaf, inverse_gpu, tokens_gpu), leaf
