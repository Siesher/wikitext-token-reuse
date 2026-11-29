"""One-layer Transformer Encoder for six token statistics and a 100-batch count history."""

from __future__ import annotations

import logging
import math
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

Array = NDArray[Any]
LOG = logging.getLogger(__name__)
WIDTH, HEADS, PATCH_SIZE = 32, 4, 10
HISTORY = 100
LEARNING_RATE = 0.003
WARMUP = 100


def fit_scaler(x: Array) -> tuple[Array, Array]:
    """Compute observed log-feature means and scales using only the training partition."""
    if x.ndim != 2 or x.shape[1] != 6 or not len(x):
        raise ValueError("Expected nonempty six-column training features")
    observed = np.zeros(6, dtype=np.int64)
    sums, squares = np.zeros(6), np.zeros(6)
    for start in range(0, len(x), 65_536):
        values = np.asarray(x[start : start + 65_536], dtype=np.float64)
        if np.isinf(values).any() or (values < 0).any() or np.isnan(values[:, :4]).any():
            raise ValueError("Expected nonnegative counts and gaps; only gaps can be missing")
        observed += (~np.isnan(values)).sum(axis=0)
        values = np.log1p(np.nan_to_num(values))
        sums += values.sum(axis=0)
        squares += np.square(values).sum(axis=0)
    mean = sums / np.maximum(1, observed)
    scale = np.sqrt(np.maximum(0, squares / np.maximum(1, observed) - mean**2))
    return mean.astype(np.float32), np.where(scale > 1e-6, scale, 1).astype(np.float32)


class HistoryEncoder(nn.Module):
    """Attend to ten ordered count patches with a query derived from current token statistics."""

    mean: Tensor
    scale: Tensor

    def __init__(self, mean: Array, scale: Array) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.tab = nn.Sequential(nn.Linear(8, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.patch = nn.Linear(PATCH_SIZE, WIDTH)
        self.position = nn.Parameter(torch.empty(1, 1 + HISTORY // PATCH_SIZE, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.norm_attention = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.projection = nn.Linear(WIDTH, WIDTH)
        self.norm_ffn = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.classifier = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))

    def forward(self, x: Tensor, history: Tensor) -> Tensor:
        """Return one recurrence logit per row, preserving the chronological order within each patch."""
        missing = x.isnan()
        normalized = (x.nan_to_num().log1p() - self.mean) / self.scale
        tab = torch.cat([normalized.masked_fill(missing, 0), missing[:, 4:].float()], dim=1)
        history_tokens = self.patch(history.float().log1p().reshape(-1, HISTORY // PATCH_SIZE, PATCH_SIZE))
        tokens = torch.cat([self.tab(tab).unsqueeze(1), history_tokens], dim=1) + self.position
        heads = self.qkv(self.norm_attention(tokens)).reshape(len(x), -1, 3, HEADS, WIDTH // HEADS)
        q, k, v = heads.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(tokens.shape)
        tokens = tokens + self.projection(attended)
        query = tokens[:, 0]
        return self.classifier(query + self.ffn(self.norm_ffn(query))).squeeze(-1)


def fit_encoder(
    train_x: Array, train_h: Array, train_y: Array, *, device: str, seed: int, epochs: int, batch_size: int
) -> tuple[HistoryEncoder, dict[str, Any]]:
    """Fit fixed epochs on all training rows using an AdamW warmup and cosine schedule."""
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"} or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable training device: {device}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Expected positive epochs and optimizer batch size")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    mean, scale = fit_scaler(train_x)
    model = HistoryEncoder(mean, scale).to(target)
    x = torch.from_numpy(train_x).to(target, dtype=torch.float32)
    h = torch.from_numpy(train_h).to(target, dtype=torch.int16)
    y = torch.from_numpy(train_y).to(target, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01, fused=(target.type == "cuda"))
    steps = epochs * math.ceil(len(y) / batch_size)
    generator = torch.Generator(device=target).manual_seed(seed)
    use_bf16 = target.type == "cuda" and torch.cuda.is_bf16_supported()
    losses: list[float] = []
    step = 0
    for epoch in range(epochs):
        start = perf_counter()
        total = torch.zeros((), device=target)
        order = torch.randperm(len(y), device=target, generator=generator)
        for idx in order.split(batch_size):
            step += 1
            phase = max(0, step - WARMUP) / max(1, steps - WARMUP)
            factor = step / WARMUP if step < WARMUP else 0.1 + 0.45 * (1 + math.cos(math.pi * phase))
            opt.param_groups[0]["lr"] = LEARNING_RATE * factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast(target.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x[idx], h[idx])
                loss = F.binary_cross_entropy_with_logits(logits.float(), y[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        losses.append(float(total.item() / len(y)))
        if not math.isfinite(losses[-1]):
            raise FloatingPointError("Training produced a nonfinite loss")
        LOG.info("Epoch %d/%d BCE %.6f, %.1f s", epoch + 1, epochs, losses[-1], perf_counter() - start)
    return model.eval(), {
        "epochs": epochs,
        "optimizer_batch_size": batch_size,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "peak_learning_rate": LEARNING_RATE,
        "warmup_steps": WARMUP,
        "width": WIDTH,
        "heads": HEADS,
        "history_patch_size": PATCH_SIZE,
        "encoder_layers": 1,
        "optimizer_steps": step,
        "epoch_train_bce": losses,
        "train_precision": "bf16 autocast" if use_bf16 else "float32",
        "inference_precision": "float32",
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
    }


@torch.inference_mode()
def predict_encoder(model: HistoryEncoder, x: Array, history: Array) -> Array:
    """Score one real corpus batch, returning host probabilities after device synchronization."""
    target = model.mean.device
    values = model(torch.from_numpy(x).to(target, dtype=torch.float32), torch.from_numpy(history).to(target))
    return values.sigmoid().cpu().numpy()
