"""Train input rows with AdamW and decoder matrices with Muon under a live cache policy."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from statistics import median
from time import perf_counter
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from token_reuse.cache import Array

from .model import Body, Geometry, forward_cached, sync
from .row_cache import WeightRowCache

SEED = 42
LR, EPS, WEIGHT_DECAY = 0.0003, 1e-8, 0.01
BETAS = (0.9, 0.999)
Result = dict[str, Any]


class Policy(Protocol):
    """Consume one currently visible batch and return the post-update residents."""

    def step(self, ids: Array, counts: Array) -> Array: ...


class DecoderLayers(nn.Module):
    """Independently initialized pre-LN layers with shared causal attention arguments."""

    def __init__(self, g: Geometry, depth: int) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("Expected a positive number of layers")
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                g.width,
                g.heads,
                dim_feedforward=4 * g.width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        )

    def forward(self, x: Tensor, src_mask: Tensor, is_causal: bool) -> Tensor:
        """Apply all layers in sequence."""
        for layer in self.layers:
            x = layer(x, src_mask=src_mask, is_causal=is_causal)
        return x


def decoder(g: Geometry, depth: int, device: torch.device) -> tuple[Body, torch.optim.Muon, torch.optim.AdamW]:
    """Use Muon for internal attention/FFN matrices and AdamW for other body parameters."""
    body = Body(g)
    body.add_module("block", DecoderLayers(g, depth))
    body = body.to(device)
    matrices = [p for p in body.block.parameters() if p.ndim == 2]
    matrix_ids = {id(p) for p in matrices}
    rest = [p for p in body.parameters() if id(p) not in matrix_ids]
    if len(matrices) != 4 * depth:
        raise ValueError("Expected QKV, attention projection and two FFN matrices per layer")
    muon = torch.optim.Muon(matrices, lr=0.02, weight_decay=WEIGHT_DECAY, momentum=0.95, ns_steps=5)
    adam = torch.optim.AdamW(rest, lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY, fused=True)
    return body, muon, adam


def tensor_digest(tensors: Iterable[Tensor]) -> str:
    """Fingerprint ordered raw FP32 values outside the timed training interval."""
    digest = hashlib.sha256()
    for p in tensors:
        digest.update(memoryview(p.detach().to("cpu").contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def train(
    policy: Policy,
    tokens: Array,
    evaluation: Array,
    *,
    g: Geometry,
    depth: int,
    k: int,
    warm: int,
    device: torch.device,
) -> Result:
    """Run full training steps including ID extraction, policy inference, transfers and update."""
    if not 0 < warm < len(tokens):
        raise ValueError("Invalid warm-up")
    torch.manual_seed(SEED)
    initial = torch.randn((g.vocab, g.width), generator=torch.Generator().manual_seed(SEED + 1))
    body, muon, adam = decoder(g, depth, device)
    cache = WeightRowCache(
        initial,
        k,
        offload_weights=True,
        device=device,
        lr=LR,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
    )
    del initial
    train_nll: list[float] = []
    wall_ms: list[float] = []
    policy_ms: list[float] = []
    bytes_before: dict[str, int] = {}
    warm_allocated = warm_reserved = 0
    for i, row in enumerate(tokens):
        sync(device)
        if i == warm:
            if len(cache.resident_ids) != k:
                raise AssertionError("The cache must be saturated before the timed measurements")
            bytes_before = dict(cache.traffic)
            if device.type == "cuda":
                warm_allocated = torch.cuda.max_memory_allocated()
                warm_reserved = torch.cuda.max_memory_reserved()
                torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        muon.zero_grad(set_to_none=True)
        adam.zero_grad(set_to_none=True)
        ids, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        tick = perf_counter()
        keep = policy.step(ids, counts)
        policy_elapsed = perf_counter() - tick
        indices = torch.from_numpy(inverse.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(row.astype(np.int64, copy=False)).to(device)
        leaf = cache.lookup(ids)
        loss = body(leaf, indices, targets)
        loss.backward()
        if leaf.grad is None:
            raise AssertionError("Missing embedding gradient")
        muon.step()
        adam.step()
        cache.update(leaf.grad, keep)
        sync(device)
        elapsed = perf_counter() - start
        train_nll.append(float(loss.detach().item()))
        if i >= warm:
            wall_ms.append(elapsed * 1000)
            policy_ms.append(policy_elapsed * 1000)
        del loss, leaf, indices, targets
    allocated = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    reserved = torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
    moved = {key: int(value - bytes_before[key]) for key, value in cache.traffic.items()}
    requests = sum(np.unique(row).size for row in tokens[warm:])
    cold = len(np.unique(tokens)) - len(np.unique(tokens[:warm]))
    misses = cold + moved["moment_h2d"] // (8 * g.width)
    if cache.offload_weights and misses * 4 * g.width != moved["weight_h2d"]:
        raise AssertionError("Request counters and weight copy payload disagree")
    momenta = [muon.state[p]["momentum_buffer"] for p in muon.param_groups[0]["params"]]
    if any(p.device != device or p.dtype != torch.float32 or p.numel() == 0 for p in momenta):
        raise AssertionError("Muon momentum must be FP32 on the device")
    body.eval()
    with torch.no_grad():
        nll = [float(forward_cached(body, cache, row, device, False)[0].item()) for row in evaluation]
        all_ids = np.union1d(tokens, evaluation)

        def input_tensors() -> Iterable[Tensor]:
            for i in range(0, len(all_ids), 256):
                weight, state = cache.peek_state(all_ids[i : i + 256])
                yield weight
                yield state

        fingerprint = {
            "input_weights_and_moments": tensor_digest(input_tensors()),
            "body_weights": tensor_digest(body.parameters()),
            "muon_momentum": tensor_digest(momenta),
            "adam_moments": tensor_digest(
                v
                for p in adam.param_groups[0]["params"]
                for v in (adam.state[p]["exp_avg"], adam.state[p]["exp_avg_sq"])
            ),
        }
    if not np.isfinite(train_nll + nll).all():
        raise FloatingPointError("Nonfinite training or future NLL")
    return {
        "train_nll": train_nll,
        "eval_nll": nll,
        "mean_eval_nll": float(np.mean(nll)),
        "measured_steps": len(wall_ms),
        "step_ms": wall_ms,
        "median_step_ms": median(wall_ms),
        "policy_ms": policy_ms,
        "mean_policy_ms": float(np.mean(policy_ms)),
        "measured_bytes": moved,
        "requests": int(requests),
        "misses": int(misses),
        "hits": int(requests - misses),
        "cold": cold,
        "all_runtime_bytes": dict(cache.traffic),
        "cache_storage_bytes": cache.storage_bytes(),
        "initial_weight_upload_bytes": cache.initial_weight_upload_bytes,
        "peak_after_warm_allocated": allocated,
        "peak_after_warm_reserved": reserved,
        "training_peak_allocated": max(warm_allocated, allocated),
        "training_peak_reserved": max(warm_reserved, reserved),
        "input_parameters": g.width * g.vocab,
        "body_parameters": sum(p.numel() for p in body.parameters()),
        "muon_parameters": sum(p.numel() for p in momenta),
        "muon_fp32_buffers": len(momenta),
        "state_sha256": fingerprint,
        "verified_input_rows": len(all_ids),
    }
