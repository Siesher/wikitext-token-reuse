"""Offload untied FP32 input weights alongside an exact sparse-row cache for AdamW moments."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

Ids = NDArray[np.int64]
IndexInput: TypeAlias = Sequence[int] | NDArray[Any] | Tensor


class WeightRowCache:
    """Use identical sparse moment storage with dense-device or host-backed input weights.

    The fixed AdamW schedule advances once per update(). Gradients for all unrequested
    input rows are exactly zero. Their implicit dense steps are replayed before a row
    is needed again, including decoupled decay of never-before-requested rows. lookup()
    returns independent gradient-enabled weights so the full table never has a dense
    gradient. The caller controls post-update placement through keep_ids.
    """

    def __init__(
        self,
        initial: Tensor,
        capacity: int,
        *,
        offload_weights: bool,
        device: str | torch.device = "cpu",
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if initial.device.type != "cpu" or initial.dtype != torch.float32 or initial.ndim != 2:
            raise ValueError("Initial weights must be a two-dimensional FP32 CPU tensor")
        self.vocab, self.width = map(int, initial.shape)
        if not 1 <= capacity <= self.vocab or self.width < 1:
            raise ValueError("Expected positive width and capacity within the vocabulary")
        if not all(torch.isfinite(block).all().item() for block in initial.split(1024)):
            raise ValueError("Initial weights must be finite")
        if not all(math.isfinite(v) for v in (*betas, lr, eps, weight_decay)):
            raise ValueError("All AdamW coefficients must be finite")
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas) or lr <= 0 or eps <= 0 or weight_decay < 0:
            raise ValueError("Invalid AdamW coefficients")
        self.capacity = capacity
        self.offload_weights = offload_weights
        self.device = torch.empty(0, device=device).device
        self._options = {
            "lr": lr,
            "beta1": betas[0],
            "beta2": betas[1],
            "eps": eps,
            "weight_decay": weight_decay,
            "maximize": False,
            "amsgrad": False,
        }
        backing_device = torch.device("cpu") if offload_weights else self.device
        self._weight = initial.detach().to(device=backing_device, copy=True, memory_format=torch.contiguous_format)
        self._live_weights = torch.empty(
            (capacity if offload_weights else 0, self.width), device=self.device, dtype=torch.float32
        )
        self._live_moments = torch.empty((2, capacity, self.width), device=self.device, dtype=torch.float32)
        self._host_moments = torch.empty((2, self.vocab, self.width), dtype=torch.float32, device="cpu")
        self._last = np.zeros(self.vocab, dtype=np.int64)
        self._slot_for = np.full(self.vocab, -1, dtype=np.int64)
        self._token_at = np.full(self.capacity, -1, dtype=np.int64)
        self._pending: tuple[Ids, Tensor, Tensor] | None = None
        self.step = 0
        self.traffic = {"weight_h2d": 0, "weight_d2h": 0, "moment_h2d": 0, "moment_d2h": 0}
        self.initial_weight_upload_bytes = 0 if offload_weights else initial.numel() * initial.element_size()

    @property
    def resident_ids(self) -> Ids:
        """Get a copy of the resident IDs in physical slot order."""
        return self._token_at[self._token_at >= 0]

    def storage_bytes(self) -> dict[str, int]:
        """Count persistent logical placement; caller-owned initial and working tensors are excluded."""
        row = self.width * 4
        return {
            "device_weight": (self.capacity if self.offload_weights else self.vocab) * row,
            "device_moments": 2 * self.capacity * row,
            "host_weight": self.vocab * row if self.offload_weights else 0,
            "host_moments": 2 * self.vocab * row,
            "host_index": self._last.nbytes + self._slot_for.nbytes + self._token_at.nbytes,
        }

    def _ids(self, values: IndexInput) -> Ids:
        if isinstance(values, Tensor):
            if values.device.type != "cpu":
                raise ValueError("ID arrays must reside on the host")
            values = values.detach().numpy()
        array: NDArray[Any] = np.asarray(values)
        if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
            raise ValueError("Token IDs must be a one-dimensional integer vector")
        ids: Ids = array.astype(np.int64, copy=False)
        if len(ids) and (np.any(ids < 0) or np.any(ids >= self.vocab) or len(np.unique(ids)) != len(ids)):
            raise ValueError("Token IDs must be distinct and inside the vocabulary")
        return ids

    def _dev(self, ids: Ids) -> Tensor:
        return torch.from_numpy(ids).to(self.device)

    def _adam(self, w: Tensor, moments: Tensor, grad: Tensor, step: int) -> None:
        # Same native, fused dense step for active gradients and all deferred zero gradients.
        torch.ops.aten._fused_adamw_.default(
            [w], [grad], [moments[0]], [moments[1]], [], [w.new_tensor(float(step))], **self._options
        )

    def _read(self, requested: Ids, count: bool) -> tuple[Tensor, Tensor]:
        past = self._last[requested]
        order = np.argsort(past, kind="stable")
        ids, past = requested[order], past[order]
        slots = self._slot_for[ids]
        hot = np.flatnonzero(slots >= 0)
        cold = np.flatnonzero(slots < 0)
        reload = np.flatnonzero((slots < 0) & (past > 0))
        if self.offload_weights:
            w = self._live_weights.new_empty((len(ids), self.width))
            if len(hot):
                w.index_copy_(0, self._dev(hot), self._live_weights.index_select(0, self._dev(slots[hot])))
            if len(cold):
                value = self._weight.index_select(0, torch.from_numpy(ids[cold])).to(self.device)
                w.index_copy_(0, self._dev(cold), value)
            if count:
                self.traffic["weight_h2d"] += len(cold) * self.width * 4
        else:
            w = self._weight.index_select(0, self._dev(ids))
        m = w.new_zeros((2, len(ids), self.width))
        if len(hot):
            m.index_copy_(1, self._dev(hot), self._live_moments.index_select(1, self._dev(slots[hot])))
        if len(reload):
            data = self._host_moments.index_select(1, torch.from_numpy(ids[reload])).to(self.device)
            m.index_copy_(1, self._dev(reload), data)
            if count:
                self.traffic["moment_h2d"] += len(reload) * self.width * 8

        if len(ids) and past[0] < self.step:
            zero = torch.zeros_like(w)
            for step in range(int(past[0]) + 1, self.step + 1):
                n = int(np.searchsorted(past, step, side="left"))
                self._adam(w[:n], m[:, :n], zero[:n], step)
        if not np.all(order == np.arange(len(ids))):
            inverse = self._dev(np.argsort(order))
            w, m = w.index_select(0, inverse), m.index_select(1, inverse)
        return w, m

    @torch.no_grad()
    def lookup(self, ids: IndexInput) -> Tensor:
        """Prepare FP32 training rows in request order and remember their pending AdamW states."""
        if self._pending is not None:
            raise RuntimeError("The preceding lookup still needs an update")
        requested = self._ids(ids).copy()
        weight, moments = self._read(requested, count=True)
        leaf = weight.requires_grad_(True)
        self._pending = requested, leaf, moments
        return leaf

    @torch.no_grad()
    def peek_state(self, ids: IndexInput) -> tuple[Tensor, Tensor]:
        """Read logical rows at the latest committed step without adjusting placement or accounting."""
        return self._read(self._ids(ids), count=False)

    @torch.no_grad()
    def peek(self, ids: IndexInput) -> Tensor:
        """Read logically current weights in request order without updating training state or traffic."""
        return self.peek_state(ids)[0]

    def _writeback(self, tokens: Ids, pos: Ids, w: Tensor, m: Tensor) -> None:
        if not len(tokens):
            return
        idx = self._dev(pos)
        host_ids = torch.from_numpy(tokens)
        self._host_moments.index_copy_(1, host_ids, m.index_select(1, idx).cpu())
        self.traffic["moment_d2h"] += len(tokens) * self.width * 8
        if self.offload_weights:
            self._weight.index_copy_(0, host_ids, w.index_select(0, idx).cpu())
            self.traffic["weight_d2h"] += len(tokens) * self.width * 4

    @torch.no_grad()
    def update(self, grad: Tensor, keep_ids: IndexInput) -> None:
        """Commit the gradient, write dirty evictions to RAM and retain the supplied causal selection."""
        if self._pending is None:
            raise RuntimeError("An update requires a preceding lookup")
        ids, w, m = self._pending
        keep = self._ids(keep_ids)
        if len(keep) > self.capacity or np.any((self._slot_for[keep] < 0) & ~np.isin(keep, ids)):
            raise ValueError("Retention must select at most capacity rows from the current candidate pool")
        if (
            not isinstance(grad, Tensor)
            or grad.shape != w.shape
            or grad.dtype != torch.float32
            or grad.device != self.device
        ):
            raise ValueError("Expected an aligned FP32 gradient on the cache device")
        if not torch.isfinite(grad).all().item():
            raise ValueError("Nonfinite embedding gradient")
        if len(ids):
            self._adam(w, m, grad.detach().contiguous(), self.step + 1)
            if not self.offload_weights:
                self._weight.index_copy_(0, self._dev(ids), w)
        # Keep untouched survivors in their physical slots. Only dirty evictions travel to the host.
        evict_slots = np.flatnonzero((self._token_at >= 0) & ~np.isin(self._token_at, keep))
        evict_ids = self._token_at[evict_slots]
        stale = ~np.isin(evict_ids, ids)
        self._writeback(evict_ids[stale], evict_slots[stale], self._live_weights, self._live_moments)
        self._token_at[evict_slots] = -1
        self._slot_for[evict_ids] = -1
        survive = np.isin(ids, keep)
        bypass = np.flatnonzero(~survive)
        self._writeback(ids[bypass], bypass, w, m)
        newly_kept = keep[self._slot_for[keep] < 0]
        available = np.flatnonzero(self._token_at < 0)[: len(newly_kept)]
        self._slot_for[newly_kept] = available
        self._token_at[available] = newly_kept
        pos = np.flatnonzero(survive)
        if len(pos):
            dst, src = self._dev(self._slot_for[ids[pos]]), self._dev(pos)
            self._live_moments.index_copy_(1, dst, m.index_select(1, src))
            if self.offload_weights:
                self._live_weights.index_copy_(0, dst, w.index_select(0, src))
        self._last[ids] = self.step + 1
        self.step += 1
        self._pending = None
