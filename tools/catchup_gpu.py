"""Time a real decoder step under four schedules for deferred zero-gradient AdamW updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl
from catboost import CatBoostClassifier
from queue_reference.model import Geometry
from queue_reference.trainer import BETAS, EPS, LR, SEED, WEIGHT_DECAY, decoder, tensor_digest
from tokenizers import Tokenizer
from torch import Tensor

from token_reuse.catchup import SHORT_CONTENTION_BUDGET, Requests, _background, load_requests
from token_reuse.data import PARQUET_SHA, STREAM_SHA, TOKENIZER_SHA, encode_rows, file_sha, read_rows

LOG = logging.getLogger(__name__)
POLICIES = ("none", "queue", "rule", "cat6")
Record = dict[str, Any]


@triton.jit
def _zero_steps(W, M, V, Row, Begin, End, Bias, width: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    job = tl.program_id(0)
    row = tl.load(Row + job)
    start = tl.load(Begin + job)
    stop = tl.load(End + job)
    lane = tl.arange(0, BLOCK)
    idx = row * width + lane
    w = tl.load(W + idx, lane < width, other=0.0)
    # The reference native kernel takes double hyperparameters and stores FP32 after each operation.
    if start == 0:
        for _ in range(stop):
            w = (w.to(tl.float64) * (1.0 - 0.0003 * 0.01)).to(tl.float32)
    else:
        m = tl.load(M + idx, lane < width, other=0.0)
        v = tl.load(V + idx, lane < width, other=0.0)
        for tick in range(start + 1, stop + 1):
            w = (w.to(tl.float64) * (1.0 - 0.0003 * 0.01)).to(tl.float32)
            m = (m.to(tl.float64) * 0.9).to(tl.float32)
            v = (v.to(tl.float64) * 0.999).to(tl.float32)
            step_size = tl.load(Bias + 2 * tick)
            correction = tl.load(Bias + 2 * tick + 1)
            denom = (tl.div_rn(tl.sqrt_rn(v), correction).to(tl.float64) + 1.0e-8).to(tl.float32)
            w -= tl.div_rn(step_size * m, denom)
        tl.store(M + idx, m, lane < width)
        tl.store(V + idx, v, lane < width)
    tl.store(W + idx, w, lane < width)


def correction(steps: int) -> Tensor:
    """Precompute the bias correction for each absolute AdamW step."""
    bias = [(0.0, 0.0)]
    for step in range(1, steps + 1):
        first = np.float32(1.0 - BETAS[0] ** step)
        second = np.float32(np.sqrt(1.0 - BETAS[1] ** step))
        bias.append((float(LR / float(first)), float(second)))
    return torch.tensor(bias, dtype=torch.float32, device="cuda")


def advance(bank: Tensor, jobs: tuple[Tensor, Tensor, Tensor], bias: Tensor) -> None:
    """Run all missing logical updates in registers with one GPU launch."""
    rows, start, stop = jobs
    if rows.numel():
        width = bank.size(2)
        _zero_steps[(len(rows),)](
            bank[0],
            bank[1],
            bank[2],
            rows,
            start,
            stop,
            bias,
            width,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )


def adam(state: Tensor, gradient: Tensor, counter: Tensor) -> None:
    """Use native fused AdamW for the current batch's nonzero gradients."""
    torch.ops.aten._fused_adamw_.default(
        [state[0]],
        [gradient],
        [state[1]],
        [state[2]],
        [],
        [counter],
        lr=LR,
        beta1=BETAS[0],
        beta2=BETAS[1],
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
        maximize=False,
        amsgrad=False,
    )


def validate_recurrence() -> Record:
    """Compare first-touch decay and deferred nonzero moments with dense native AdamW."""
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    shape = (3, 32, 256)
    initial = torch.randn(shape, device="cuda", generator=gen)
    initial[2].abs_()
    initial[1:, :16].zero_()
    initial[1, 16:] *= 0.01
    exact, observed = initial.clone(), initial.clone()
    ids = torch.arange(32, device="cuda", dtype=torch.int32)
    start = torch.where(ids < 16, 0, 1)
    end = torch.full_like(ids, 96)
    grad = torch.zeros_like(initial[0])
    adam(exact[:, :16], grad[:16], torch.tensor(1.0, device="cuda"))
    for step in range(2, 97):
        adam(exact, grad, torch.tensor(float(step), device="cuda"))
    advance(observed, (ids, start, end), correction(96))
    torch.testing.assert_close(observed, exact, atol=1e-6, rtol=2e-6)
    return {
        "max_abs_error_weights_m_v": (observed - exact).abs().amax(dim=(1, 2)).tolist(),
        "native_bitwise_equal": torch.equal(exact, observed),
        "steps": 96,
    }


def corpus(cache: Path) -> np.ndarray:
    """Recover the registered ordered coursework tokens and check all source hashes."""
    source, tokenizer = cache / "train.parquet", cache / "qwen2-tokenizer.json"
    if file_sha(source) != PARQUET_SHA or file_sha(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Unexpected corpus or tokenizer")
    rows, _ = read_rows([source], 100_000)
    tokens, _ = encode_rows(rows, Tokenizer.from_file(str(tokenizer)))
    if hashlib.sha256(memoryview(tokens)).hexdigest() != STREAM_SHA:
        raise ValueError("Unexpected token order")
    return tokens[: len(tokens) // 1024 * 1024].reshape(-1, 1024)


def device_vector(array: np.ndarray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.int32)).cuda()


def jobs(rows: np.ndarray, previous: np.ndarray, end: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    needed = previous < end
    return device_vector(rows[needed]), device_vector(previous[needed]), device_vector(end[needed])


class LivePlanner:
    """Score only the current batch, inspect the next four ID lists and upload work as it is selected."""

    def __init__(self, trace: Requests, x: np.ndarray, model: CatBoostClassifier, policy: str) -> None:
        self.trace, self.x, self.model, self.policy = trace, x, model, policy
        self.last = np.zeros(trace.vocab, dtype=np.int32)
        self.cursor = np.zeros_like(self.last)
        self.signal = np.zeros(trace.vocab)
        self.selected: list[np.ndarray] = []
        self.paid: list[np.ndarray] = []

    def step(
        self,
        batch: int,
        step: int,
        vocabulary: np.ndarray,
    ) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
        span = self.trace.at(batch)
        ids = self.trace.ids[span]
        foreground = jobs(np.searchsorted(vocabulary, ids), self.cursor[ids], np.full(len(ids), step - 1, np.int32))
        self.last[ids] = self.cursor[ids] = step
        if self.policy == "cat6":
            self.signal[ids] = self.model.predict_proba(self.x[span], thread_count=1)[:, 1]
        elif self.policy == "rule":
            self.signal[ids] = -np.expm1(-100.0 * self.trace.counts[span] / (batch + 1))
        chosen, paid, _ = _background(
            self.trace, batch, step, self.last, self.cursor, self.signal, self.policy, SHORT_CONTENTION_BUDGET
        )
        old = self.cursor[chosen]
        self.cursor[chosen] += paid
        self.selected.append(chosen)
        self.paid.append(paid)
        return foreground, jobs(np.searchsorted(vocabulary, chosen), old, self.cursor[chosen])

    def verify(self, plan: dict[str, np.ndarray]) -> None:
        """Check the independently recorded schedule outside timed intervals."""
        for i, (chosen, paid) in enumerate(zip(self.selected, self.paid, strict=True)):
            lo, hi = plan["background_offsets"][i : i + 2]
            if not np.array_equal(plan["background_ids"][lo:hi], chosen) or not np.array_equal(
                plan["background_steps"][lo:hi], paid
            ):
                raise ValueError(f"Live and recorded zero-step schedules disagree at step {i + 1}")


def episode(path: Path, tokens: np.ndarray, background: torch.cuda.Stream, live: LivePlanner | None) -> Record:
    """Train on ordered WikiText using the chosen preparation schedule and identical initial state."""
    with np.load(path, allow_pickle=False) as archive:
        plan = dict(archive)
    batches = tokens[plan["corpus_batches"]]
    vocabulary = np.unique(batches)
    last = np.zeros(len(vocabulary), np.int32)
    seen = np.zeros(len(vocabulary), bool)
    frames = []
    for i, batch in enumerate(batches):
        ids, inverse = np.unique(batch, return_inverse=True)
        lo, hi = plan["request_offsets"][i : i + 2]
        if not np.array_equal(ids, plan["request_ids"][lo:hi]):
            raise ValueError("Token order and the request trace disagree")
        requested = np.searchsorted(vocabulary, ids)
        demand = None if live else jobs(requested, last[requested], np.full(len(ids), i, np.int32))
        last[requested] = i + 1
        seen[requested] = True
        lo, hi = plan["background_offsets"][i : i + 2]
        extras = plan["background_ids"][lo:hi]
        work = plan["background_steps"][lo:hi]
        index = np.searchsorted(vocabulary, extras)
        end = last[index] + work
        if (
            not np.array_equal(vocabulary[index], extras)
            or not seen[index].all()
            or np.any(end > i + 1)
            or np.any(work <= 0)
            or np.intersect1d(index, requested).size
            or np.unique(index).size != len(index)
            or work.sum() > 8192
        ):
            raise ValueError("Invalid speculative work")
        extra = None if live else jobs(index, last[index], end)
        last[index] = end
        frames.append(
            (demand, extra, device_vector(requested).long(), device_vector(inverse).long(), device_vector(batch).long())
        )
    flush = jobs(np.arange(len(last)), last, np.full_like(last, len(batches)))
    g = Geometry(width=256)
    torch.manual_seed(SEED)
    body, muon, optimizer = decoder(g, 4, torch.device("cuda"))
    bank = torch.zeros((3, len(vocabulary), g.width), device="cuda")
    bank[0].normal_(generator=torch.Generator(device="cuda").manual_seed(SEED + 1))
    bias = correction(len(batches))
    steps = torch.arange(1, len(batches) + 1, device="cuda", dtype=torch.float32)
    warm = int(plan["measure_from"])
    wall, demand_ms, background_ms, losses, schedule_ms = [], [], [], [], []
    main = torch.cuda.current_stream()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    torch.cuda.synchronize()
    for i, (demand, extra, ids_gpu, inverse_gpu, targets) in enumerate(frames):
        begin = perf_counter()
        if live is not None:
            demand, extra = live.step(int(plan["corpus_batches"][i]), i + 1, vocabulary)
        schedule_elapsed = (perf_counter() - begin) * 1000
        assert demand is not None and extra is not None
        ev[0].record(main)
        advance(bank, demand, bias)
        state = bank.index_select(1, ids_gpu)
        ev[1].record(main)
        # Training and speculative work touch disjoint row IDs. Both streams finish each step.
        with torch.cuda.stream(background):
            ev[2].record()
            advance(bank, extra, bias)
            ev[3].record()
        muon.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        leaf = state[0].detach().requires_grad_()
        loss = body(leaf, inverse_gpu, targets)
        loss.backward()
        if leaf.grad is None:
            raise RuntimeError("Missing gradient")
        with torch.no_grad():
            adam(state, leaf.grad, steps[i])
            bank.index_copy_(1, ids_gpu, state)
            muon.step()
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = (perf_counter() - begin) * 1000
        losses.append(float(loss.detach()))
        if i >= warm:
            wall.append(elapsed)
            if live is not None:
                schedule_ms.append(schedule_elapsed)
            demand_ms.append(ev[0].elapsed_time(ev[1]))
            background_ms.append(ev[2].elapsed_time(ev[3]))
    if live is not None:
        live.verify(plan)
        if not np.array_equal(live.cursor[vocabulary], last):
            raise ValueError("Different final row clocks")
    advance(bank, flush, bias)
    if not np.isfinite(losses).all():
        raise ArithmeticError("Nonfinite training loss")
    fingerprint = {
        "input_weights_and_moments": tensor_digest(bank),
        "body_weights": tensor_digest(body.parameters()),
        "optimizer_states": tensor_digest(
            t for opt in (muon, optimizer) for s in opt.state.values() for t in s.values() if isinstance(t, Tensor)
        ),
        "training_losses": hashlib.sha256(np.asarray(losses, dtype="<f8").tobytes()).hexdigest(),
    }
    return {
        "plan_sha256": file_sha(path),
        "state_sha256": fingerprint,
        "measured_batches": len(wall),
        "last_nll": losses[-1],
        "mean_live_schedule_and_upload_ms": float(np.mean(schedule_ms)) if schedule_ms else None,
        "step_ms": wall,
        "demand_ms": demand_ms,
        "background_ms": background_ms,
        "median_step_ms": median(wall),
        "p95_step_ms": float(np.percentile(wall, 95)),
        "p95_demand_ms": float(np.percentile(demand_ms, 95)),
        "tokens_per_second": 1024 * 1000 / float(np.mean(wall)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("artifacts/catchup"))
    parser.add_argument("--source-cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--live", action="store_true", help="Run live predictors under the 2048 row-step budget.")
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    checked = validate_recurrence()
    tokens = corpus(args.source_cache)
    background = torch.cuda.Stream()
    scope = "Prepared scheduling jobs and token IDs on device. No policy scoring or schedule generation in timing."
    inputs = None
    plans = args.plans
    default_file = "catchup-gpu.json"
    if args.live:
        trace, _ = load_requests(args.data, args.models)
        features = np.load(args.data / "valid_x.npy", mmap_mode="r")
        model = CatBoostClassifier()
        model.load_model(str(args.models / "cat6.cbm"))
        inputs = trace, features, model
        plans = plans / "tight"
        default_file = "catchup-live-gpu.json"
        scope = (
            "Live scoring, CPU selection and actual job uploads included. Six causal features and token "
            "indices already assembled. First-touch decay and all other optimizer work included."
        )
    runs = []
    for label in ("A", "B"):
        reference = None
        for repeat, order in enumerate((POLICIES, POLICIES[::-1]), 1):
            for policy in order:
                planner = LivePlanner(*inputs, policy) if inputs is not None else None
                row = episode(plans / f"{label}-{policy}.npz", tokens, background, planner)
                if reference is None:
                    reference = row["state_sha256"]
                if row["state_sha256"] != reference:
                    raise ValueError(
                        f"Different training trajectory for {label} {repeat} {policy}: {row['state_sha256']}"
                    )
                runs.append({"episode": label, "policy": policy, "repeat": repeat, **row})
                LOG.info("%s %s run %d: %.2f ms/step", label, policy, repeat, row["median_step_ms"])
    result = {
        "scope": "Complete decoder, input and dense optimizer steps. Resident, compact input table. " + scope,
        "background_row_step_budget": SHORT_CONTENTION_BUDGET if args.live else 8192,
        "source_sha256": STREAM_SHA,
        "hardware": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "native_zero_step_check": checked,
        "decoder_depth": 4,
        "width": 256,
        "context": 128,
        "input_tokens_per_step": 1024,
        "prediction_targets_per_step": 1016,
        "runs": runs,
    }
    output = args.output or Path("reports") / default_file
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
