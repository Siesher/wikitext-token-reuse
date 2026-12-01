"""Replay exact deferred AdamW zero-step preparation under a per-batch work budget."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import process_time_ns

import numpy as np

from .cache import Array, Record, _offsets
from .data import file_sha

POLICIES = ("none", "queue", "rule", "cat6")
DEPTH = 4
PRIMARY_BUDGET = 8192
SHORT_CONTENTION_BUDGET = 2048
WINDOW_STARTS = {"A": 8241, "B": 9241}
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Requests:
    """Keep causal, per-request features and offsets into the original validation stream."""

    ids: Array
    counts: Array
    probability: Array
    offsets: Array
    start: int
    vocab: int

    def at(self, batch: int) -> slice:
        """Return the slice belonging to one absolute corpus batch."""
        i = batch - self.start
        if not 0 <= i < len(self.offsets) - 1:
            raise ValueError(f"Corpus batch {batch} is outside the trace")
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))


def load_requests(data: Path, models: Path) -> tuple[Requests, Record]:
    """Verify score alignment and read only inputs observable at each token's last touch."""
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = ("valid_batch.npy", "valid_token.npy", "valid_x.npy")
    hashes = {name: file_sha(data / name) for name in names}
    if any(value != manifest["array_sha256"][name] for name, value in hashes.items()):
        raise ValueError("Invalid input array hash")
    batch, ids, x = (np.load(data / name, mmap_mode="r") for name in names)
    vocab = int(manifest["provenance"]["vocab_size"])
    offsets = _offsets(batch, ids, np.zeros(vocab, dtype=bool))
    meta = json.loads((models / "cat6.json").read_text(encoding="utf-8"))
    scores = models / "cat6_scores.npy"
    alignment = {name: hashes[name] for name in names[:2]}
    if (
        meta["method"] != "cat6"
        or meta["alignment_sha256"] != alignment
        or meta["score_sha256"] != file_sha(scores)
        or meta["data_manifest_sha256"] != file_sha(manifest_path)
    ):
        raise ValueError("Invalid CatBoost scores or validation alignment")
    probability = np.load(scores, mmap_mode="r")
    count_index = manifest["provenance"]["features"].index("count_total")
    counts = x[:, count_index]
    if (
        probability.shape != ids.shape
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Expected one finite probability per request")
    if counts.shape != ids.shape or not np.isfinite(counts).all() or np.any(counts < 1):
        raise ValueError("Expected finite positive cumulative counts")
    source = {
        "arrays_sha256": hashes,
        "cat6_scores_sha256": meta["score_sha256"],
        "manifest_sha256": file_sha(manifest_path),
    }
    return Requests(ids, counts, probability, offsets, int(batch[0]), vocab), source


def _allocate(ids: Array, debt: Array, budget: int) -> tuple[Array, Array]:
    """Pay oldest outstanding zero steps in the supplied row priority order."""
    if not len(ids) or budget <= 0:
        return ids[:0], np.empty(0, np.int32)
    cumulative = np.cumsum(debt, dtype=np.int64)
    n = min(len(ids), 1 + int(cumulative.searchsorted(budget, side="left")))
    paid = debt[:n].copy()
    paid[-1] -= max(0, int(cumulative[n - 1]) - budget)
    return ids[:n], paid


def _background(
    trace: Requests, batch: int, step: int, last: Array, cursor: Array, signal: Array, policy: str, budget: int
) -> tuple[Array, Array, int]:
    """Service known return deadlines first, then optionally speculate within the score's horizon."""
    empty = np.empty(0, np.int32)
    if policy == "none" or not budget:
        return empty, empty, 0
    future = [trace.ids[trace.at(batch + k)] for k in range(1, DEPTH + 1)]
    visible, index = np.unique(np.concatenate(future), return_index=True)
    deadline = np.searchsorted(np.cumsum([len(f) for f in future]), index, side="right")
    eligible = (last[visible] > 0) & (cursor[visible] < step)
    ids, deadline = visible[eligible], deadline[eligible]
    debt = step - cursor[ids]
    order = np.lexsort((ids, -debt, deadline))
    queued_ids, queued_steps = _allocate(ids[order], debt[order], budget)
    queued = int(queued_steps.sum())
    if policy == "queue" or queued == budget:
        return queued_ids, queued_steps, queued
    # Reuse probabilities forecast up to 100 batches after the previous observation.
    # Both speculative policies receive the same age discount and candidate set.
    mask = (last > 0) & (last > step - 100) & (cursor < step)
    mask[visible] = False
    candidates = np.flatnonzero(mask).astype(np.int32)
    debt = step - cursor[candidates]
    priority = signal[candidates] * debt / (1 + (step - last[candidates]) / 16)
    order = np.lexsort((candidates, -priority))
    spec_ids, spec_steps = _allocate(candidates[order], debt[order], budget - queued)
    return np.concatenate((queued_ids, spec_ids)), np.concatenate((queued_steps, spec_steps)), queued


def _stats(values: Array) -> Record:
    """Summarize observed per-batch counts using the nearest-rank p95."""
    return {
        "sum": int(values.sum()),
        "mean": float(values.mean()),
        "p95": int(np.quantile(values, 0.95, method="inverted_cdf")),
        "max": int(values.max()),
    }


def simulate(
    trace: Requests, start: int, length: int, warmup: int, budget: int, policy: str, plan: Path | None = None
) -> Record:
    """Replay one newly initialized optimizer on a corpus segment starting at an absolute batch.

    Step numbers are local lower-bounded integers, as in a fresh training run. Active rows
    catch up through s-1 and receive the real gradient at s. First touches (two zero moments)
    require s-1 decays of the initialized weights. Their cost is reported across all policies.
    Only previously active rows are eligible for background work. A partially prepared row
    advances monotonically and can never be advanced past the most recent committed step.
    """
    if not (0 <= warmup < length and budget >= 0 and policy in POLICIES):
        raise ValueError("Expected a valid policy, budget and nonempty measured interval")
    trace.at(start)
    trace.at(start + length - 1 + DEPTH)
    cursor = np.zeros(trace.vocab, np.int32)
    last = np.zeros_like(cursor)
    signal = np.zeros(trace.vocab)
    measured_paid = np.zeros_like(cursor)
    # Each row of counts describes foreground service at the start of one optimizer step.
    counts = np.zeros((length, 9), dtype=np.int64)
    bg_ids: list[Array] = []
    bg_steps: list[Array] = []
    bg_time = 0
    for i in range(length):
        batch, step = start + i, i + 1
        sl = trace.at(batch)
        ids = trace.ids[sl]
        repeat = ids[last[ids] > 0]
        first = len(ids) - len(repeat)
        debt = i - cursor[repeat]
        saved = cursor[repeat] - last[repeat]
        calls = int(np.max(debt, initial=0))
        counts[i, :6] = first, first * i, int(debt.sum()), calls, int(saved.sum()), len(repeat)
        counts[i, 8] = int(measured_paid[ids].sum())
        measured_paid[ids] = 0
        cursor[ids] = last[ids] = step
        then = process_time_ns()
        if policy == "cat6":
            signal[ids] = trace.probability[sl]
        elif policy == "rule":
            # Poisson approximation from cumulative token count divided by corpus batches observed.
            signal[ids] = -np.expm1(-100.0 * trace.counts[sl] / float(batch + 1))
        chosen, paid, queued = _background(trace, batch, step, last, cursor, signal, policy, budget)
        cursor[chosen] += paid
        if i >= warmup:
            measured_paid[chosen] += paid
            bg_time += process_time_ns() - then
        counts[i, 6:8] = int(paid.sum()), queued
        if plan is not None:
            bg_ids.append(chosen)
            bg_steps.append(paid)
    if plan is not None:
        a = start - trace.start
        offsets = trace.offsets[a : a + length + 1]
        plan.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            plan,
            request_offsets=offsets - offsets[0],
            request_ids=trace.ids[offsets[0] : offsets[-1]],
            background_offsets=np.r_[0, np.cumsum([len(x) for x in bg_ids], dtype=np.int64)],
            background_ids=np.concatenate(bg_ids),
            background_steps=np.concatenate(bg_steps),
            corpus_batches=np.arange(start, start + length, dtype=np.int32),
            measure_from=np.int64(warmup),
        )
    measured = counts[warmup:]
    pending = int((cursor - last).sum())
    if (
        int(counts[:, 6].sum() - counts[:, 4].sum()) != pending
        or int(measured[:, 6].sum() - measured[:, 8].sum()) != measured_paid.sum()
    ):
        raise AssertionError("Prepared zero steps must be consumed exactly once or remain outstanding at shutdown")
    return {
        "local_optimizer_steps": length,
        "warmup_batches": warmup,
        "measured_batches": len(measured),
        "first_touch_requests": int(measured[:, 0].sum()),
        "first_touch_exact_decay_row_steps": _stats(measured[:, 1]),
        "repeat_requests": int(measured[:, 5].sum()),
        "repeat_demand_row_steps": _stats(measured[:, 2]),
        "repeat_demand_grouped_zero_kernel_calls": _stats(measured[:, 3]),
        "background_row_steps_measured": int(measured[:, 6].sum()),
        "background_queue_row_steps_measured": int(measured[:, 7].sum()),
        "background_speculative_row_steps_measured": int((measured[:, 6] - measured[:, 7]).sum()),
        "background_used_by_future_requests_measured_origin": int(measured[:, 8].sum()),
        "background_still_unused_at_end_measured_origin": int(measured_paid.sum()),
        "background_paid_whole_episode": int(counts[:, 6].sum()),
        "background_used_whole_episode": int(counts[:, 4].sum()),
        "background_still_unused_at_end_whole_episode": pending,
        "logical_repeat_demand_without_preparation_whole_episode": int((counts[:, 2] + counts[:, 4]).sum()),
        "selection_and_schedule_mean_cpu_us": bg_time / len(measured) / 1000,
    }


def short_plans(trace: Requests, artifacts: Path, starts: dict[str, int], length: int, warmup: int) -> Record:
    """Export the GPU inputs and measured-work counters at both short-run budgets."""
    hashes: dict[str, str] = {}
    budgets: Record = {}
    for budget, directory in ((PRIMARY_BUDGET, artifacts), (SHORT_CONTENTION_BUDGET, artifacts / "tight")):
        windows: Record = {}
        for name, start in starts.items():
            arms: Record = {}
            for policy in POLICIES:
                path = directory / f"{name}-{policy}.npz"
                row = simulate(trace, start, length, warmup, budget, policy, path)
                hashes[path.relative_to(artifacts).as_posix()] = file_sha(path)
                arms[policy] = {
                    key: row[key]
                    for key in (
                        "repeat_demand_row_steps",
                        "first_touch_exact_decay_row_steps",
                        "background_row_steps_measured",
                        "background_queue_row_steps_measured",
                        "background_speculative_row_steps_measured",
                    )
                }
            windows[name] = arms
        budgets[str(budget)] = windows
    return {
        "episode_steps": length,
        "warmup": warmup,
        "sha256": hashes,
        "measured_work_by_budget": budgets,
        "contention_budget_design": "Follow-up after discovering queue saturation on the 96-step episodes at 8192. "
        "2048 was chosen to expose both unmet demand and available speculative service on the same episodes.",
    }


def run_study(data: Path, models: Path, artifacts: Path) -> Record:
    """Write short event plans and measure the two preregistered longer episodes."""
    trace, source = load_requests(data, models)
    plans = short_plans(trace, artifacts, WINDOW_STARTS, 96, 32)
    LOG.info("Short timing plans ready at %s", artifacts)
    results: Record = {}
    for name, start in WINDOW_STARTS.items():
        rows: Record = {}
        for budget in (PRIMARY_BUDGET, 4096):
            arms = {policy: simulate(trace, start, 800, 100, budget, policy) for policy in POLICIES}
            debt = {arm["logical_repeat_demand_without_preparation_whole_episode"] for arm in arms.values()}
            if len(debt) != 1:
                raise AssertionError("Logical work differs among policies")
            rows[str(budget)] = arms
        results[name] = {"start_batch": start, "stop_exclusive": start + 800, "budgets": rows}
    comparisons: Record = {}
    for window, period in results.items():
        arms = period["budgets"][str(PRIMARY_BUDGET)]
        rule, learned = (arms[key]["repeat_demand_row_steps"] for key in ("rule", "cat6"))
        changes = {metric: learned[metric] / rule[metric] - 1 for metric in ("sum", "p95")}
        comparisons[window] = {**changes, "passes": all(change <= -0.05 for change in changes.values())}
    return {
        "scope": "Discrete exact zero-update work units; all materialized rows assumed available to the service.",
        "source": source,
        "visible_queue_batches": DEPTH,
        "primary_budget_row_steps_per_batch": PRIMARY_BUDGET,
        "secondary_budget_row_steps_per_batch": 4096,
        "primary_criterion": "At least 5% lower sum and p95 of repeat-demand row-steps than the queue+rule on both periods.",
        "primary_cat6_relative_changes": comparisons,
        "primary_passes_both": all(case["passes"] for case in comparisons.values()),
        "first_touch": "Fresh local optimizer. First use at step s requires s-1 initial weight decays; moments stay exactly zero.",
        "ranking": "Queue by earliest visible batch, largest unpaid debt, ID. Beyond queue, rank by debt / (1+age/16) times last Cat6 probability or 1-exp(-100*cumulative_count/(absolute_batch+1)). Eligibility age < 100 in both arms.",
        "timing_scope": "Policy CPU time excludes precomputed CatBoost inference, I/O, optimizer math and overlap.",
        "plans": plans,
        "windows": results,
    }


def main() -> None:
    """Run the standalone CPU catch-up scheduling study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/catchup"))
    parser.add_argument("--output", type=Path, default=Path("reports/catchup.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = run_study(args.data, args.models, args.artifacts)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
