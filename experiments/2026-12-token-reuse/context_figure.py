"""Plot the measured history/context ablation for the project defense."""

from __future__ import annotations

import argparse
import json
import math
from io import StringIO
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
METHODS = (
    ("static_prior", "Корпусная частота"),
    ("catboost_history_frequency_7", "CatBoost · частота + 6 признаков"),
    ("catboost_batch_frequency_9", "+ число батчей и возраст токена"),
    ("history_prior", "+ статистика по статьям"),
    ("text_context_model", "+ история возвратов и тема"),
)
INK, MUTED, ACCENT, GRID = "#152C40", "#4A606E", "#006E76", "#D5DFE3"


def _number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _change(value: float) -> str:
    return ("+" if value >= 0 else "−") + _number(abs(value), 2) + " %"


def _panel(ax: Axes, values: list[float], *, percent: bool) -> None:
    """Draw a labeled dot per method, with a guide at the fixed frequency control."""
    low, high = min(values), max(values)
    span = max(high - low, 1.0 if percent else 0.001)
    ax.set_xlim(low - 0.19 * span, high + 0.61 * span)
    ax.set_ylim(-0.65, len(values) - 0.35)
    ax.invert_yaxis()
    ax.set_yticks(range(len(values)), labels=[])
    ax.tick_params(axis="both", labelsize=10, colors=MUTED, length=0, pad=5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{_number(v, 0)} %" if percent else _number(v, 3)))
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.axvline(values[0], color=MUTED, linestyle=(0, (3, 4)), linewidth=1)
    for row, value in enumerate(values):
        color = MUTED if row == 0 else ACCENT
        ax.scatter(value, row, color=color, s=90, edgecolors="white", linewidths=1, zorder=3)
        label = f"{_number(value, 1)} %" if percent else _number(value, 4)
        ax.annotate(label, (value, row), xytext=(9, 0), textcoords="offset points", va="center", color=color, size=14)


def render(
    report: dict[str, Any], controls: dict[str, Any], budget: dict[str, Any], validation: dict[str, Any], output: Path
) -> None:
    """Render the classifier ablation and the memory-budget replay on the same held-out episodes."""
    episodes = report["episodes"]
    study_ids = [(ep["name"], ep["tokens_sha256"]) for ep in episodes]
    for related in (controls["episodes"], budget["heldout"]):
        if [(ep["name"], ep["tokens_sha256"]) for ep in related] != study_ids:
            raise ValueError("Classification and budget comparisons require identical chronological episodes")
    merged = [ep["metrics"] | extra["metrics"] for ep, extra in zip(episodes, controls["episodes"], strict=True)]
    metrics = [[episode[key] for episode in merged] for key, _ in METHODS]
    rare_ap = [mean(m["ap"]["rare_1_10"]["average_precision"] for m in group) for group in metrics]
    pairs = [sum(m["matched"]["pairs"] for m in group) for group in metrics]
    if not pairs[0] or len(set(pairs)) != 1:
        raise ValueError("The pairwise comparison requires the same positive number of pairs for every model")
    concordance = [50 * sum(m["matched"]["doubled_concordant_pairs"] for m in group) / pairs[0] for group in metrics]
    n_rare = sum(m["ap"]["rare_1_10"]["observations"] for m in metrics[0])
    n_all = sum(m["ap"]["all"]["observations"] for m in metrics[0])
    if not all(map(math.isfinite, [*rare_ap, *concordance])):
        raise ValueError("Incomplete episode metrics")
    summary = budget["summary"]
    row_bytes = budget["protocol"]["row_bytes"]
    capacity = budget["selected_k"]
    initial_capacity = summary["static_prior_budget_bytes"] // row_bytes
    if budget["protocol"]["model"] != "history_prior" or summary["history_prior_budget_bytes"] != capacity * row_bytes:
        raise ValueError("The capacity comparison must use the fifteen-feature retention policy")
    initial_mib = summary["static_prior_budget_bytes"] / 2**20
    selected_mib = summary["history_prior_budget_bytes"] / 2**20
    heldout_change = _change(summary["traffic_change_percent"])
    validation_cache = validation["history_prior"]["cache"]
    reference_traffic = validation["static_prior"]["cache"][str(initial_capacity)]["traffic_bytes"]
    validation_changes = [
        _change(100 * (validation_cache[str(k)]["traffic_bytes"] / reference_traffic - 1))
        for k in (capacity, initial_capacity)
    ]
    mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "token-reuse-context"})
    fig = plt.figure(figsize=(14, 7.6), facecolor="white")
    fig.text(0.048, 0.907, "Какие токены вернутся в следующие 100 батчей?", size=27, weight="bold", color=INK)
    subtitle = (
        f"WikiText-103  ·  {len(episodes)} эпизода  ·  {n_all:,} наблюдений  ·  "
        f"из них {n_rare:,} с 1–10 появлениями токена с начала эпизода"
    ).replace(",", " ")
    fig.text(0.05, 0.848, subtitle, size=14, color=MUTED)
    left = fig.add_axes((0.345, 0.37, 0.235, 0.355))
    right = fig.add_axes((0.675, 0.37, 0.265, 0.355))
    for x, label in ((0.345, "AP для редких токенов"), (0.675, "Верно упорядоченные пары")):
        fig.text(x, 0.755, label, size=16, weight="bold", color=INK)
    _panel(left, rare_ap, percent=False)
    _panel(right, concordance, percent=True)
    for row, (_, label) in enumerate(METHODS):
        left.text(
            -1.26,
            row,
            label,
            transform=left.get_yaxis_transform(),
            va="center",
            size=13,
            color=INK,
            weight="bold" if row < 2 else "normal",
        )
    fig.text(
        0.05,
        0.270,
        "Кэш состояний оптимизатора  ·  частотное правило → CatBoost со статистикой по статьям",
        size=16,
        color=INK,
        weight="bold",
    )
    slots = f"{initial_capacity:,} → {capacity:,} строк".replace(",", " ")
    fig.text(0.05, 0.211, slots, size=15, color=ACCENT)
    fig.text(
        0.334,
        0.211,
        f"{_number(initial_mib, 0)} → {_number(selected_mib, 3)} МиБ кэша",
        size=15,
        color=ACCENT,
    )
    fig.text(0.61, 0.211, f"Трафик на трёх эпизодах  {heldout_change}", size=15, color=ACCENT)
    fig.text(
        0.05,
        0.154,
        f"Официальная валидация, {validation['scored_batches']} батчей. При меньшем кэше трафик {validation_changes[0]}, "
        f"при равном — {validation_changes[1]} относительно частотного правила.",
        size=12,
        color=INK,
    )
    fig.text(
        0.05,
        0.088,
        "AP усреднена по эпизодам. В паре один токен вернулся, другой отсутствовал. Сравнение внутри 50 батчей,",
        size=11,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.052,
        "при равной частоте в справочном корпусе и окне 100 батчей. Равные прогнозы дают полбалла. Трафик по симулятору.",
        size=11,
        color=MUTED,
    )
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Title": "Прогноз возврата токенов. Сравнение признаков CatBoost", "Date": None},
    )
    plt.close(fig)
    output.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE / "context_study.json")
    parser.add_argument("--controls", type=Path, default=HERE / "context_controls.json")
    parser.add_argument("--budget", type=Path, default=HERE / "context_budget.json")
    parser.add_argument("--validation", type=Path, default=HERE / "context_validation.json")
    parser.add_argument("--output", type=Path, default=HERE / "context_figure.svg")
    args = parser.parse_args()
    render(
        json.loads(args.report.read_text()),
        json.loads(args.controls.read_text()),
        json.loads(args.budget.read_text()),
        json.loads(args.validation.read_text()),
        args.output,
    )
