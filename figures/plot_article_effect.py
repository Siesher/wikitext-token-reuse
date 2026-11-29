"""Render the article-boundary control from the replicated measurements."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Plot paired traffic reductions with a common reference in each corpus period."""
    source = ROOT / "reports" / "article-replication.json"
    models = json.loads(source.read_text(encoding="utf-8"))["study"]["models"]
    periods = ("primary", "continuation", "replication")
    y = np.arange(len(periods))
    fig, ax = plt.subplots(figsize=(8.5, 3.25), layout="constrained")
    for key, label, color, offset in [
        ("article", "Границы статей WikiText", "#284c9e", -0.16),
        ("shuffled_lengths", "Те же длины в случайном порядке", "#72868c", 0.16),
    ]:
        delta = []
        for period in periods:
            ref = models["cat6"]["periods"][period]["cache"]["2048"]["traffic_bytes"]
            current = models[key]["periods"][period]["cache"]["2048"]["traffic_bytes"]
            delta.append(100 * (1 - current / ref))
        bars = ax.barh(y + offset, delta, 0.25, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}%".replace(".", ",") for v in delta], padding=4, fontsize=9)
    ax.set_yticks(y, ["Исходный тест", "Строки 100 001–130 000", "Строки 130 001–150 000"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.75)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.set_xlabel("Снижение трафика относительно CatBoost на шести признаках, %")
    ax.set_title("Кэш из 2 048 строк · два FP32-момента на строку", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(ROOT / "figures" / "article-traffic.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
