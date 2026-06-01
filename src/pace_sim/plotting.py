from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics(df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)

    for mechanism, group in df.groupby("mechanism", sort=False):
        axes[0].plot(group["slot"], group["social_welfare"], label=mechanism, linewidth=1.8)
        axes[1].plot(group["slot"], group["queue_backlog"], label=mechanism, linewidth=1.8)

    axes[0].set_xlabel("Time Slot")
    axes[0].set_ylabel("Long-term Average Social Welfare")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_xlabel("Time Slot")
    axes[1].set_ylabel("Average Virtual Queue Backlog Q")
    axes[1].grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
