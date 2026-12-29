"""Plot a video's class scores directly from the results CSV."""

import csv
from pathlib import Path

import numpy as np

from .batch import BASE_COLUMNS


def plot_scores(csv_path: str | Path, video_name: str, output: str | Path | None = None):
    """Return a Matplotlib figure; optionally save it to a file."""
    import matplotlib.pyplot as plt

    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        labels = [c for c in (reader.fieldnames or []) if c not in BASE_COLUMNS]
        row = next((r for r in reader if r.get("video_name") == video_name), None)
    if row is None or not labels:
        raise ValueError(f"No classification row found for {video_name!r}")
    ranked = sorted(((label, float(row[label])) for label in labels), key=lambda x: -x[1])
    names, scores = zip(*ranked)
    if not np.all(np.isfinite(scores)) or not np.all((np.array(scores) >= 0) & (np.array(scores) <= 1)):
        raise ValueError("Expected finite relative scores between 0 and 1.")
    if not np.isclose(sum(scores), 1.0, atol=1e-5):
        raise ValueError("Class scores must sum to one (allowing numerical rounding).")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(names, scores, color=["#25785e"] + ["#78b7d5"] * (len(names) - 1),
                   edgecolor="#34505d", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Normalized classification score")
    ax.set_title(video_name)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=300, bbox_inches="tight")
    return fig
