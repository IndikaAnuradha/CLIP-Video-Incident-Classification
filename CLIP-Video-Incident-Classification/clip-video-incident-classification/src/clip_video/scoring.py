"""Pure NumPy temporal pooling and normalized relative class scores."""

from collections.abc import Sequence

import numpy as np

POOLING_MODES = ("hybrid", "topk", "max", "mean")
DEFAULT_MAX_CLASSES = ("Knife Threat", "Handgun Pointing")


def pool_logits(
    frame_logits: np.ndarray,
    labels: Sequence[str],
    mode: str = "hybrid",
    topk: int | None = None,
    max_classes: Sequence[str] = DEFAULT_MAX_CLASSES,
) -> np.ndarray:
    """Pool a (frames, classes) score matrix to one score per class.

    Default top-k is max(1, T // 6), as in the original notebook.
    Hybrid uses max for designated classes and top-k mean for the others.
    """
    logits = np.asarray(frame_logits)
    if logits.ndim != 2 or not logits.size or logits.shape[1] != len(labels):
        raise ValueError("Expected a nonempty (frames, classes) array matching labels.")
    if not np.isfinite(logits).all():
        raise ValueError("Frame logits must be finite.")
    if mode not in POOLING_MODES:
        raise ValueError(f"Unknown pooling mode: {mode}")
    k = max(1, logits.shape[0] // 6) if topk is None else topk
    if not 1 <= k <= logits.shape[0]:
        raise ValueError("topk must be between 1 and the number of sampled frames.")

    if mode == "mean":
        return logits.mean(axis=0)
    if mode == "max":
        return logits.max(axis=0)
    strongest = np.partition(logits, logits.shape[0] - k, axis=0)[-k:]
    pooled = strongest.mean(axis=0)
    if mode == "hybrid":
        mask = np.array([label in max_classes for label in labels])
        pooled[mask] = logits[:, mask].max(axis=0)
    return pooled


def normalized_scores(logits: np.ndarray) -> np.ndarray:
    """Stable softmax; relative scores, not calibrated event probabilities."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0 or not np.isfinite(logits).all():
        raise ValueError("Expected a nonempty, finite 1-D logit array.")
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()
