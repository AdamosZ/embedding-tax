"""Retrieval metrics and paired bootstrap. Pure numpy, no model code."""
from __future__ import annotations

import numpy as np


def ranks(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """1-based rank of the gold passage for each query.

    scores: (n_queries, n_passages), higher = better. gold: (n_queries,) passage index.
    Ties are broken pessimistically (gold ranks after every passage with an equal score),
    so a model that scores everything the same gets no credit.
    """
    g = scores[np.arange(len(gold)), gold][:, None]
    return (scores > g).sum(1) + (scores == g).sum(1)  # count includes gold itself


def per_query(r: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "hit1": (r == 1).astype(float),
        "hit5": (r <= 5).astype(float),
        "mrr10": np.where(r <= 10, 1.0 / r, 0.0),
    }


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of x with a 95% percentile bootstrap CI (resampling queries)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def paired_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """mean(a - b) with a paired bootstrap CI: same questions, two conditions."""
    return bootstrap_ci(a - b, n=n, seed=seed)
