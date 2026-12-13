"""Quantile tokenizer: maps continuous returns to B equal-frequency bins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantileTokenizer:
    """Bins are ``(-inf, e_1], (e_1, e_2], ..., (e_{B-1}, inf)``; token b is the bin index."""

    edges: np.ndarray  # (B - 1,) strictly increasing interior edges

    def __post_init__(self) -> None:
        edges = np.asarray(self.edges, dtype=np.float64)
        if edges.ndim != 1 or len(edges) < 1 or not (np.diff(edges) > 0).all():
            raise ValueError("edges must be a strictly increasing 1-d array")
        object.__setattr__(self, "edges", edges)

    @classmethod
    def fit(cls, returns: np.ndarray, n_bins: int) -> QuantileTokenizer:
        """Fit bin edges on ``returns`` only. Pass training data; nothing else is consulted."""
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        return cls(np.quantile(np.ravel(returns), np.arange(1, n_bins) / n_bins))

    @property
    def n_bins(self) -> int:
        return len(self.edges) + 1

    def transform(self, returns: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, returns, side="left").astype(np.int64)
