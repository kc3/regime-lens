"""GARCH(1,1) with Student-t errors; parameters are fixed after the fitting period."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from arch import arch_model
from scipy.stats import t as student_t


@dataclass(frozen=True)
class Garch:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float
    initial: float  # variance before the first observation

    def next_variance(self, returns: np.ndarray) -> np.ndarray:
        """Variance of day t+1 given returns up to day t, for every t."""
        out, v = np.empty(len(returns)), self.initial
        for t, e2 in enumerate((returns - self.mu) ** 2):
            v = self.omega + self.alpha * e2 + self.beta * v
            out[t] = v
        return out

    def mean_variance(self, returns: np.ndarray, horizon: int) -> np.ndarray:
        """Expected average variance over days t+1..t+horizon."""
        v, p = self.next_variance(returns), self.alpha + self.beta
        steps = p ** np.arange(horizon)
        drift = self.omega * np.r_[0.0, np.cumsum(steps)[:-1]]
        return v * steps.mean() + drift.mean()

    def bin_probs(self, returns: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """P(bin of day t+1 | returns up to day t)."""
        scale = np.sqrt(self.next_variance(returns) * (self.nu - 2) / self.nu)
        cdf = student_t.cdf((edges[None] - self.mu) / scale[:, None], self.nu)
        n = len(returns)
        return np.diff(np.hstack([np.zeros((n, 1)), cdf, np.ones((n, 1))]), axis=1)


def fit_garch(returns: np.ndarray) -> Garch:
    s = returns.std()
    result = arch_model(returns / s, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(
        disp="off", show_warning=False
    )
    if result.convergence_flag != 0:
        raise RuntimeError("GARCH fit did not converge")
    p = result.params
    return Garch(
        mu=p["mu"] * s,
        omega=p["omega"] * s**2,
        alpha=p["alpha[1]"],
        beta=p["beta[1]"],
        nu=p["nu"],
        initial=s**2,
    )
