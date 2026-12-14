"""Volatility forecasting and the statistical tests behind H4.

Target: log root-mean-square return over days t+1..t+20, standardised per series with
fitting-period statistics. Forecasts use only information up to day t.

Forecast comparisons are made on one value per calendar date: losses are averaged over training
seeds, then over the series of a group, then over groups. This keeps cross-sectional dependence
from being counted as independent evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

HORIZON = 20


def forward_log_vol(returns: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """log sqrt(mean r^2) over the next ``horizon`` days; NaN where that window is incomplete."""
    c = np.r_[0.0, np.cumsum(returns**2)]
    out = np.full(len(returns), np.nan)
    n = len(returns) - horizon
    if n > 0:
        mean_sq = np.maximum((c[1 + horizon :] - c[1:-horizon]) / horizon, 1e-12)
        out[:n] = 0.5 * np.log(mean_sq)
    return out


def target_days(period: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Forecast days whose whole target window t+1..t+horizon lies in the boolean mask ``period``.

    The forecast day itself may precede the period by one day.
    """
    c = np.r_[0, np.cumsum(period.astype(int))]
    out = np.zeros(len(period), dtype=bool)
    n = len(period) - horizon
    if n > 0:
        out[:n] = (c[1 + horizon :] - c[1:-horizon]) == horizon
    return out


def har_features(
    returns: np.ndarray, floor: float, windows: tuple[int, ...] = (1, 5, 22)
) -> np.ndarray:
    """Trailing log volatility over each window (NaN until the window is full).

    ``floor`` bounds the volatility from below, since single-day returns can be zero. It must
    come from the fitting period.
    """
    c = np.r_[0.0, np.cumsum(returns**2)]
    out = np.full((len(returns), len(windows)), np.nan)
    for j, w in enumerate(windows):
        out[w - 1 :, j] = 0.5 * np.log(np.maximum((c[w:] - c[:-w]) / w, floor**2))
    return out


# --------------------------------------------------------------------------- regression
@dataclass(frozen=True)
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float | np.ndarray
    alpha: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale @ self.coef + self.intercept


def fit_ridge(X, y, w, X_val, y_val, w_val, alphas) -> Ridge:
    """Weighted ridge; the penalty with the lowest weighted validation MSE is kept.

    ``y`` is (n,) or (n, k) for several outputs sharing one penalty.
    ``alpha`` is relative to the total weight, so it does not depend on the sample size.
    """
    w = w / w.sum()
    mean = w @ X
    scale = np.sqrt(w @ (X - mean) ** 2)
    scale = np.where(scale > 1e-12, scale, 1.0)
    Z, y0 = (X - mean) / scale, w @ y
    Zw = Z * w[:, None]
    G, b = Zw.T @ Z, Zw.T @ (y - y0)
    best, best_mse = None, np.inf
    for a in alphas:
        coef = np.linalg.solve(G + a * np.eye(len(b)), b)
        model = Ridge(mean, scale, coef, y0, float(a))
        error = (y_val - model.predict(X_val)) ** 2
        mse = np.average(error.reshape(len(error), -1).sum(1), weights=w_val)
        if mse < best_mse:
            best, best_mse = model, mse
    return best


# -------------------------------------------------------------------------------- tests
def by_date(
    dates: list[np.ndarray], values: list[np.ndarray], groups: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-series daily values within groups, then across the groups present that day."""
    all_dates = np.unique(np.concatenate(dates))
    names = sorted(set(groups))
    total = np.zeros((len(names), len(all_dates)))
    count = np.zeros_like(total)
    for d, v, g in zip(dates, values, groups, strict=True):
        i = np.searchsorted(all_dates, d)
        total[names.index(g), i] += v
        count[names.index(g), i] += 1
    group_mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return all_dates, group_mean.sum(0) / (count > 0).sum(0)


def newey_west_se(x: np.ndarray, lags: int) -> float:
    """Standard error of the mean of an autocorrelated series (Bartlett kernel)."""
    u, n = x - x.mean(), len(x)
    v = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(np.sqrt(max(v, 0.0) / n))


def mean_test(x: np.ndarray, lags: int, alternative: str = "greater") -> dict:
    """Is the mean of a daily series above (or different from) zero?"""
    se = newey_west_se(x, lags)
    t = float(x.mean() / se) if se > 0 else 0.0
    p = norm.sf(t) if alternative == "greater" else 2 * norm.sf(abs(t))
    return {"mean": float(x.mean()), "se": se, "t": t, "p": float(p), "n_dates": len(x)}


def clark_west(y: np.ndarray, small: np.ndarray, large: np.ndarray) -> np.ndarray:
    """Clark-West (2007) adjusted loss differential for nested forecasts; its mean is tested > 0.

    The larger model's squared error is credited with (small - large)^2, the noise its extra
    parameters add when they have no predictive value.
    """
    return (y - small) ** 2 - ((y - large) ** 2 - (small - large) ** 2)


def block_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices (n_boot, n)."""
    starts = rng.integers(0, n, size=(n_boot, -(-n // block)))
    return ((starts[..., None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def r2_gain(
    loss_small: np.ndarray, loss_large: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0
) -> dict:
    """1 - MSE(large) / MSE(small) over dates, with a block-bootstrap 95% interval."""
    idx = block_indices(len(loss_small), block, n_boot, np.random.default_rng(seed))
    boot = 1 - loss_large[idx].mean(1) / loss_small[idx].mean(1)
    return {
        "value": float(1 - loss_large.mean() / loss_small.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        running = max(running, min(1.0, (len(p) - i) * p[name]))
        out[name] = running
    return out
