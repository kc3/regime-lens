"""Smallest volatility-forecast gain the headline tests could detect, without test-period data.

Forecast errors are taken from days before the test period and resampled in long blocks to the
length of the test period, which keeps their autocorrelation and their dependence across markets.
The trained network's forecast is then moved so that its true gain is a chosen size while its
disagreement with the baseline and with the untrained network stays as observed. The share of
resampled histories that pass the headline rule is the power at that gain.
"""

from __future__ import annotations

import numpy as np

from regime_lens import forecast as F

PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def daily_moments(data: dict, small: dict, trained: list, control: list, names: list, mask: dict):
    """Per date, products of e (trained network's error), and the extra error of the baseline and
    of the untrained network relative to it, averaged over seeds, series and groups."""
    values = {n: np.zeros((len(PAIRS), int(mask[n].sum()))) for n in names}
    for t, u in zip(trained, control, strict=True):
        for n in names:
            m = mask[n]
            e = data[n].target[m] - t[n][m]
            x = (e, t[n][m] - small[n][m], t[n][m] - u[n][m])
            values[n] += np.array([x[i] * x[j] for i, j in PAIRS]) / len(trained)
    dates = [data[n].series.dates[mask[n]] for n in names]
    groups = [data[n].series.group for n in names]
    return np.array([F.by_date(dates, [values[n][k] for n in names], groups)[1] for k in range(6)])


def _quadratic(v: np.ndarray, moments: np.ndarray) -> np.ndarray:
    return sum(
        (1 if i == j else 2) * v[i] * v[j] * m for (i, j), m in zip(PAIRS, moments, strict=True)
    )


def planted_losses(moments: np.ndarray, gain: float) -> tuple[np.ndarray, ...] | None:
    """Daily losses (baseline, trained, untrained) in which the trained network's MSE is lower than
    each of the other two by the fraction ``gain``.

    The baseline's MSE and the forecast disagreements stay as observed. None if forecasts that
    disagree this little cannot differ in accuracy by ``gain``.
    """
    G = np.empty((3, 3))
    for (i, j), m in zip(PAIRS, moments.mean(1), strict=True):
        G[i, j] = G[j, i] = m
    baseline, trained, untrained = np.eye(3)[1], np.zeros(3), np.eye(3)[2]
    observed = np.array([1.0, 1.0, 0.0])
    mse = observed @ G @ observed
    # The trained error is v = k*e + c1*D1 + c2*D2; its covariance with each D fixes the gains, and
    # k then sets its size.
    h = (gain * mse - np.diag(G)[1:]) / 2
    D_inv = np.linalg.inv(G[1:, 1:])
    k2 = ((1 - gain) * mse - h @ D_inv @ h) / (G[0, 0] - G[0, 1:] @ D_inv @ G[1:, 0])
    if k2 < 0:
        return None
    k = np.sqrt(k2)
    v = np.r_[k, D_inv @ (h - k * G[1:, 0])]
    return tuple(_quadratic(v + step, moments) for step in (baseline, trained, untrained))


def _interval_above_zero(x: np.ndarray, block: int, n_boot: int, rng) -> bool:
    """Is the 2.5% quantile of the circular block-bootstrap mean above zero?"""
    c = np.r_[0.0, np.cumsum(np.r_[x, x[: block - 1]])]
    sums = c[block:] - c[:-block]
    starts = rng.integers(0, len(x), size=(n_boot, -(-len(x) // block)))
    return bool(np.quantile(sums[starts].sum(1), 0.025) > 0)


def pass_rates(
    moments: np.ndarray, gain: float, n_days: int, ec: dict, pc: dict, rng: np.random.Generator
) -> dict:
    """Share of resampled histories passing each condition of the headline rule, and both."""
    losses = planted_losses(moments, gain)
    if losses is None:
        return dict.fromkeys(("improves_on_baseline", "improves_on_untrained", "both"))
    small, large, control = losses
    clark_west = small - large + moments[PAIRS.index((1, 1))]
    passed = np.zeros((pc["reps"], 2), dtype=bool)
    n, block = len(small), pc["source_block"]
    for r in range(pc["reps"]):
        starts = rng.integers(0, n, size=-(-n_days // block))
        i = ((starts[:, None] + np.arange(block)) % n).ravel()[:n_days]
        for k, (tested, gap) in enumerate(
            ((clark_west, small - large), (control - large, control - large))
        ):
            passed[r, k] = F.mean_test(tested[i], ec["lags"])["p"] < 0.05 and (
                _interval_above_zero(gap[i], ec["block"], pc["n_boot"], rng)
            )
    return {
        "improves_on_baseline": float(passed[:, 0].mean()),
        "improves_on_untrained": float(passed[:, 1].mean()),
        "both": float(passed.all(1).mean()),
    }


def detectable(gains: list[float], power: list[float], level: float = 0.8) -> float | None:
    """Smallest gain whose power reaches ``level``, by linear interpolation; None if not reached.

    Gains that are not attainable have power None.
    """
    for i, p in enumerate(power):
        if p is None:
            return None
        if p >= level:
            if i == 0:
                return gains[0]
            f = (level - power[i - 1]) / (p - power[i - 1])
            return float(gains[i - 1] + f * (gains[i] - gains[i - 1]))
    return None


def power_curve(moments: np.ndarray, n_days: int, ec: dict, pc: dict) -> dict:
    rng = np.random.default_rng(pc["seed"])
    rates = [pass_rates(moments, g, n_days, ec, pc, rng) for g in pc["gains"]]
    curves = {k: [r[k] for r in rates] for k in rates[0]}
    return {
        "gains": pc["gains"],
        "pass_rate": curves,
        "detectable_gain_80pct": {k: detectable(pc["gains"], v) for k, v in curves.items()},
        "source_days": moments.shape[1],
        "test_days": n_days,
    }
