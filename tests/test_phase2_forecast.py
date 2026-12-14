import numpy as np
import pytest

from regime_lens import forecast as F


def test_forward_volatility_and_split_boundaries_are_exact():
    r = np.random.default_rng(0).normal(size=100)
    y = F.forward_log_vol(r, 20)
    assert y[10] == pytest.approx(0.5 * np.log(np.mean(r[11:31] ** 2)))
    assert np.isfinite(y[79]) and np.isnan(y[80:]).all()
    period = np.zeros(100, bool)
    period[40:90] = True  # days 40..89
    days = np.flatnonzero(F.target_days(period, 20))
    # First window is days 40..59 (forecast on 39), last is 70..89 (forecast on 69).
    assert (days[0], days[-1], len(days)) == (39, 69, 31)


def test_trailing_features_use_only_the_past():
    r = np.random.default_rng(1).normal(size=60)
    x = F.har_features(r, floor=1e-6)
    assert np.isnan(x[20, 2]) and x[21, 2] == pytest.approx(0.5 * np.log(np.mean(r[:22] ** 2)))
    assert x[30, 1] == pytest.approx(0.5 * np.log(np.mean(r[26:31] ** 2)))


def test_ridge_recovers_coefficients_and_respects_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3)) * [1, 10, 0.1]
    y = X @ [1.0, 0.2, -5.0] + 2 + rng.normal(0, 0.1, 4000)
    w = np.ones(4000)
    m = F.fit_ridge(X, y, w, X, y, w, [1e-6, 1e-2, 1.0])
    assert m.alpha == 1e-6
    np.testing.assert_allclose(m.coef / m.scale, [1.0, 0.2, -5.0], rtol=0.02)
    y2 = np.r_[y[:2000], -y[2000:]]
    w2 = np.r_[np.ones(2000), np.zeros(2000)]
    m2 = F.fit_ridge(X, y2, w2, X, y, w, [1e-6])
    np.testing.assert_allclose(m2.coef / m2.scale, [1.0, 0.2, -5.0], rtol=0.02)


def test_by_date_weights_groups_not_series():
    d = np.array(["2000-01-03", "2000-01-04"], dtype="datetime64[D]")
    dates, v = F.by_date([d, d, d[:1]], [np.ones(2), np.ones(2), np.full(1, 5.0)], ["x", "x", "y"])
    np.testing.assert_array_equal(dates, d)
    np.testing.assert_allclose(v, [3.0, 1.0])


def _nested_panel(rng, n, gain):
    """20-day overlapping targets, a persistent small-model signal and a candidate signal."""

    def persistent(phi):
        e = rng.normal(size=n + 200)
        for t in range(1, len(e)):
            e[t] += phi * e[t - 1]
        return e[200:] * np.sqrt(1 - phi**2)

    a, z = persistent(0.97), persistent(0.97)
    noise = np.convolve(rng.normal(size=n + 19), np.ones(20) / np.sqrt(20), "valid")
    return a, z, 0.6 * a + gain * z + 0.8 * noise


def _rejection_rate(gain, n_sim=300, n=4000, n_fit=2500, lags=40):
    rng, hits = np.random.default_rng(0), 0
    for _ in range(n_sim):
        a, z, y = _nested_panel(rng, n, gain)
        fit, test = slice(0, n_fit), slice(n_fit, n)
        small = np.c_[np.ones(n), a]
        large = np.c_[small, z]
        f = [X @ np.linalg.lstsq(X[fit], y[fit], rcond=None)[0] for X in (small, large)]
        cw = F.clark_west(y[test], f[0][test], f[1][test])
        hits += F.mean_test(cw, lags)["p"] < 0.05
    return hits / n_sim


def test_clark_west_false_positive_rate_and_power():
    assert 0.01 <= _rejection_rate(0.0) <= 0.10
    assert _rejection_rate(0.25) > 0.9


def test_r2_gain_interval_and_holm():
    rng = np.random.default_rng(0)
    base = rng.exponential(size=5000)
    g = F.r2_gain(base, 0.9 * base + rng.normal(0, 0.01, 5000), block=60, n_boot=300)
    assert g["value"] == pytest.approx(0.1, abs=0.01) and g["ci95"][0] > 0.08
    assert F.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06}
    )
