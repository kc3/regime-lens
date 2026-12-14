import numpy as np
import pytest

from regime_lens.power import PAIRS, detectable, pass_rates, planted_losses


@pytest.fixture
def moments():
    """Daily products of an error and two independent forecast disagreements."""
    rng = np.random.default_rng(0)
    e, a, b = rng.normal(size=(3, 4000)) * np.array([[1.0], [0.2], [0.3]])
    x = (e, a, b)
    return np.array([x[i] * x[j] for i, j in PAIRS])


@pytest.mark.parametrize("gain", [0.0, 0.02, 0.2])
def test_planted_gain_is_exact_and_keeps_the_disagreement(moments, gain):
    small, large, control = planted_losses(moments, gain)
    assert 1 - large.mean() / small.mean() == pytest.approx(gain, abs=1e-8)
    assert 1 - large.mean() / control.mean() == pytest.approx(gain, abs=1e-8)
    e, a = moments[0], moments[3]
    assert small.mean() == pytest.approx((e + 2 * moments[1] + a).mean())
    assert min(small.min(), large.min(), control.min()) >= -1e-12


def test_power_rises_with_the_gain_and_is_low_without_one(moments):
    ec = {"lags": 5, "block": 20}
    pc = {"source_block": 40, "reps": 200, "n_boot": 200}
    rng = np.random.default_rng(1)
    none, large = (pass_rates(moments, g, 2000, ec, pc, rng) for g in (0.0, 0.1))
    assert none["improves_on_baseline"] < 0.08 and none["improves_on_untrained"] < 0.08
    assert large["both"] > 0.95


def test_detectable_gain_interpolates():
    assert detectable([0.0, 0.1, 0.2], [0.0, 0.6, 1.0]) == pytest.approx(0.15)
    assert detectable([0.0, 0.1], [0.0, 0.5]) is None
    assert detectable([0.0, 0.1, 0.2], [0.0, 0.5, None]) is None


def test_unattainable_gain_is_reported_as_such(moments):
    assert planted_losses(moments, 0.6) is None
