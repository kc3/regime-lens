import numpy as np
import pytest

from regime_lens.events import Episode, describe, find_episodes, phase_labels, study


@pytest.fixture
def market():
    """Rises, falls 30% over 10 days, regains the high after 40 days, then a 10% dip to the end."""
    up, fall = np.full(50, 0.001), np.full(10, np.log(0.7) / 10)
    back = np.full(40, -np.log(0.7) / 40 + 1e-6)
    return np.r_[up, fall, back, np.full(30, 0.001), np.full(5, np.log(0.9) / 5)]


def test_episode_dates_and_depth(market):
    (e,) = find_episodes(market)
    assert (e.peak, e.trough, e.recovery) == (49, 59, 99)
    assert e.drawdown == pytest.approx(0.3)
    assert len(find_episodes(market, threshold=0.05)) == 2
    assert find_episodes(market, threshold=0.05)[1].recovery is None


def test_phases_partition_the_days(market):
    labels = phase_labels(len(market), find_episodes(market))
    assert (labels == 1).sum() == 10 and (labels == 2).sum() == 40
    assert labels[49] == 0 and labels[50] == 1 and labels[60] == 2 and labels[100] == 0


def test_entry_exit_and_false_alarms(market):
    n = len(market)
    belief = np.zeros(n)
    belief[53:70] = 0.9  # enters 4 days after the peak, dips, and calms for good at day 75
    belief[72:75] = 0.9
    belief[10:12] = 0.9  # one false alarm
    dates = np.datetime64("2001-01-01") + np.arange(n)
    out = describe(dates, belief, find_episodes(market), np.ones(n, bool))
    (row,) = out["episodes"]
    assert row["entry_delay"] == 4 and row["entry_before_trough"]
    assert row["calm_delay"] == 75 - 59 and row["price_recovery_delay"] == 40
    assert out["false_alarms"]["alarms_started"] == 1
    assert out["false_alarms"]["share_of_quiet_days"] == pytest.approx(2 / (n - 50))


def test_missing_entry_exit_and_unscored_peaks(market):
    n = len(market)
    dates = np.datetime64("2001-01-01") + np.arange(n)
    e = [Episode(49, 59, None, 0.3)]
    never = describe(dates, np.zeros(n), e, np.ones(n, bool))["episodes"][0]
    always = describe(dates, np.ones(n), e, np.ones(n, bool))["episodes"][0]
    assert never["entry"] is None and not never["entry_before_trough"] and never["calm"] is None
    assert always["entry_delay"] == 0 and always["calm"] is None
    assert describe(dates, np.ones(n), e, np.zeros(n, bool))["episodes"] == []


def test_study_reports_seeds_and_errors_by_phase(market):
    n = len(market)
    dates = np.datetime64("2001-01-01") + np.arange(n)
    early, late = np.zeros(n), np.zeros(n)
    early[51:70] = late[55:80] = 0.9
    labels = phase_labels(n, find_episodes(market))
    forecasts = {"flat": [np.zeros(n)], "two seeds": [labels - 1.0, labels + 1.0]}
    everyday = np.ones(n, bool)
    out = study(dates, market, {"net": [early, late]}, everyday, everyday, labels, forecasts)
    (row,) = out["timing"]["net"]["episodes"]
    assert row["entry_delay_by_seed"] == [2, 6] and row["calm_delay_by_seed"] == [11, 21]
    phases = out["forecast_error_by_phase"]
    assert phases["decline"] == {"n_days": 10, "mse": {"flat": 1.0, "two seeds": 1.0}}
    assert phases["recovery"]["mse"]["flat"] == 4.0
    assert sum(p["n_days"] for p in phases.values()) == n
