import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from regime_lens.baselines.fit import load_fitted, run_baselines, yearly_refit
from regime_lens.baselines.garch import Garch, fit_garch
from regime_lens.config import load_config
from regime_lens.data.panel import load_panel
from regime_lens.evaluate_market import (
    by_source,
    compare,
    daily_activations,
    estimate_power,
    evaluate,
    headline,
    load_context,
    network_readouts,
    prepare,
    probe_beliefs,
    secondary_verdicts,
    summarize_market,
)
from regime_lens.models import build_model
from regime_lens.train_market import run_market_training

SMOKE = Path(__file__).parent.parent / "configs" / "phase2_smoke.yaml"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("phase2")
    over = {"output_dir": str(tmp / "runs"), "baselines": str(tmp / "base")}
    run_baselines(load_config(SMOKE)["data"], tmp / "base")
    run_market_training(SMOKE, over)
    return over


def test_garch_recovers_parameters_and_aggregates_variance():
    true = Garch(mu=0.0, omega=2e-6, alpha=0.08, beta=0.90, nu=8.0, initial=1e-4)
    rng, v, r = np.random.default_rng(0), 1e-4, np.empty(20_000)
    for t in range(len(r)):
        r[t] = np.sqrt(v * 6 / 8) * rng.standard_t(8)
        v = true.omega + true.alpha * r[t] ** 2 + true.beta * v
    fit = fit_garch(r)
    assert fit.alpha == pytest.approx(0.08, abs=0.015)
    assert fit.beta == pytest.approx(0.90, abs=0.02)
    # Multi-step variance by explicit recursion.
    step, total = true.next_variance(r[:50])[-1], 0.0
    for _ in range(20):
        total += step
        step = true.omega + (true.alpha + true.beta) * step
    assert true.mean_variance(r[:50], 20)[-1] == pytest.approx(total / 20)
    p = true.bin_probs(r[:50], np.array([-0.01, 0.0, 0.01]))
    np.testing.assert_allclose(p.sum(1), 1.0)


def test_nothing_before_a_date_depends_on_later_returns(run):
    """Tokens, fitted HMMs, features, activations and the probe are unchanged by the future."""
    cfg = load_config(SMOKE, run)
    spec = cfg["data"]
    full = load_panel(spec, allow_test=True)
    hmms = load_fitted(cfg["baselines"], full)
    a = prepare(load_panel(spec), hmms, spec, 32)
    b = prepare(full, hmms, spec, 32)
    torch.manual_seed(0)
    model = build_model({"vocab_size": 5, **cfg["model"]}).eval()
    fa, nll_a, pred_a = network_readouts(model, a, [0.01, 1.0])
    fb, nll_b, pred_b = network_readouts(model, b, [0.01, 1.0])
    for n in a:
        k = len(a[n].series)
        assert len(b[n].series) > k
        for key, value in a[n].features.items():
            np.testing.assert_allclose(value, b[n].features[key][:k], atol=1e-10)
        for key in ("r1", "r2", "r3"):
            # The last window of the shorter series is aligned differently, so compare before it.
            np.testing.assert_allclose(fa[n][key][: k - 32], fb[n][key][: k - 32], atol=2e-3)
        np.testing.assert_allclose(a[n].belief, b[n].belief[:k], atol=1e-12)


def test_activations_are_aligned_with_days(run):
    cfg = load_config(SMOKE, run)
    torch.manual_seed(0)
    model = build_model({"vocab_size": 5, **cfg["model"]}).eval()
    tokens = np.random.default_rng(0).integers(0, 5, size=200)
    acts, probs = daily_activations(model, tokens)
    assert all(len(v) == 200 for v in acts.values()) and probs.shape == (200, 5)
    # The embedding layer depends only on the token and its position in the window; the final
    # layer reproduces the model's own prediction through the unembedding.
    x = torch.from_numpy(tokens[None, :32])
    direct = torch.softmax(model(x)[0].double(), -1)[0].detach().numpy()
    np.testing.assert_allclose(probs[:32], direct, atol=1e-6)


def test_compare_detects_a_planted_signal_and_ignores_noise(run):
    cfg = load_config(SMOKE, run)
    ec = cfg["evaluate"]
    _, data = load_context(cfg, allow_test=True)
    rng = np.random.default_rng(0)
    names = ["a", "b", "c"]
    noise = [{n: {"z": rng.normal(size=(len(d.series), 1))} for n, d in data.items()}]
    good = [
        {
            n: {"z": np.nan_to_num(d.target)[:, None] + rng.normal(size=(len(d.series), 1))}
            for n, d in data.items()
        }
    ]
    hit = compare(data, good, ("hmm",), ("hmm", "z"), names, "test", ec)
    miss = compare(data, noise, ("hmm",), ("hmm", "z"), names, "test", ec)
    assert hit["clark_west"]["p"] < 1e-3 and hit["r2_gain"]["ci95"][0] > 0.05
    assert miss["clark_west"]["p"] > 0.01 and abs(miss["r2_gain"]["value"]) < 0.02
    # A signal beats a noise control; it does not beat itself, and noise does not beat the signal.
    args = (("hmm",), ("hmm", "z"), names, "test", ec)
    beats = compare(data, good, *args, control=noise)["vs_untrained"]
    same = compare(data, good, *args, control=good)["vs_untrained"]
    loses = compare(data, noise, *args, control=good)["vs_untrained"]
    assert beats["loss_difference"]["p"] < 1e-3 and beats["r2_gain"]["ci95"][0] > 0
    assert same["loss_difference"]["p"] == 0.5 and same["r2_gain"]["value"] == 0
    assert loses["loss_difference"]["p"] > 0.99 and loses["r2_gain"]["ci95"][1] < 0
    with pytest.raises(ValueError):
        compare(data, good, ("hmm",), ("har", "z"), names, "test", ec)


@pytest.mark.parametrize("period", ["val", "test"])
def test_evaluation_smoke(run, period, tmp_path):
    result = evaluate(SMOKE, period, run)
    saved = json.loads((Path(run["output_dir"]) / f"evaluation_{period}.json").read_text())
    assert saved["period"] == period
    assert ("d" in result["nll"]["sim_real"]) == (period == "test")  # transfer series
    assert set(result["volatility_tests"]) == {"hmm", "har"}
    for baseline, tests in result["volatility_tests"].items():
        assert set(tests) >= {"sim_real/r1", "untrained/r3"}
        assert tests["sim_real/r1"]["small"] == [baseline]
        assert tests["sim_real/r1"]["large"] == [baseline, "r1"]
    assert set(result["headline"]["passed"]) == {"hmm", "har"}
    assert ("hmm/r1/transfer" in result["secondary"]) == (period == "test")
    assert {"har/r2", "hmm/r1/bonds", "hmm_refit/r1", "garch/r1"} <= set(result["secondary"])
    assert {"token_hmm_refit", "pooled_token_hmm_em"} <= set(result["nll_vs_sim_real"])
    assert ("d" in result["events"]) == (period == "test")
    for study in result["events"].values():
        assert set(study["timing"]) == {"hmm", "hmm_em", "hmm_refit", "sim_real", "untrained"}
        phases = study["forecast_error_by_phase"]
        assert sum(p["n_days"] for p in phases.values()) > 0
    saved = np.load(Path(run["output_dir"]) / f"trajectories_{period}.npz")
    assert saved["a/sim_real"].shape == (1, len(saved["a/dates"]))
    assert (saved["a/dates"] > ("1989-12-31" if period == "val" else "1999-12-31")).all()
    summary = summarize_market(run["output_dir"], run["output_dir"], period, tmp_path)
    assert summary["headline"] == result["headline"]
    assert set(summary["secondary"]) - set(result["secondary"]) == {
        "hmm/r1/other_architecture",
        "har/r1/other_architecture",
    }


def test_headline_needs_every_test_to_pass():
    def result(p=0.01, low=0.01, control_p=0.01, control_low=0.01):
        control = {"loss_difference": {"p": control_p}, "r2_gain": {"ci95": [control_low, 0.1]}}
        gain = {"clark_west": {"p": p}, "r2_gain": {"ci95": [low, 0.1]}}
        return {"sim_real/r1": {**gain, "vs_untrained": control}}

    good, bad_p, bad_ci = result(), result(p=0.2), result(low=-0.01)
    assert headline({"hmm": good, "har": good})["useful_for_forecasting"]
    for bad in (bad_p, bad_ci):
        verdict = headline({"hmm": good, "har": bad})
        assert verdict["passed"] == {"hmm": True, "har": False}
        assert verdict["improves_on_baseline"] == {"hmm": True, "har": False}
        assert not verdict["useful_for_forecasting"]
    for bad in (result(control_p=0.2), result(control_low=-0.01)):
        verdict = headline({"hmm": good, "har": bad})
        assert verdict["improves_on_baseline"] == {"hmm": True, "har": True}
        assert verdict["passed"] == {"hmm": True, "har": False}


def test_probe_is_fitted_per_series_on_fitting_days_only(run):
    """Each series' own linear map is recovered exactly, and later days cannot influence it."""
    cfg = load_config(SMOKE, run)
    _, data = load_context(cfg, allow_test=True)
    rng = np.random.default_rng(0)
    for d in data.values():
        acts = d.belief @ rng.normal(size=(3, 6))  # a different map for every series
        np.testing.assert_allclose(probe_beliefs(acts, d, [1e-10]), d.belief, atol=1e-5)
        fit = d.days["fit"]
        altered = np.where(fit[:, None], acts, rng.normal(size=acts.shape))
        np.testing.assert_allclose(
            probe_beliefs(altered, d, [0.01, 1.0])[fit], probe_beliefs(acts, d, [0.01, 1.0])[fit]
        )


def test_yearly_refit_uses_only_earlier_years(run):
    cfg = load_config(SMOKE, run)
    panel = load_panel(cfg["data"], allow_test=True)
    token = load_fitted(cfg["baselines"], panel)["a"].token
    s = panel["a"]
    beliefs, nll = yearly_refit(s, token, 1, 0)
    cut = np.datetime64("1994-07-01")
    changed = np.where(s.dates > cut, 3 * s.returns, s.returns)
    other, other_nll = yearly_refit(dataclasses.replace(s, returns=changed), token, 1, 0)
    before = s.dates <= cut
    np.testing.assert_allclose(beliefs[before], other[before])
    np.testing.assert_allclose(nll[before], other_nll[before])
    assert not np.allclose(beliefs[~before], other[~before])


def test_results_are_split_where_the_source_changes(run):
    cfg = load_config(SMOKE, run)
    _, data = load_context(cfg, allow_test=True)
    d = data["a"]
    switch = np.datetime64("2003-01-01")
    d.series = dataclasses.replace(d.series, source=(d.series.dates >= switch).astype(int))
    rng = np.random.default_rng(0)
    seeds = [{n: {"r1": rng.normal(size=(len(x.series), 2))} for n, x in data.items()}]
    readouts = {"sim_real": seeds, "untrained": seeds}
    out = by_source(data, readouts, "test", cfg["evaluate"], {})
    assert set(out) == {f"a/source{v}/{b}" for v in (0, 1) for b in ("hmm", "har")}
    days = [out[f"a/source{v}/hmm"]["clark_west"]["n_dates"] for v in (0, 1)]
    assert sum(days) == d.days["test"].sum()


def test_secondary_tests_need_both_conditions_after_holm():
    def result(p, control_p, low=0.01):
        return {
            "clark_west": {"p": p},
            "r2_gain": {"ci95": [low, 0.1]},
            "vs_untrained": {"loss_difference": {"p": control_p}, "r2_gain": {"ci95": [0.01, 0.1]}},
        }

    out = secondary_verdicts(
        {"good": result(0.001, 0.002), "late": result(0.03, 0.001), "wide": result(0, 0, -0.01)}
    )
    assert out["good"]["passed"] and out["good"]["p"] == 0.002
    assert out["good"]["p_holm"] == pytest.approx(0.004)
    assert out["late"]["passed"] and not out["wide"]["passed"]


def test_power_run(run):
    result = estimate_power(SMOKE, run)
    assert set(result) == {"hmm", "har"}
    assert all(p is None or 0 <= p <= 1 for p in result["hmm"]["pass_rate"]["both"])
