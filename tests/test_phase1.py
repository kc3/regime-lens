import json
from pathlib import Path

import numpy as np
import pytest
import torch

from regime_lens.metrics import mc_kl_to_optimal, mc_optimal_loss, mean_ci, ratio_ci
from regime_lens.models import build_model
from regime_lens.probe import exact_kl_to_optimal, fit_probe, linear_maps
from regime_lens.processes.mess3 import mess3
from regime_lens.steer import run_at

SMOKE = Path(__file__).parent.parent / "configs" / "phase1_smoke.yaml"
LSTM_OVERRIDES = {"model": {"arch": "lstm", "n_ctx": 32, "d_model": 16, "n_layers": 2}}


def tiny(arch: str, vocab=3, n_ctx=8):
    torch.manual_seed(0)
    spec = {"arch": arch, "vocab_size": vocab, "n_ctx": n_ctx, "d_model": 16, "n_layers": 2}
    return build_model(spec).eval()


def within(ci, value, slack=1.75):
    """``value`` lies in the 95% CI widened by ``slack``; fixed seeds make this deterministic."""
    low, high = np.asarray(ci)[..., 0], np.asarray(ci)[..., 1]
    half = (high - low) / 2 * slack
    return np.all(np.abs(value - (low + high) / 2) <= half + 1e-12)


def test_mc_optimal_loss_covers_exact():
    proc = mess3()
    mc = mc_optimal_loss(proc, 7, 20_000, np.random.default_rng(0))
    exact = proc.optimal_loss_by_position(8)[1:]
    assert within(mc["by_position_ci95"], exact)
    assert mc["mean_ci95"][0] <= exact.mean() <= mc["mean_ci95"][1]


def test_mc_kl_covers_exact():
    proc, model = mess3(), tiny("gpt", n_ctx=7)
    exact = exact_kl_to_optimal(model, proc)
    mc = mc_kl_to_optimal(model, proc, 20_000, np.random.default_rng(0), window_orders=[1, 7])
    assert mc["kl_mean_ci95"][0] <= exact["kl_mean"] <= mc["kl_mean_ci95"][1]
    assert within(mc["kl_by_position_ci95"], np.array(exact["kl_by_position"]))
    refs = mc["from_min_position"]
    assert refs["window_7"]["mean"] == pytest.approx(0, abs=1e-12)  # the window is the context
    assert 0 < refs["window_1"]["mean"] < refs["no_context"]["mean"]


def test_confidence_interval_coverage():
    rng = np.random.default_rng(0)
    hits_mean = hits_ratio = 0
    for i in range(200):
        den = rng.exponential(size=400)
        num = 0.5 * den + rng.normal(0, 0.2, size=400)
        low, high = mean_ci(den)["ci95"]
        hits_mean += low <= 1.0 <= high
        low, high = ratio_ci(num, den, n_boot=200, seed=i)["ci95"]
        hits_ratio += low <= 0.5 <= high
    assert 178 <= hits_mean <= 200 and 178 <= hits_ratio <= 200


def test_lstm_causal_and_steerable():
    model = tiny("lstm")
    a = torch.randint(0, 3, (4, 8))
    b = a.clone()
    b[:, 5:] = (b[:, 5:] + 1) % 3
    la, ra = model(a, cache=True)
    lb, rb = model(b, cache=True)
    torch.testing.assert_close(la[:, :5], lb[:, :5])
    assert set(ra) == {"embed", "lstm0", "lstm1"}
    for k in ra:
        torch.testing.assert_close(ra[k][:, :5], rb[k][:, :5])
    steered, _ = model(a, interventions={"lstm0": lambda h: h + 5.0})
    assert not torch.allclose(la, steered)


@pytest.mark.parametrize("arch,layer", [("gpt", "block0"), ("lstm", "lstm0")])
def test_steering_moves_probe_reading_to_target(arch, layer):
    """delta = 1 along pinv(W) makes the probe read the target; a zero shift changes nothing."""
    proc, model = mess3(), tiny(arch)
    tokens, beliefs = proc.sample(300, 8, np.random.default_rng(0))
    pos = np.random.default_rng(1).integers(2, 8, size=300)
    probs, acts = run_at(model, tokens, pos)
    with torch.no_grad():
        H = model(torch.from_numpy(tokens), cache=True)[1][layer].numpy()
    probe = fit_probe(layer, H, beliefs, H, beliefs, [1e-4]).model
    maps = linear_maps(probe, H, beliefs)
    read = acts[layer] @ maps["W"].T + maps["b"]
    np.testing.assert_allclose(read, probe.predict(acts[layer]), atol=1e-5)

    target = np.random.default_rng(2).dirichlet(np.ones(3), size=300)
    shift = (target - read) @ np.linalg.pinv(maps["W"], rcond=1e-6).T
    steered, acts2 = run_at(model, tokens, pos, layer, shift)
    np.testing.assert_allclose(acts2[layer] @ maps["W"].T + maps["b"], target, atol=1e-4)
    assert np.abs(steered - probs).max() > 1e-6
    unchanged, _ = run_at(model, tokens, pos, layer, np.zeros_like(shift))
    np.testing.assert_array_equal(unchanged, probs)


def test_steering_touches_one_position_only():
    from regime_lens.steer import add_at

    h = torch.zeros(3, 5, 4)
    out = add_at(torch.tensor([0, 2, 4]), torch.ones(3, 4))(h)
    assert out.sum() == 12 and h.sum() == 0
    for i, p in enumerate([0, 2, 4]):
        assert (out[i, p] == 1).all()


@pytest.mark.parametrize("overrides", [{}, LSTM_OVERRIDES], ids=["gpt", "lstm"])
def test_phase1_smoke(tmp_path, overrides):
    from regime_lens.figures import make_all
    from regime_lens.probe import run_probe
    from regime_lens.steer import run_steer
    from regime_lens.summarize import summarize
    from regime_lens.train import train

    overrides = {**overrides, "output_dir": str(tmp_path / "run")}
    run = train(SMOKE, overrides)
    probe = run_probe(SMOKE, run, overrides)
    kl = probe["mc_kl_to_optimal"]
    assert kl["method"] == "monte_carlo" and kl["kl_mean_ci95"][0] <= kl["kl_mean"]
    for m in [*probe["probes"].values(), probe["controls"]["random_init"]]:
        low, high = m["beyond_window_r2_ci95"]["order_10"]
        assert low <= m["beyond_window_r2"]["order_10"] <= high
    steer = run_steer(SMOKE, run, overrides)
    for layers in steer["targets"].values():
        for r in layers.values():
            for name in ("pinv", "random_pinv", "encoder", "random_encoder"):
                first = r[name]["curve"][0]
                assert first["delta"] == 0 and first["relative_kl"]["value"] == pytest.approx(1)
    paths = make_all(run, tmp_path / "figs")
    assert {p.name for p in paths} >= {"belief_geometry.png", "steering.png"}
    assert all(p.stat().st_size > 0 for p in paths)
    figure, table = summarize([run], tmp_path / "summary")
    assert figure.stat().st_size > 0
    assert json.loads(table.read_text())["run"]["steering_at_delta_1"].keys() >= {"pinv"}
