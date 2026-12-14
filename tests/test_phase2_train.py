import json
from pathlib import Path

import numpy as np
import pytest
import torch

from regime_lens.baselines.fit import run_baselines
from regime_lens.config import load_config
from regime_lens.data.panel import load_panel, trained
from regime_lens.models import build_model
from regime_lens.processes.mixture import HMMMixture
from regime_lens.processes.regime_hmm import regime_hmm
from regime_lens.train_market import (
    group_weights,
    real_batches,
    rolling_windows,
    run_market_training,
    series_probs,
    validation_nll,
)

SMOKE = Path(__file__).parent.parent / "configs" / "phase2_smoke.yaml"
LSTM = {"arch": "lstm", "n_ctx": 32, "d_model": 16, "n_layers": 2}


def two_processes():
    A = [[0.9, 0.08, 0.02], [0.05, 0.9, 0.05], [0.05, 0.1, 0.85]]
    a = regime_hmm(A, [0, 0, 0], [0.005, 0.01, 0.03], 3, fit_seqs=100)
    b = regime_hmm(A, [0.01, 0, -0.01], [0.01, 0.01, 0.02], 3, fit_seqs=100)
    return a, b


def test_mixture_predictor_matches_direct_bayes():
    a, b = two_processes()
    w = np.array([0.3, 0.7])
    mix = HMMMixture([a, b], w)

    def prob(process, seq):  # P(sequence) by multiplying transition matrices
        v = process.stationary
        for x in seq:
            v = v @ process.T[x]
        return v.sum()

    seq = [0, 2, 2, 1]
    joint = [
        sum(wk * prob(c, [*seq, x]) for wk, c in zip(w, (a, b), strict=True)) for x in range(3)
    ]
    got = mix.optimal_probs(np.array([seq]))[0, -1]
    np.testing.assert_allclose(got, np.array(joint) / sum(joint), atol=1e-12)


def test_rolling_windows_cover_each_day_once_with_enough_context():
    index, keep = rolling_windows(103, 16, 5)
    np.testing.assert_array_equal(index[keep], np.arange(103))
    position = np.tile(np.arange(16), (len(index), 1))[keep]
    assert (position[16:] >= 16 - 5).all()


@pytest.mark.parametrize("arch", ["gpt", "lstm"])
def test_series_probs_do_not_use_the_future(arch):
    torch.manual_seed(0)
    spec = {"arch": arch, "vocab_size": 5, "n_ctx": 16, "d_model": 16, "n_layers": 1}
    model = build_model(spec).eval()
    tokens = np.random.default_rng(0).integers(0, 5, size=80)
    changed = np.r_[tokens[:50], (tokens[50:] + 1) % 5]
    a, b = series_probs(model, tokens, 4), series_probs(model, changed, 4)
    np.testing.assert_allclose(a[:50], b[:50], atol=1e-6)
    assert np.abs(a[50:] - b[50:]).max() > 1e-4


def test_group_weights_and_training_windows():
    panel = trained(load_panel(load_config(SMOKE)["data"]))
    np.testing.assert_allclose(group_weights(panel), [0.25, 0.25, 0.5])
    # Mark every day after training with an impossible token; no batch may contain it.
    for s in panel.values():
        s.tokens[~s.fit_mask] = 99
    data = real_batches(panel, 64, 32, np.random.default_rng(0), "cpu")
    for _ in range(50):
        x, y = next(data)
        assert max(x.max(), y.max()) < 5
        assert torch.equal(x[:, 1:], y[:, :-1])


def test_validation_nll_scores_only_validation_days():
    panel = trained(load_panel(load_config(SMOKE)["data"]))

    class Uniform(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.cfg = type("C", (), {"n_ctx": 32})

        def forward(self, t):
            return torch.zeros(*t.shape, 5) + self.p, {}

    for v in validation_nll(Uniform(), panel).values():
        assert v == pytest.approx(np.log(5))


@pytest.mark.parametrize("arch", ["gpt", "lstm"])
def test_smoke_training_runs_and_resumes(tmp_path, arch):
    over = {"output_dir": str(tmp_path / "runs"), "baselines": str(tmp_path / "base")}
    if arch == "lstm":
        over["model"] = LSTM
    run_baselines(load_config(SMOKE)["data"], tmp_path / "base")
    root = run_market_training(SMOKE, over)
    chosen = json.loads((root / "selection.json").read_text())
    assert len(chosen["real"]["grid"]) == 2
    stamps = {p: p.stat().st_mtime_ns for p in root.rglob("model.pt")}
    assert len(stamps) == 1 + 4 + 2  # sim, two grids of two, two final variants
    run_market_training(SMOKE, over)
    assert stamps == {p: p.stat().st_mtime_ns for p in root.rglob("model.pt")}
