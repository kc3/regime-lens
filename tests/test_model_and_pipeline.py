import json

import numpy as np
import pytest
import torch
import yaml

from regime_lens.models.gpt import GPT, GPTConfig


@pytest.mark.parametrize(
    "extra",
    [{"n_heads": 2}, {"n_heads": 1, "d_head": 4, "act_fn": "relu"}],  # default; paper-style
)
def test_model_is_causal(extra):
    """Changing a future token must not change earlier logits or residuals."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_ctx=8, d_model=16, n_layers=2, d_mlp=32, **extra)).eval()
    a = torch.randint(0, 3, (4, 8))
    b = a.clone()
    b[:, 5:] = (b[:, 5:] + 1) % 3
    la, ra = model(a, cache=True)
    lb, rb = model(b, cache=True)
    torch.testing.assert_close(la[:, :5], lb[:, :5])
    for k in ra:
        torch.testing.assert_close(ra[k][:, :5], rb[k][:, :5])
    assert set(ra) == {"embed", "block0", "block1"}


def test_intervention_changes_output():
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_ctx=4, d_model=8, n_layers=1, n_heads=1, d_mlp=16)).eval()
    x = torch.randint(0, 3, (2, 4))
    base, _ = model(x)
    steered, _ = model(x, interventions={"block0": lambda h: h + 5.0})
    assert not torch.allclose(base, steered)


def test_end_to_end_smoke(tmp_path):
    """Tiny train + probe + figures run in seconds on CPU."""
    from regime_lens.figures import make_all
    from regime_lens.probe import run_probe
    from regime_lens.train import train

    cfg = {
        "seed": 0,
        "output_dir": str(tmp_path / "run"),
        "process": {"name": "mess3", "x": 0.05, "alpha": 0.85},
        "model": {"n_ctx": 6, "d_model": 16, "n_layers": 2, "n_heads": 1, "d_mlp": 32},
        "train": {
            "steps": 30,
            "batch_size": 64,
            "lr": 0.003,
            "weight_decay": 0.0,
            "warmup": 5,
            "eval_every": 10,
            "val_size": 256,
        },
        "probe": {
            "n_seq": 400,
            "test_frac": 0.25,
            "min_position": 0,
            "markov_orders": [1, 2],
            "alphas": [0.01, 1.0],
        },
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run = train(path)
    summary = run_probe(path, run)
    assert set(summary["probes"]) == {"embed", "block0", "block1", "concat"}
    assert np.isfinite(summary["exact_kl_to_optimal"]["kl_mean"])
    assert summary["exact_kl_to_optimal"]["kl_mean"] >= -1e-9
    json.loads((run / "probe_metrics.json").read_text())
    for p in make_all(run, tmp_path / "figs"):
        assert p.exists() and p.stat().st_size > 0


def test_sgd_optimizer_and_constant_schedule():
    from regime_lens.train import lr_at, make_optimizer

    model = GPT(GPTConfig(n_ctx=4, d_model=8, n_layers=1, d_mlp=16))
    opt = make_optimizer(model, {"optimizer": "sgd", "lr": 0.01, "weight_decay": 0.0})
    assert isinstance(opt, torch.optim.SGD)
    assert lr_at(500, 1000, 0.01, 0, "constant") == 0.01
