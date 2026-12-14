import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from regime_lens.seeds import CONFIGS, across_seeds, compare, find_runs, headline, holm

REPORT = Path(__file__).parent.parent / "report"


def test_intervals_and_comparisons():
    x = np.array([1.0, 2.0, 3.0])
    s = across_seeds(x)
    assert s["mean"] == pytest.approx(2.0)
    assert s["ci95"][1] - 2.0 == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)
    assert across_seeds(np.array([1.0, 100.0]), log=True)["mean"] == pytest.approx(10.0)
    c = compare(np.array([1.0, 1.1, 0.9]), np.array([10.0, 11.0, 9.0]), log=True)
    assert c["estimate"] == pytest.approx(0.1, rel=0.02)
    assert c["ci95"][0] < 0.1 < c["ci95"][1] and c["p"] < 1e-3


def test_holm_adjustment():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_headline_matches_committed_summary():
    summary = json.loads((REPORT / "figures/phase1_summary/summary.json").read_text())
    for cfg in CONFIGS:
        h, s = headline(REPORT / cfg), summary[cfg]
        assert h["kl"] == s["kl_from_min_position"]["model"]["mean"]
        assert h["r2_minus_window"] == s["concat_decoding"]["r2_minus_window"]
        steer = s["steering_at_delta_1"]
        assert h["steer_pinv"] == steer["pinv"]["relative_kl"]["value"]
        assert h["steer_regression"] == steer["encoder"]["relative_kl"]["value"]


def test_analysis_uses_only_seeds_complete_for_every_config(tmp_path):
    for cfg in CONFIGS:
        shutil.copytree(REPORT / cfg, tmp_path / cfg)
        for seed in (1, 2):
            if (cfg, seed) != ("phase1_b9", 2):
                shutil.copytree(REPORT / cfg, tmp_path / "phase1_seeds" / f"{cfg}_s{seed}")
    runs = find_runs(tmp_path)
    assert all(list(r) == [0, 1] for r in runs.values())  # b7 must not pick up b7_lstm runs
    assert runs["phase1_b7"][1].name == "phase1_b7_s1"
