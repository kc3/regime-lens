from pathlib import Path

import numpy as np

from regime_lens.market_figures import make_all

REPORT = Path(__file__).parent.parent / "report" / "phase2"


def test_figures_rebuild_from_committed_results(tmp_path):
    paths = make_all(REPORT, tmp_path)
    assert len(paths) == 3 and all(p.stat().st_size > 10_000 for p in paths)


def test_committed_trajectories_hold_beliefs_only():
    saved = np.load(REPORT / "trajectories_us_market.npz")
    assert set(saved.files) == {"dates", "sim_real", "untrained", "hmm"}
    assert saved["sim_real"].shape == (5, len(saved["dates"]))
