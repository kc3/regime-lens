import json
from pathlib import Path

import numpy as np

from regime_lens.web import SOURCES, payload, to_simplex

ROOT = Path(__file__).parent.parent


def test_probe_outputs_are_moved_onto_the_simplex():
    p = to_simplex(np.array([[0.2, 0.3, 0.5], [-0.1, 0.1, 1.0]]))
    np.testing.assert_allclose(p[0], [0.2, 0.3, 0.5])
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert p[1, 0] == 0


def test_payload_keeps_each_source_with_its_own_timing():
    row = {
        "peak": "2001-01-01", "trough": "2001-01-02", "price_recovery": None, "drawdown": 0.2,
        "price_recovery_delay": None, "calm_delay": None,
    }  # fmt: skip
    episodes = {s: [row | {"entry_delay": k}] for k, s in enumerate(SOURCES)}
    beliefs = {s: np.array([[0.5, 0.25, 0.25]]) for s in SOURCES}
    out = payload(np.array(["2001-01-01"]), beliefs, episodes)
    assert [out["episodes"][0]["timing"][s]["entry"] for s in SOURCES] == [0, 1, 2]
    assert out["beliefs"]["hmm"] == {"volatile": [250], "crisis": [250]}


def test_page_data_matches_the_committed_evaluation():
    """The page shows the evaluated beliefs, and holds no prices or returns."""
    text = (ROOT / "web" / "data.js").read_text()
    data = json.loads(text.removeprefix("window.REGIME_DATA = ").rstrip().rstrip(";"))
    assert set(data) == {"dates", "beliefs", "episodes"}
    saved = np.load(ROOT / "report" / "phase2" / "trajectories_us_market.npz")
    assert data["dates"] == saved["dates"].tolist()
    raw = saved["hmm"][0].astype(float)  # a true posterior, so projection leaves it unchanged
    np.testing.assert_allclose(np.array(data["beliefs"]["hmm"]["crisis"]) / 1000, raw, atol=2e-3)
    for b in data["beliefs"].values():
        assert set(b) == {"volatile", "crisis"}
        total = np.array(b["volatile"]) + np.array(b["crisis"])
        assert total.min() >= 0 and total.max() <= 1001
    report = json.loads((ROOT / "report" / "phase2" / "evaluation_test_gpt.json").read_text())
    timing = report["events"]["us_market"]["timing"]
    for s in SOURCES:
        expected = [(r["entry_delay"], r["calm_delay"]) for r in timing[s]["episodes"]]
        shown = [(e["timing"][s]["entry"], e["timing"][s]["calm"]) for e in data["episodes"]]
        assert shown == expected
