"""Data for the interactive page in ``web/``: daily regime beliefs for the US market.

Only beliefs, dates and the committed event-study results are exported, never prices or returns.
Nothing is scored here; the networks and probes are those of the frozen Phase 2 evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SOURCES = ("sim_real", "hmm", "untrained")


def to_simplex(beliefs: np.ndarray) -> np.ndarray:
    """Clip and renormalise: a linear probe can leave the simplex slightly."""
    p = np.clip(beliefs, 0.0, None)
    return p / p.sum(-1, keepdims=True)


def payload(dates: np.ndarray, beliefs: dict[str, np.ndarray], episodes: dict[str, list]) -> dict:
    """``beliefs`` holds (n_days, 3) arrays ordered calm, volatile, crisis. Values are per mille."""
    out = {"dates": [str(d) for d in dates], "beliefs": {}, "episodes": []}
    for name, b in beliefs.items():
        p = np.rint(1000 * to_simplex(b)).astype(int)
        # Calm is 1000 minus the other two, so only those are stored.
        out["beliefs"][name] = {"volatile": p[:, 1].tolist(), "crisis": p[:, 2].tolist()}
    for rows in zip(*(episodes[s] for s in SOURCES), strict=True):
        first = rows[0]
        shared = ("peak", "trough", "price_recovery", "drawdown", "price_recovery_delay")
        out["episodes"].append(
            {k: first[k] for k in shared}
            | {
                "timing": {
                    s: {"entry": r["entry_delay"], "calm": r["calm_delay"]}
                    for s, r in zip(SOURCES, rows, strict=True)
                }
            }
        )
    return out


def export(config: str | Path, report: str | Path, out: str | Path, market: str = "us_market"):
    """Write ``out`` (a script defining ``window.REGIME_DATA``, so the page opens from disk)."""
    from regime_lens.config import load_config
    from regime_lens.evaluate_market import load_context, network, network_readouts
    from regime_lens.utils import get_device

    cfg, report = load_config(config), Path(report)
    _, data = load_context(cfg, allow_test=True)
    d = data[market]
    scored = d.token_days["test"]
    beliefs = {"hmm": d.belief[scored]}
    for variant in ("sim_real", "untrained"):
        runs = []
        for seed in cfg["seeds"]:
            model = network(cfg, data, variant, seed, get_device())
            _, _, pred = network_readouts(model, {market: d}, cfg["evaluate"]["alphas"])
            runs.append(pred[market][scored])
        beliefs[variant] = np.mean(runs, axis=0)

    committed = np.load(report / f"trajectories_{market}.npz")
    dates = d.series.dates[scored]
    if not np.array_equal(dates.astype(str), committed["dates"]):
        raise ValueError("dates differ from the committed evaluation")
    for name, b in beliefs.items():
        gap = np.abs(b[:, 2] - committed[name].astype(float).mean(0)).max()
        print(f"{name}: largest difference from the committed crisis belief {gap:.1e}")
        if gap > 2e-3:
            raise ValueError(f"{name}: beliefs differ from the committed evaluation")

    result = json.loads((report / "evaluation_test_gpt.json").read_text())
    timing = result["events"][market]["timing"]
    content = payload(
        dates,
        {s: beliefs[s] for s in SOURCES},
        {s: timing[s]["episodes"] for s in SOURCES},
    )
    Path(out).write_text(f"window.REGIME_DATA = {json.dumps(content, separators=(',', ':'))};\n")
    print(f"wrote {out}")
