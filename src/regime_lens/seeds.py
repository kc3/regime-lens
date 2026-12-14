"""Variation of the Phase 1 headline metrics across training seeds.

Each seed changes the initialisation, the training sequences and the sequences used to fit and
score the probes. The process (including the tokenizer) and the sequences used for the KL and
steering estimates are the same for every seed. Intervals treat a training run as the unit of
replication, unlike the per-run intervals, which cover evaluation sampling only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from regime_lens.figures import BLUE, GREY, ORANGE

CONFIGS = ["phase1_b5", "phase1_b7", "phase1_b9", "phase1_b7_lstm"]
LOG_METRICS = ("kl", "kl_fraction", "steer_regression", "steer_regression_preceding")
# Fixed before the additional seeds were run: (metric, config a, config b).
COMPARISONS = [
    ("kl", "phase1_b7_lstm", "phase1_b7"),
    ("beyond_window_r2", "phase1_b7_lstm", "phase1_b7"),
    ("steer_regression", "phase1_b7_lstm", "phase1_b7"),
    *[
        (metric, a, b)
        for metric in ("kl_fraction", "beyond_window_r2", "steer_regression")
        for a, b in [
            ("phase1_b5", "phase1_b7"),
            ("phase1_b7", "phase1_b9"),
            ("phase1_b5", "phase1_b9"),
        ]
    ],
]


def headline(run_dir: Path) -> dict[str, float]:
    """Scalar metrics of one run. Steering values are relative KL at delta = 1."""
    probe, steer = (
        json.loads((run_dir / f"{k}_metrics.json").read_text()) for k in ("probe", "steer")
    )
    kl = probe["mc_kl_to_optimal"]["from_min_position"]
    ctrl = probe["controls"]
    layers = steer["targets"]["reachable"]
    final, preceding = list(layers)[-1], list(layers)[-2]

    def relative_kl(layer: str, direction: str) -> float:
        curve = layers[layer][direction]["curve"]
        return next(c["relative_kl"]["value"] for c in curve if c["delta"] == 1)

    concat = probe["probes"]["concat"]
    return {
        "kl": kl["model"]["mean"],
        # Share of the information available from context that the model fails to use.
        "kl_fraction": kl["model"]["mean"] / kl["no_context"]["mean"],
        "r2_minus_window": concat["r2"] - ctrl["markov_order_beliefs"]["order_10"]["r2"],
        "beyond_window_r2": concat["beyond_window_r2"]["order_10"],
        "beyond_window_r2_untrained": ctrl["random_init"]["beyond_window_r2"]["order_10"],
        "steer_pinv": relative_kl(final, "pinv"),
        "steer_regression": relative_kl(final, "encoder"),
        "steer_random": relative_kl(final, "random_encoder"),
        "steer_regression_preceding": relative_kl(preceding, "encoder"),
        "steer_random_preceding": relative_kl(preceding, "random_encoder"),
    }


def across_seeds(x: np.ndarray, log: bool = False) -> dict:
    """Mean and 95% t-interval over runs; geometric mean and interval when ``log``."""
    y = np.log(x) if log else np.asarray(x, dtype=float)
    half = stats.t.ppf(0.975, len(y) - 1) * y.std(ddof=1) / np.sqrt(len(y))
    out = np.array([y.mean(), y.mean() - half, y.mean() + half])
    out = np.exp(out) if log else out
    return {
        "mean": float(out[0]),
        "ci95": out[1:].tolist(),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "values": np.asarray(x).tolist(),
        "scale": "log" if log else "linear",
    }


def compare(a: np.ndarray, b: np.ndarray, log: bool = False) -> dict:
    """Welch interval and p-value for a - b, or for the ratio a / b when ``log``."""
    u, v = (np.log(a), np.log(b)) if log else (np.asarray(a), np.asarray(b))
    test = stats.ttest_ind(u, v, equal_var=False)
    ci = test.confidence_interval(0.95)
    est = np.array([u.mean() - v.mean(), ci.low, ci.high])
    est = np.exp(est) if log else est
    return {
        "effect": "ratio" if log else "difference",
        "estimate": float(est[0]),
        "ci95": est[1:].tolist(),
        "p": float(test.pvalue),
    }


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values."""
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate(np.asarray(p)[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out.tolist()


def find_runs(report: Path) -> dict[str, dict[int, Path]]:
    """Seed 0 is the original run; further seeds live in ``phase1_seeds/<config>_s<seed>``."""
    runs = {}
    for cfg in CONFIGS:
        runs[cfg] = {0: report / cfg}
        for d in (report / "phase1_seeds").glob(f"{cfg}_s[0-9]*"):
            if (d / "steer_metrics.json").exists():
                runs[cfg][int(d.name.rsplit("_s", 1)[1])] = d
    # Only seeds completed by every configuration, so no configuration has extra draws.
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    return {cfg: {s: r[s] for s in common} for cfg, r in runs.items()}


def analyse(report: str | Path, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    runs = find_runs(Path(report))
    seeds = list(runs[CONFIGS[0]])
    if len(seeds) < 2:
        raise ValueError("need at least two seeds completed by every configuration")
    rows = {cfg: [headline(d) for d in r.values()] for cfg, r in runs.items()}
    values = {cfg: {m: np.array([row[m] for row in rs]) for m in rs[0]} for cfg, rs in rows.items()}
    comparisons = [
        {"metric": m, "a": a, "b": b, **compare(values[a][m], values[b][m], m in LOG_METRICS)}
        for m, a, b in COMPARISONS
    ]
    for c, p in zip(comparisons, holm([c["p"] for c in comparisons]), strict=True):
        c["p_holm"] = p
    result = {
        "seeds": seeds,
        "metrics": {
            cfg: {m: across_seeds(x, m in LOG_METRICS) for m, x in ms.items()}
            for cfg, ms in values.items()
        },
        "comparisons": comparisons,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "seeds.json", out_dir / "seeds.png"]
    paths[0].write_text(json.dumps(result, indent=2))
    _figure(result, paths[1])
    return paths


def _figure(result: dict, out: Path) -> None:
    names = ["B = 5", "B = 7", "B = 9", "B = 7\nLSTM"]
    panels = [
        ("KL(Bayes ‖ model), nats/token", True, [("kl", "model", BLUE, "o")]),
        (
            "beyond-window R² (10 tokens), all layers",
            False,
            [("beyond_window_r2", "trained", BLUE, "o")],
        ),
        (
            "relative KL to target at δ = 1, final layer",
            True,
            [
                ("steer_pinv", "probe pseudo-inverse", BLUE, "o"),
                ("steer_random", "random, norm matched to regression", GREY, "^"),
                ("steer_regression", "belief → activation regression", ORANGE, "s"),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (ylabel, log, series) in zip(axes, panels, strict=True):
        for k, (metric, label, color, marker) in enumerate(series):
            offset = (k - (len(series) - 1) / 2) * 0.22
            for i, cfg in enumerate(CONFIGS):
                m = result["metrics"][cfg][metric]
                x = i + offset
                n = len(m["values"])
                jitter = np.linspace(-0.05, 0.05, n)
                ax.scatter(x + jitter, m["values"], s=14, color=color, alpha=0.45, lw=0)
                ax.vlines(x, *m["ci95"], color=color, lw=1.5)
                ax.plot(x, m["mean"], marker, color=color, ms=7, label=label if i == 0 else None)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel(ylabel)
        if len(series) > 1:
            ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    n = len(result["seeds"])
    fig.suptitle(
        f"{n} training seeds: individual runs (small), mean and 95% t-interval", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
