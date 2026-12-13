"""Cross-run comparison of committed Phase 1 metrics: one table (JSON) and one figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from regime_lens.figures import BLUE, GREY, ORANGE

ORDER = "order_10"


def summarize_run(report_dir: Path) -> dict:
    """Headline metrics of one run, read from its committed report directory."""
    train, probe, steer = (
        json.loads((report_dir / f"{k}_metrics.json").read_text())
        for k in ("train", "probe", "steer")
    )
    ctrl = probe["controls"]
    window = ctrl["markov_order_beliefs"][ORDER]["r2"]
    best = steer["best_layer"]

    def decoding(m: dict) -> dict:
        return {
            "r2": m["r2"],
            "r2_minus_window": m["r2"] - window,
            "beyond_window_r2": m["beyond_window_r2"],
            "beyond_window_r2_ci95": m["beyond_window_r2_ci95"],
        }

    curve = steer["targets"]["reachable"][best]
    at_one = {
        name: {k: c[k] for k in ("relative_kl", "shift_slope")}
        for name in ("pinv", "random_pinv", "encoder", "random_encoder")
        for c in curve[name]["curve"]
        if c["delta"] == 1
    }
    return {
        "n_params": train["n_params"],
        "optimal_loss": train["optimal_loss"],
        "paired_gap": train["final_paired_gap"],
        "kl_from_min_position": probe["mc_kl_to_optimal"]["from_min_position"],
        "window_r2": {k: v["r2"] for k, v in ctrl["markov_order_beliefs"].items()},
        "shuffled_r2": ctrl["shuffled_targets"]["r2"],
        "best_layer": best,
        "best_layer_decoding": decoding(probe["probes"][best]),
        "concat_decoding": decoding(probe["probes"]["concat"]),
        "untrained_concat_decoding": decoding(ctrl["random_init"]),
        "steering_at_delta_1": at_one,
    }


def _points(ax, rows, label, color, marker, offset, filled=True) -> None:
    v, ci = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    x = np.arange(len(rows)) + offset
    ax.errorbar(
        x, v, yerr=np.maximum([v - ci[:, 0], ci[:, 1] - v], 0), fmt=marker, ms=6, color=color,
        mfc=color if filled else "white", capsize=2, lw=1.2, label=label,
    )  # fmt: skip


def summarize(report_dirs: list[str | Path], out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = {Path(d).name: summarize_run(Path(d)) for d in report_dirs}
    names = [n.removeprefix("phase1_").replace("_", "\n") for n in runs]
    rows = list(runs.values())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for key, label, color, marker, off, filled in [
        ("concat_decoding", "trained, all layers", BLUE, "o", -0.15, True),
        ("best_layer_decoding", "trained, best layer", BLUE, "o", 0.0, False),
        ("untrained_concat_decoding", "untrained, all layers", "#C44E52", "s", 0.15, True),
    ]:
        pts = [(r[key]["beyond_window_r2"][ORDER], r[key]["beyond_window_r2_ci95"][ORDER])
               for r in rows]  # fmt: skip
        _points(ax, pts, label, color, marker, off, filled)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("beyond-window R² (10 tokens)")
    ax.set_title("Belief decoding", fontsize=10)

    ax = axes[1]
    for key, label, color, marker, off in [
        ("model", "model", BLUE, "o", -0.1),
        ("window_20", "optimal on last 20 tokens", GREY, "^", 0.0),
        ("window_10", "optimal on last 10 tokens", GREY, "v", 0.1),
    ]:
        pts = [(r["kl_from_min_position"][key]["mean"], r["kl_from_min_position"][key]["ci95"])
               for r in rows]  # fmt: skip
        _points(ax, pts, label, color, marker, off)
    ax.set_yscale("log")
    ax.set_ylabel("KL(Bayes ‖ predictor), nats/token")
    ax.set_title("Predictive optimality (Monte Carlo)", fontsize=10)

    ax = axes[2]
    for key, label, color, marker, off, filled in [
        ("pinv", "probe pseudo-inverse", BLUE, "o", -0.2, True),
        ("random_pinv", "random, same norm", BLUE, "o", -0.1, False),
        ("encoder", "belief → activation regression", ORANGE, "s", 0.1, True),
        ("random_encoder", "random, same norm", ORANGE, "s", 0.2, False),
    ]:
        pts = [(r["steering_at_delta_1"][key]["relative_kl"]["value"],
                r["steering_at_delta_1"][key]["relative_kl"]["ci95"]) for r in rows]  # fmt: skip
        _points(ax, pts, label, color, marker, off, filled)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("KL(target ‖ steered) ÷ KL(target ‖ unsteered)")
    ax.set_title("Steering at δ = 1, best layer", fontsize=10)

    for ax in axes:
        ax.set_xticks(range(len(names)), names)
        ax.margins(x=0.1)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    paths = [out_dir / "summary.png", out_dir / "summary.json"]
    fig.savefig(paths[0], dpi=200)
    plt.close(fig)
    paths[1].write_text(json.dumps(runs, indent=2))
    return paths
