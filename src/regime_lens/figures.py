"""Figures for the report: belief geometry, probe R² by layer, training curve."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

VERTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def to_simplex_xy(eta: np.ndarray) -> np.ndarray:
    return eta @ VERTS


def _triangle(ax) -> None:
    tri = np.vstack([VERTS, VERTS[:1]])
    ax.plot(tri[:, 0], tri[:, 1], color="0.6", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 0.95)
    ax.axis("off")


def _scatter(ax, eta_xy, colors, title) -> None:
    ax.scatter(eta_xy[:, 0], eta_xy[:, 1], c=colors, s=0.15, lw=0, rasterized=True)
    _triangle(ax)
    ax.set_title(title, fontsize=10)


def belief_geometry(run_dir: Path, out: Path, min_position: int = 0) -> None:
    d = np.load(run_dir / "probe_predictions.npz")
    if "enum_beliefs" in d:  # dense: every input sequence the probe was not fitted on
        true, concat, rand = d["enum_beliefs"], d["enum_pred_concat"], d["enum_pred_random"]
        subtitle = f"all {len(true):,} length-{true.shape[1]} sequences not used to fit the probe"
    else:
        true, concat, rand = d["beliefs_test"], d["pred_concat"], d["pred_random"]
        subtitle = f"{len(true):,} held-out sampled sequences"
    true = true[:, min_position:].reshape(-1, 3)
    colors = np.clip(true, 0, 1)
    panels = [
        (true, "Ground truth: Bayesian belief states"),
        (
            concat[:, min_position:].reshape(-1, 3),
            "Transformer residual stream\n(linear probe, all layers)",
        ),
        (rand[:, min_position:].reshape(-1, 3), "Control: untrained network\n(same probe)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (eta, title) in zip(axes, panels, strict=True):
        _scatter(ax, to_simplex_xy(eta), colors, title)
    fig.suptitle(f"Mess3 belief geometry ({subtitle}; colour = true belief as RGB)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def layer_r2(run_dir: Path, out: Path, order: int = 3) -> None:
    """Plain R^2 saturates (a short token window already explains ~99%), so the right panel
    shows the share of the *remaining* belief variance each probe recovers."""
    m = json.loads((run_dir / "probe_metrics.json").read_text())
    names = list(m["probes"].keys())
    ctrl = m["controls"]
    rand_by_layer = ctrl["random_init_by_layer"]
    available = sorted(int(k.split("_")[1]) for k in ctrl["markov_order_beliefs"])
    order = order if order in available else available[-1]
    key = f"order_{order}"
    trained_r2 = [m["probes"][n]["r2"] for n in names]
    rand_r2 = [rand_by_layer.get(f"random_{n}", ctrl["random_init"])["r2"] for n in names]
    trained_bw = [m["probes"][n]["beyond_window_r2"][key] for n in names]
    rand_bw = [
        rand_by_layer.get(f"random_{n}", ctrl["random_init"])["beyond_window_r2"][key]
        for n in names
    ]
    x = np.arange(len(names))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    ax.bar(x - w / 2, trained_r2, w, label="trained", color="#4C72B0")
    ax.bar(x + w / 2, rand_r2, w, label="untrained (same probe)", color="#C44E52")
    win = ctrl["markov_order_beliefs"][key]["r2"]
    ax.axhline(win, color="0.4", ls=":", lw=1, label=f"{order}-token window ({win:.3f})")
    ax.set_xticks(x, names)
    ax.set_ylim(0.75, 1.01)
    ax.set_ylabel("held-out R² (probe → true belief)")
    ax.set_title("Plain R²: saturated — controls score ~0.99 too")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    keep = [i for i, n in enumerate(names) if n != "embed"]  # embed only sees 1 token
    xs = np.arange(len(keep))
    clip = -1.0
    for off, vals, label, color in [
        (-w / 2, trained_bw, "trained", "#4C72B0"),
        (w / 2, rand_bw, "untrained (same probe)", "#C44E52"),
    ]:
        v = np.array([vals[i] for i in keep])
        ax.bar(xs + off, np.maximum(v, clip), w, label=label, color=color)
        for xi, val in zip(xs, v, strict=True):
            y = max(val, clip)
            ax.text(
                xi + off, y + (0.03 if y >= 0 else -0.08), f"{val:.2f}", ha="center", fontsize=7
            )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs, [names[i] for i in keep])
    ax.set_ylim(clip - 0.15, 1.35)
    ax.set_ylabel(f"beyond-{order}-token-window R²")
    ax.set_title(
        f"Share of belief variance a {order}-token window misses\n"
        "that the probe recovers (bars clipped at −1)"
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def training_curve(run_dir: Path, out: Path) -> None:
    m = json.loads((run_dir / "train_metrics.json").read_text())
    kl = json.loads((run_dir / "probe_metrics.json").read_text())["exact_kl_to_optimal"]
    steps = [h["step"] for h in m["history"]]
    gaps = np.maximum([h["paired_gap"] for h in m["history"]], 1e-5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].semilogy(steps, gaps, "o-", ms=3)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss − Bayes loss (nats, same sequences)")
    axes[0].set_title("Training: gap to the Bayes-optimal predictor")
    pos = np.arange(1, len(kl["kl_by_position"]) + 1)
    axes[1].semilogy(pos, np.maximum(kl["kl_by_position"], 1e-7), "o-", ms=3)
    axes[1].set_xlabel("context length (tokens seen)")
    axes[1].set_ylabel("KL(Bayes ‖ model), nats")
    axes[1].set_title(f"Exact KL to Bayes-optimal by position (mean {kl['kl_mean']:.1e})")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def make_all(run_dir: str | Path, out_dir: str | Path) -> list[Path]:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "belief_geometry.png",
        out_dir / "probe_r2_by_layer.png",
        out_dir / "training.png",
    ]
    belief_geometry(run_dir, paths[0])
    layer_r2(run_dir, paths[1])
    training_curve(run_dir, paths[2])
    return paths
