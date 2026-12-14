"""Figures for the report: belief geometry, probe R² by layer, training and steering curves."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "0.45"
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


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _is_lstm(run_dir: Path) -> bool:
    path = run_dir / "config.json"
    return path.exists() and _load(path)["model"].get("arch") == "lstm"


def _process_name(run_dir: Path) -> str:
    path = run_dir / "config.json"
    return _load(path)["process"]["name"] if path.exists() else "mess3"


def belief_geometry(run_dir: Path, out: Path, min_position: int = 0) -> None:
    d = np.load(run_dir / "probe_predictions.npz")
    if "enum_beliefs" in d:  # dense: every input sequence the probe was not fitted on
        true, concat, rand = d["enum_beliefs"], d["enum_pred_concat"], d["enum_pred_random"]
        subtitle = f"all {len(true):,} length-{true.shape[1]} sequences not used to fit the probe"
    else:
        true, concat, rand = d["beliefs_test"], d["pred_concat"], d["pred_random"]
        subtitle = f"{len(true):,} held-out sampled sequences"
    regime = _process_name(run_dir) == "regime_hmm"
    if regime:
        min_position = _load(run_dir / "probe_metrics.json")["min_position"]
        subtitle += f", positions ≥ {min_position}"
    trained = "LSTM hidden states" if _is_lstm(run_dir) else "Transformer residual stream"
    true = true[:, min_position:].reshape(-1, 3)
    colors = np.clip(true, 0, 1)
    panels = [
        (true, "Ground truth: Bayesian belief states"),
        (concat[:, min_position:].reshape(-1, 3), f"{trained}\n(linear probe, all layers)"),
        (rand[:, min_position:].reshape(-1, 3), "Control: untrained network\n(same probe)"),
    ]
    if "window_10" in d:
        window = d["window_10"][:, min_position:].reshape(-1, 3)
        panels.append((window, "Control: belief from last 10 tokens\n(no model)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(13 / 3 * len(panels), 5 if regime else 4.6))
    for ax, (eta, title) in zip(axes, panels, strict=True):
        _scatter(ax, to_simplex_xy(eta), colors, title)
        if regime:
            for (x, y), name in zip(VERTS, ["calm", "volatile", "crisis"], strict=True):
                ax.text(x, y + (0.03 if y > 0 else -0.06), name, ha="center", fontsize=8)
    label = "Regime HMM" if regime else "Mess3"
    fig.suptitle(f"{label} belief geometry ({subtitle}; colour = true belief as RGB)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def layer_r2(run_dir: Path, out: Path, order: int = 3) -> None:
    """Left: plain R^2 with the window control. Right: the share of the belief variance the
    window misses that each probe recovers, which is the discriminating metric."""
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
    saturated = win > 0.95
    low = min(0.0, *trained_r2, *rand_r2)
    ax.set_ylim(*((0.75, 1.01) if saturated else (low, 1.3)))
    ax.set_ylabel("held-out R² (probe → true belief)")
    ax.set_title("Plain R²: saturated — controls score ~0.99 too" if saturated else "Plain R²")
    ax.legend(fontsize=8, loc="lower right" if saturated else "upper left")

    ax = axes[1]
    keep = [i for i, n in enumerate(names) if n != "embed"]  # embed only sees 1 token
    xs = np.arange(len(keep))
    clip = -1.0
    ci = {
        "trained": [m["probes"][n].get("beyond_window_r2_ci95", {}).get(key) for n in names],
        "untrained (same probe)": [
            rand_by_layer.get(f"random_{n}", ctrl["random_init"])
            .get("beyond_window_r2_ci95", {})
            .get(key)
            for n in names
        ],
    }
    for off, vals, label, color in [
        (-w / 2, trained_bw, "trained", "#4C72B0"),
        (w / 2, rand_bw, "untrained (same probe)", "#C44E52"),
    ]:
        v = np.array([vals[i] for i in keep])
        ax.bar(xs + off, np.maximum(v, clip), w, label=label, color=color)
        for xi, i in zip(xs, keep, strict=True):
            if ci[label][i] and vals[i] > clip:
                ax.vlines(xi + off, *np.maximum(ci[label][i], clip), color="k", lw=1)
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
    pm = json.loads((run_dir / "probe_metrics.json").read_text())
    kl = pm.get("exact_kl_to_optimal") or pm["mc_kl_to_optimal"]
    mc = kl.get("method") == "monte_carlo"
    steps = [h["step"] for h in m["history"]]
    gaps = np.maximum([h["paired_gap"] for h in m["history"]], 1e-5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].semilogy(steps, gaps, "o-", ms=3)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss − Bayes loss (nats, same sequences)")
    axes[0].set_title("Training: gap to the Bayes-optimal predictor")
    pos = np.arange(1, len(kl["kl_by_position"]) + 1)
    axes[1].semilogy(pos, np.maximum(kl["kl_by_position"], 1e-7), "o-", ms=1.5 if mc else 3)
    if mc:
        band = np.maximum(kl["kl_by_position_ci95"], 1e-7)
        axes[1].fill_between(pos, band[:, 0], band[:, 1], alpha=0.3, lw=0, label="95% CI")
        refs = kl["from_min_position"]
        for name, ls in [("window_5", ":"), ("window_10", "--"), ("window_20", "-.")]:
            if name in refs:
                label = f"optimal on last {name.split('_')[1]} tokens (mean)"
                axes[1].axhline(refs[name]["mean"], color=GREY, lw=1, ls=ls, label=label)
        axes[1].legend(fontsize=7)
    axes[1].set_xlabel("context length (tokens seen)")
    axes[1].set_ylabel("KL(Bayes ‖ model), nats")
    kind, sep = ("Monte Carlo", "\n") if mc else ("Exact", " ")
    axes[1].set_title(f"{kind} KL to Bayes-optimal by position{sep}(mean {kl['kl_mean']:.1e})")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


STEER_STYLE = {
    "pinv": (BLUE, "-", "o", "probe pseudo-inverse"),
    "random_pinv": (BLUE, ":", "o", "random, same norm as pseudo-inverse"),
    "encoder": (ORANGE, "-", "s", "belief → activation regression"),
    "random_encoder": (ORANGE, ":", "s", "random, same norm as regression"),
}


def steering(run_dir: Path, out: Path, target: str = "reachable") -> None:
    """Relative KL (top) and shift slope (bottom) against steering strength, one column a layer."""
    m = _load(run_dir / "steer_metrics.json")
    layers = m["targets"][target]
    fig, axes = plt.subplots(
        2, len(layers), figsize=(3.1 * len(layers), 6.2), sharex=True, sharey="row", squeeze=False
    )
    for col, (layer, r) in enumerate(layers.items()):
        for name, (color, ls, marker, label) in STEER_STYLE.items():
            curve = r[name]["curve"]
            for ax, key in [(axes[0, col], "relative_kl"), (axes[1, col], "shift_slope")]:
                pts = [(c["delta"], c[key]["value"], *c[key]["ci95"]) for c in curve if key in c]
                x, y, lo, hi = np.array(pts).T
                ax.plot(x, y, color=color, ls=ls, marker=marker, ms=4, lw=1.6, label=label)
                ax.fill_between(x, lo, hi, color=color, alpha=0.2, lw=0)
        axes[0, col].axhline(1, color=GREY, lw=0.8)
        axes[1, col].axhline(1, color=GREY, lw=0.8)
        axes[1, col].axhline(0, color=GREY, lw=0.8)
        axes[0, col].set_yscale("log")
        star = " (headline layer)" if layer == m["best_layer"] else ""
        axes[0, col].set_title(f"{layer}{star}", fontsize=10)
        axes[1, col].set_xlabel("steering strength δ")
    axes[0, 0].set_ylabel("KL(theory ‖ steered)\n÷ KL(theory ‖ unsteered)")
    axes[1, 0].set_ylabel("achieved ÷ predicted\nprobability shift")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        f"Steering to {target} beliefs at one position\n"
        f"({m['n_sequences']:,} held-out sequences; bands are 95% CI)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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
    layer_r2(run_dir, paths[1], order=10 if _process_name(run_dir) == "regime_hmm" else 3)
    training_curve(run_dir, paths[2])
    if (run_dir / "steer_metrics.json").exists():
        paths.append(out_dir / "steering.png")
        steering(run_dir, paths[-1])
    return paths
