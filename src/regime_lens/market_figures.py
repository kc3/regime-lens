"""Phase 2 report figures, built only from files committed under ``report/phase2``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "0.45"
ARCHS = {"gpt": ("Transformer", BLUE, "o"), "lstm": ("LSTM", ORANGE, "s")}
READOUTS = {
    "r1": "Regime readout (headline)",
    "r2": "Next-day forecast",
    "r3": "Final-layer activations",
}
BASELINES = {"hmm": "Added to the HMM", "har": "Added to recent volatility"}
MARKETS = {
    "us_market": "US market",
    "us_consumer": "US consumer",
    "us_manufacturing": "US manufacturing",
    "us_hitec": "US high tech",
    "us_health": "US health",
    "us_other": "US other industries",
    "gold_miners": "Gold miners",
    "us_treasury_10y": "US Treasury 10y",
    "gold": "Gold",
    "us_dollar": "US dollar",
    "developed_ex_us": "Developed ex US*",
    "emerging": "Emerging*",
}


def export_trajectories(run: str | Path, out: str | Path, market: str = "us_market") -> Path:
    """Copy one market's daily regime beliefs (no prices or returns) to the report."""
    saved = np.load(Path(run) / "trajectories_test.npz")
    keep = {"dates": saved[f"{market}/dates"]}
    for source in ("sim_real", "untrained", "hmm"):
        keep[source] = saved[f"{market}/{source}"].astype(np.float16)
    path = Path(out) / f"trajectories_{market}.npz"
    np.savez_compressed(path, **keep)
    return path


def gains(results: dict[str, dict], out: Path) -> None:
    """Forecast gain of each readout over the baseline and over the untrained network."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    ticks, labels, y = [], [], 0.0
    for baseline, heading in BASELINES.items():
        axes[0].text(0, y, heading, transform=axes[0].get_yaxis_transform(), fontsize=9,
                     fontweight="bold", va="center", ha="right")  # fmt: skip
        y += 1
        for readout, name in READOUTS.items():
            ticks.append(y)
            labels.append(name)
            for k, (arch, (label, color, marker)) in enumerate(ARCHS.items()):
                t = results[arch]["volatility_tests"][baseline][f"sim_real/{readout}"]
                for ax, g in zip(axes, (t["r2_gain"], t["vs_untrained"]["r2_gain"]), strict=True):
                    at = y + (k - 0.5) * 0.3
                    ax.hlines(at, *g["ci95"], color=color, lw=2)
                    ax.plot(g["value"], at, marker, color=color, ms=7, mec="white",
                            label=label if len(ticks) == 1 else None)  # fmt: skip
            y += 1
        y += 0.4
    for ax, title in zip(
        axes, ("Gain over the baseline", "Gain over an untrained network"), strict=True
    ):
        ax.axvline(0, color="0.3", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Reduction in forecast MSE (95% interval)")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="0.92")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ticks, labels, fontsize=9)
    axes[0].set_ylim(y - 0.6, -0.6)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("20-day volatility forecasts, 2000–2026: what each readout adds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def tracking(result: dict, out: Path) -> None:
    """How much of each market's HMM posterior a linear probe recovers, with its controls."""
    names = list(MARKETS)
    window = [result["window_beliefs_r2"][n]["10"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    y = np.arange(len(names))
    for variant, label, color, marker in (
        ("sim_real", "Trained transformer", BLUE, "o"),
        ("untrained", "Untrained transformer", ORANGE, "s"),
    ):
        for ax, metric in zip(axes, ("r2", "beyond_window_10"), strict=True):
            runs = np.array([[s[n][metric] for n in names] for s in result["probes"][variant]])
            if metric == "beyond_window_10" and variant == "untrained":
                continue  # far below the axis; stated in the title
            ax.hlines(y, runs.min(0), runs.max(0), color=color, lw=2, alpha=0.5)
            ax.plot(runs.mean(0), y, marker, color=color, ms=7, mec="white", label=label)
    axes[0].plot(
        window, y, "D", color=GREY, ms=5, mec="white", label="Last 10 days only (no model)"
    )
    worst = max(s[n]["beyond_window_10"] for s in result["probes"]["untrained"] for n in names)
    axes[0].set_title("R² of the HMM's regime belief", fontsize=10)
    axes[1].set_title(
        f"Beyond-window R² (10 days); untrained: all below −{np.floor(-worst * 10) / 10:.1f}",
        fontsize=10,
    )
    for ax in axes:
        ax.axvline(0, color="0.3", lw=1)
        ax.set_xlabel("Mean over five seeds; line: range")
        ax.grid(color="0.92")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [MARKETS[n] for n in names], fontsize=9)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="lower center")
    fig.suptitle("Regime tracking by market, 2000–2026 (*never used in training)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def declines(result: dict, trajectories: Path, out: Path) -> None:
    """Crisis belief of the network and the HMM through each US decline of at least 20%."""
    saved = np.load(trajectories)
    dates = saved["dates"].astype("datetime64[D]")
    runs, hmm = saved["sim_real"].astype(float), saved["hmm"][0].astype(float)
    rows = result["events"]["us_market"]["timing"]["sim_real"]["episodes"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey=True)
    for ax, e in zip(axes.flat, rows, strict=False):
        peak, trough = (np.searchsorted(dates, np.datetime64(e[k])) for k in ("peak", "trough"))
        length = trough - peak
        span = slice(max(peak - max(length // 6, 15), 0), trough + max(length // 2, 120))
        ax.axvspan(dates[peak], dates[trough], color="0.93", lw=0)
        ax.fill_between(dates[span], runs[:, span].min(0), runs[:, span].max(0), color=BLUE,
                        alpha=0.25, lw=0, label="Transformer, range of 5 seeds")  # fmt: skip
        ax.plot(dates[span], runs[:, span].mean(0), color=BLUE, lw=1.2, label="Transformer, mean")
        ax.plot(dates[span], hmm[span], color=ORANGE, lw=0.9, ls=(0, (3, 2)), label="HMM")
        ax.axhline(0.5, color="0.5", lw=0.8)
        ax.set_title(
            f"{e['peak'][:7]} to {e['trough'][:7]}: −{e['drawdown']:.0%}\n"
            f"first on {e['entry_delay']} days after peak, calm {e['calm_delay']} days after low",
            fontsize=9,
        )
        months = (dates[span][-1] - dates[span][0]).astype(int) / 30
        step = next(k for k in (2, 3, 6, 12) if months / k <= 7)
        # Explicit calendar months: an interval alone can start anywhere in the year.
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, step)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.tick_params(axis="x", labelsize=8)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Crisis-regime belief")
    axes[0, 0].set_ylim(-0.08, 1.15)  # the linear probe is not confined to [0, 1]
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color="0.93"))
    for ax in axes.flat[len(rows) :]:
        ax.axis("off")
    axes.flat[-1].legend(
        handles, [*labels, "Peak to low"], frameon=False, loc="center", fontsize=10
    )
    fig.suptitle(
        "US market declines of 20% or more, 2000–2026 (delays in trading days)", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def make_all(report: str | Path, out_dir: str | Path) -> list[Path]:
    report, out = Path(report), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {a: json.loads((report / f"evaluation_test_{a}.json").read_text()) for a in ARCHS}
    paths = [out / f"{name}.png" for name in ("gains", "tracking", "declines")]
    gains(results, paths[0])
    tracking(results["gpt"], paths[1])
    declines(results["gpt"], report / "trajectories_us_market.npz", paths[2])
    return paths
