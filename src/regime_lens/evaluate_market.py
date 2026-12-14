"""Phase 2 evaluation: next-token prediction, belief probes and the H4 volatility test.

The same code scores the validation period (used while building the analysis) and the test period
(``period="test"``, run once after the analysis is frozen). Everything fitted here uses fitting-
period days only. Penalties of the pooled volatility regressions are chosen on validation days.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

from regime_lens import events
from regime_lens import forecast as F
from regime_lens.baselines import hmm as H
from regime_lens.baselines.fit import (
    FittedHMMs,
    load_fitted,
    load_pooled,
    token_nll,
    yearly_refit,
)
from regime_lens.baselines.garch import fit_garch
from regime_lens.config import load_config
from regime_lens.data.panel import MarketSeries, load_panel, load_spec
from regime_lens.models import build_model
from regime_lens.power import daily_moments, power_curve
from regime_lens.probe import belief_metrics, beyond_window_r2, collect_residuals
from regime_lens.processes.hmm import markov_order_beliefs
from regime_lens.train import load_model
from regime_lens.train_market import group_weights, rolling_windows
from regime_lens.utils import get_device, set_seed

VARIANTS = ("sim", "real", "sim_real")


@dataclass
class SeriesData:
    """One series with everything that does not depend on a network. Arrays have one row per day."""

    series: MarketSeries
    target: np.ndarray  # standardised forward log volatility
    days: dict[str, np.ndarray]  # forecast-day masks: fit, val, test
    token_days: dict[str, np.ndarray]  # masks of the days whose token is scored
    belief: np.ndarray  # token-HMM filtered posterior: the probe target
    moments: np.ndarray  # mean squared return per bin, relative to the fitting-period variance
    features: dict[str, np.ndarray] = field(default_factory=dict)
    nll: dict[str, np.ndarray] = field(default_factory=dict)


def _next_token_nll(probs: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """NLL of each day's token given the distribution predicted the day before (day 0: NaN)."""
    p = probs[np.arange(len(tokens) - 1), tokens[1:]]
    return np.r_[np.nan, -np.log(np.maximum(p, 1e-12))]


def prepare(
    panel: dict[str, MarketSeries], hmms: dict[str, FittedHMMs], spec: dict, burn_in: int
) -> dict[str, SeriesData]:
    out = {}
    for name, s in panel.items():
        f, r, fit = hmms[name], s.returns, s.fit_mask
        ready = np.arange(len(s)) >= burn_in
        after_val = s.dates > np.datetime64(spec["val_end"])
        periods = {"fit": fit, "val": ~fit & ~after_val, "test": after_val}
        y = F.forward_log_vol(r)
        days = {k: F.target_days(m) & ready for k, m in periods.items()}
        ref = y[days["fit"]]
        moments = H.bin_second_moment(r[fit], s.tokens[fit], s.n_bins)
        garch = fit_garch(r[fit])
        base = np.bincount(s.tokens[fit], minlength=s.n_bins) / fit.sum()
        em = H.filter_tokens(f.token_em, s.tokens)
        belief = H.filter_tokens(f.token, s.tokens)
        d = SeriesData(
            series=s,
            target=(y - ref.mean()) / ref.std(),
            days=days,
            token_days={k: m & ready for k, m in periods.items()},
            belief=belief,
            moments=moments / r[fit].var(),
        )
        # One belief column is redundant (they sum to one); the calm state is dropped.
        har = F.har_features(r, floor=0.01 * r[fit].std())
        d.features = {
            "hmm": belief[:, 1:],
            "hmm_em": em[:, 1:],
            "hmm_returns": H.filter_returns(f.gaussian, r)[:, 1:],
            "har": (har - ref.mean()) / ref.std(),
            "garch": ((0.5 * np.log(garch.mean_variance(r, F.HORIZON)) - ref.mean()) / ref.std())[
                :, None
            ],
        }
        d.nll = {
            "frequencies": -np.log(base[s.tokens]),
            "token_hmm": _next_token_nll(f.token.next_token_probs(belief), s.tokens),
            "token_hmm_em": _next_token_nll(f.token_em.next_token_probs(em), s.tokens),
            "garch": _next_token_nll(garch.bin_probs(r, s.tokenizer.edges), s.tokens),
        }
        out[name] = d
    return out


# ------------------------------------------------------------------------------- networks
@torch.no_grad()
def daily_activations(model, tokens: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Activations of every layer and next-token probabilities, one row per day."""
    n_ctx = model.cfg.n_ctx
    index, keep = rolling_windows(len(tokens), n_ctx, n_ctx // 4)
    device, acts, probs = next(model.parameters()).device, {}, []
    for i in range(0, len(index), 256):
        window, mask = tokens[index[i : i + 256]], keep[i : i + 256]
        for name, a in collect_residuals(model, window, 256).items():
            acts.setdefault(name, []).append(a[mask])
        logits, _ = model(torch.from_numpy(window).to(device))
        probs.append(torch.softmax(logits.double(), -1).cpu().numpy()[mask])
    return {k: np.concatenate(v) for k, v in acts.items()}, np.concatenate(probs)


def _stack(data: dict, names: list[str], period: str, get) -> np.ndarray:
    return np.concatenate([get(data[n])[data[n].days[period]] for n in names])


def day_weights(data: dict, names: list[str], period: str) -> np.ndarray:
    """Equal weight per group, then per series, then per day."""
    by_series = group_weights({n: data[n].series for n in names})
    counts = [int(data[n].days[period].sum()) for n in names]
    return np.concatenate([np.full(c, w / c) for w, c in zip(by_series, counts, strict=True)])


def trained_names(data: dict) -> list[str]:
    return [n for n, d in data.items() if d.series.role == "trained"]


def probe_beliefs(acts: np.ndarray, d: SeriesData, alphas: list[float], shuffle_seed=None):
    """Ridge probe from activations to one series' HMM posterior, predicted for every day.

    Each series has its own probe because each has its own HMM: the same three labels stand for
    different dynamics and bin distributions, which one shared linear map cannot reproduce. Only
    fitting-period days are used; the penalty is chosen on their last fifth, then all are refitted.
    """
    X, days = acts.astype(np.float64), np.flatnonzero(d.days["fit"])
    Y = d.belief[days]
    if shuffle_seed is not None:
        Y = Y[np.random.default_rng(shuffle_seed).permutation(len(Y))]
    X_fit, w, k = X[days], np.ones(len(days)), int(0.8 * len(days))
    chosen = F.fit_ridge(X_fit[:k], Y[:k], w[:k], X_fit[k:], Y[k:], w[k:], alphas).alpha
    return F.fit_ridge(X_fit, Y, w, X_fit, Y, w, [chosen]).predict(X)


def network_readouts(model, data: dict[str, SeriesData], alphas: list[float], shuffle_seed=None):
    """Probe the network for the token-HMM posterior and build the three H4 readouts.

    Returns per-series features (``r1`` probe beliefs, ``r2`` implied log variance, ``r3``
    final-layer activations), per-series next-token NLL and the probes' predictions.
    """
    features, nll, pred = {}, {}, {}
    for name, d in data.items():
        layers, probs = daily_activations(model, d.series.tokens)
        final = layers[model.layer_names(model.cfg.n_layers)[-1]]
        features[name] = {
            "r2": np.log(probs @ d.moments)[:, None],
            "r3": final.astype(np.float64),
        }
        nll[name] = _next_token_nll(probs, d.series.tokens)
        pred[name] = probe_beliefs(layers["concat"], d, alphas, shuffle_seed)
        features[name]["r1"] = pred[name][:, 1:]
    return features, nll, pred


def probe_scores(data: dict, pred: dict, windows: dict, period: str) -> dict:
    """R^2 and beyond-window R^2 per series on the scored days."""
    out = {}
    for n, d in data.items():
        m = d.token_days[period]
        if not m.any():
            continue
        scores = {"r2": belief_metrics(d.belief[m], pred[n][m])["r2"]}
        for order, beliefs in windows[n].items():
            scores[f"beyond_window_{order}"] = beyond_window_r2(d.belief[m], pred[n][m], beliefs[m])
        out[n] = scores
    return out


# ---------------------------------------------------------------------------- comparisons
def _design(d: SeriesData, extra: dict, blocks: tuple[str, ...]) -> np.ndarray:
    return np.hstack([extra[b] if b in extra else d.features[b] for b in blocks])


def forecast(data: dict, extra: dict, blocks: tuple[str, ...], alphas: list[float]) -> dict:
    """Pooled ridge on the trained series; daily forecasts for every series."""
    names = trained_names(data)
    X = {n: _design(d, extra.get(n, {}), blocks) for n, d in data.items()}

    def gather(period):
        rows = np.concatenate([X[n][data[n].days[period]] for n in names])
        return (
            rows,
            _stack(data, names, period, lambda d: d.target),
            day_weights(data, names, period),
        )

    model = F.fit_ridge(*gather("fit"), *gather("val"), alphas)
    return {n: model.predict(x) for n, x in X.items()}


def compare(
    data: dict,
    seeds: list[dict],
    small: tuple[str, ...],
    large: tuple[str, ...],
    names: list[str],
    period: str,
    ec: dict,
    control: list[dict] | None = None,
    cache: dict | None = None,
) -> dict:
    """Does adding a readout to ``small`` improve the 20-day volatility forecast?

    ``small`` must be nested in ``large``. Losses are averaged over seeds, series and groups
    for each date before testing. With ``control`` (the same readouts from untrained networks), the
    large model is also compared with the large model built on those. Neither is nested in the
    other, so the daily loss difference is tested directly, one-sided. ``cache`` keeps forecasts
    between calls that share readouts but score different series.
    """
    if not set(small) < set(large):
        raise ValueError("small model must be nested in the large one")
    names = [n for n in names if data[n].days[period].any()]
    cache = {} if cache is None else cache

    def predict(extra, blocks):
        key = (id(extra) if extra else None, blocks)
        if key not in cache:
            cache[key] = forecast(data, extra, blocks, ec["alphas"])
        return cache[key]

    base = predict({}, small)
    cw = {n: 0.0 for n in names}
    loss = {n: 0.0 for n in names}
    for extra in seeds:
        big = predict(extra, large)
        for n in names:
            m = data[n].days[period]
            y, a, b = data[n].target[m], base[n][m], big[n][m]
            cw[n] = cw[n] + F.clark_west(y, a, b) / len(seeds)
            loss[n] = loss[n] + (y - b) ** 2 / len(seeds)
    dates = [data[n].series.dates[data[n].days[period]] for n in names]
    groups = [data[n].series.group for n in names]
    small_loss = [(data[n].target - base[n])[data[n].days[period]] ** 2 for n in names]
    _, cw_day = F.by_date(dates, list(cw.values()), groups)
    _, a_day = F.by_date(dates, small_loss, groups)
    _, b_day = F.by_date(dates, list(loss.values()), groups)
    result = {
        "small": list(small),
        "large": list(large),
        "series": names,
        "clark_west": F.mean_test(cw_day, ec["lags"]),
        "r2_gain": F.r2_gain(a_day, b_day, ec["block"], ec["n_boot"]),
        "mse_small": float(a_day.mean()),
        "mse_large": float(b_day.mean()),
    }
    if control is not None:
        c_loss = {n: 0.0 for n in names}
        for extra in control:
            big = predict(extra, large)
            for n in names:
                error = (data[n].target - big[n])[data[n].days[period]]
                c_loss[n] = c_loss[n] + error**2 / len(control)
        _, c_day = F.by_date(dates, list(c_loss.values()), groups)
        result["vs_untrained"] = {
            "loss_difference": F.mean_test(c_day - b_day, ec["lags"]),
            "r2_gain": F.r2_gain(c_day, b_day, ec["block"], ec["n_boot"]),
            "mse_untrained": float(c_day.mean()),
        }
    return result


def headline(tests: dict[str, dict], readout: str = "sim_real/r1") -> dict:
    """Verdicts for the pre-specified headline tests, one per baseline.

    A test passes if (1) the one-sided Clark-West p is below 0.05 and the 95% interval of the R^2
    gain over the baseline lies above zero, and (2) the same holds for the loss difference and R^2
    gain over the same model built on untrained networks. Condition 1 is also reported alone. The
    network is called useful for forecasting only if every test passes; since all are required, no
    multiplicity correction is needed.
    """
    improves, passed = {}, {}
    for baseline, results in tests.items():
        t = results[readout]
        c = t["vs_untrained"]
        improves[baseline] = bool(t["clark_west"]["p"] < 0.05 and t["r2_gain"]["ci95"][0] > 0)
        beats_control = c["loss_difference"]["p"] < 0.05 and c["r2_gain"]["ci95"][0] > 0
        passed[baseline] = bool(improves[baseline] and beats_control)
    return {
        "readout": readout,
        "improves_on_baseline": improves,
        "passed": passed,
        "useful_for_forecasting": all(passed.values()),
    }


def secondary_specs(data: dict) -> dict[str, tuple[str, str, list[str]]]:
    """The pre-specified secondary tests: name -> (baseline, readout, series), ``sim_real`` only."""
    core = trained_names(data)
    specs = {}
    for b in ("hmm", "har"):
        specs[f"{b}/r2"] = (b, "r2", core)
        specs[f"{b}/r3"] = (b, "r3", core)
        specs[f"{b}/r1/transfer"] = (b, "r1", [n for n in data if n not in core])
        if "us_market" in data:
            specs[f"{b}/r1/us_market"] = (b, "r1", ["us_market"])
        for g in dict.fromkeys(data[n].series.group for n in core):
            specs[f"{b}/r1/{g}"] = (b, "r1", [n for n in core if data[n].series.group == g])
    for b in ("hmm_em", "hmm_refit", "hmm_returns", "garch"):
        specs[f"{b}/r1"] = (b, "r1", core)
    return specs


def secondary_verdicts(tests: dict[str, dict]) -> dict:
    """Holm-adjusted verdicts. A test's p-value is the larger of its two conditions' p-values,
    because both have to hold; both 95% intervals must also lie above zero."""
    p = {
        k: max(t["clark_west"]["p"], t["vs_untrained"]["loss_difference"]["p"])
        for k, t in tests.items()
    }
    adjusted = F.holm(p)
    return {
        k: {
            "p": p[k],
            "p_holm": adjusted[k],
            "r2_gain": t["r2_gain"],
            "r2_gain_vs_untrained": t["vs_untrained"]["r2_gain"],
            "passed": bool(
                adjusted[k] < 0.05
                and t["r2_gain"]["ci95"][0] > 0
                and t["vs_untrained"]["r2_gain"]["ci95"][0] > 0
            ),
        }
        for k, t in tests.items()
    }


def summarize_market(main: str | Path, other: str | Path, period: str, out: str | Path) -> dict:
    """Headline verdict of the main architecture and the secondary family, which also holds the
    other architecture's versions of the two headline tests."""
    a, b = (json.loads((Path(p) / f"evaluation_{period}.json").read_text()) for p in (main, other))
    family = dict(a["secondary"])
    for baseline, tests in b["volatility_tests"].items():
        family[f"{baseline}/r1/other_architecture"] = tests["sim_real/r1"]
    nll = a["nll_vs_sim_real"]
    adjusted = F.holm({k: v["p"] for k, v in nll.items()})
    result = {
        "period": period,
        "headline": a["headline"],
        "secondary": secondary_verdicts(family),
        "nll": {k: {**v, "p_holm": adjusted[k]} for k, v in nll.items()},
        "by_source": a["by_source"],
        "events": {"main": a["events"], "other_architecture": b["events"]},
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{period}.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out / f'summary_{period}.json'}")
    return result


def compare_nll(data: dict, a: dict, b: dict, names: list[str], period: str, ec: dict) -> dict:
    """Daily NLL of ``b`` minus ``a`` (positive: ``a`` predicts better); Diebold-Mariano test."""
    names = [n for n in names if data[n].token_days[period].any()]
    dates = [data[n].series.dates[data[n].token_days[period]] for n in names]
    diff = [(b[n] - a[n])[data[n].token_days[period]] for n in names]
    _, day = F.by_date(dates, diff, [data[n].series.group for n in names])
    return F.mean_test(day, ec["lags"], "two-sided")


def mean_loss(data: dict, forecasts: dict, names: list[str], period: str) -> float:
    names = [n for n in names if data[n].days[period].any()]
    dates = [data[n].series.dates[data[n].days[period]] for n in names]
    loss = [(data[n].target - forecasts[n])[data[n].days[period]] ** 2 for n in names]
    return float(F.by_date(dates, loss, [data[n].series.group for n in names])[1].mean())


def by_source(data: dict, readouts: dict, period: str, ec: dict, cache: dict) -> dict:
    """Headline comparisons on each part of a series whose data source changes within ``period``
    (descriptive): a result that holds in only one part may reflect the source."""
    out = {}
    for n in trained_names(data):
        d = data[n]
        source = d.series.source
        if source is None:
            continue
        parts = [v for v in np.unique(source) if (d.days[period] & (source == v)).any()]
        if len(parts) < 2:
            continue
        for v in parts:
            key = f"{period}/source{v}"
            d.days[key] = d.days[period] & (source == v)
            for b in ec["baselines"]:
                out[f"{n}/source{v}/{b}"] = compare(
                    data,
                    readouts["sim_real"],
                    (b,),
                    (b, "r1"),
                    [n],
                    key,
                    ec,
                    control=readouts["untrained"],
                    cache=cache,
                )
    return out


def event_study(data: dict, readouts: dict, period: str, ec: dict) -> tuple[dict, dict]:
    """Declines and recoveries of every series scored in ``period`` (descriptive, see events.py),
    and the daily regime beliefs behind them."""
    blocks = [(b, *r) for b in ec["baselines"] for r in ((), ("r1",), ("r2",))]
    forecasts = {
        "+".join(b): [
            forecast(data, extra, b, ec["alphas"])
            for extra in (readouts["sim_real"] if len(b) > 1 else [{}])
        ]
        for b in blocks
    }
    out, trajectories = {}, {}
    for n, d in data.items():
        scored = d.token_days[period]
        if not scored.any():
            continue
        # The last belief column is the most volatile regime.
        beliefs = {b: [d.features[b][:, -1]] for b in ("hmm", "hmm_em", "hmm_refit")}
        for variant in ("sim_real", "untrained"):
            beliefs[variant] = [seed[n]["r1"][:, -1] for seed in readouts[variant]]
        out[n] = events.study(
            d.series.dates,
            d.series.returns,
            beliefs,
            scored,
            d.days[period],
            d.target,
            {k: [f[n] for f in runs] for k, runs in forecasts.items()},
        )
        trajectories[f"{n}/dates"] = d.series.dates[scored].astype(str)
        for k, runs in beliefs.items():
            trajectories[f"{n}/{k}"] = np.array(runs, dtype=np.float32)[:, scored]
    return out, trajectories


def load_context(cfg: dict, allow_test: bool) -> tuple[dict, dict[str, SeriesData]]:
    spec = load_spec(cfg["data"]) if isinstance(cfg["data"], str) else cfg["data"]
    panel = load_panel(spec, allow_test=allow_test)
    hmms = load_fitted(cfg["baselines"], panel)
    data = prepare(panel, hmms, spec, burn_in=cfg["model"]["n_ctx"])
    pooled = load_pooled(cfg["baselines"])
    refits = Parallel(n_jobs=-1)(
        delayed(yearly_refit)(
            s, hmms[n].token, cfg["evaluate"]["refit_starts"], spec["hmm"]["seed"]
        )
        for n, s in panel.items()
    )
    for (n, s), (beliefs, nll) in zip(panel.items(), refits, strict=True):
        data[n].features["hmm_refit"] = beliefs[:, 1:]
        data[n].nll["token_hmm_refit"] = nll
        data[n].nll["pooled_token_hmm_em"] = token_nll(pooled, s.tokens)
    return hmms, data


def network(cfg: dict, data: dict, variant: str, seed: int, device):
    """A trained network, or the untrained control of the same architecture."""
    if variant != "untrained":
        return load_model(Path(cfg["output_dir"]) / f"{variant}_s{seed}", device).to(device)
    set_seed(seed + 999)
    vocab = data[trained_names(data)[0]].series.n_bins
    return build_model({"vocab_size": vocab, **cfg["model"]}).to(device).eval()


def estimate_power(config: str | Path, overrides: dict | None = None) -> dict:
    """Power of both headline tests on a test period of the configured length."""
    cfg = load_config(config, overrides)
    ec, pc, root, device = cfg["evaluate"], cfg["power"], Path(cfg["output_dir"]), get_device()
    _, data = load_context(cfg, allow_test=False)
    names = trained_names(data)
    runs = {
        v: [
            network_readouts(network(cfg, data, v, seed, device), data, ec["alphas"])[0]
            for seed in cfg["seeds"]
        ]
        for v in ("sim_real", "untrained")
    }
    since = np.datetime64(str(pc["source_start"]))
    mask = {n: (d.days["fit"] | d.days["val"]) & (d.series.dates >= since) for n, d in data.items()}
    result = {}
    for b in ec["baselines"]:
        small = forecast(data, {}, (b,), ec["alphas"])
        big = {v: [forecast(data, x, (b, "r1"), ec["alphas"]) for x in r] for v, r in runs.items()}
        moments = daily_moments(data, small, big["sim_real"], big["untrained"], names, mask)
        result[b] = power_curve(moments, pc["test_days"], ec, pc)
        print(b, result[b]["detectable_gain_80pct"])
    (root / "power.json").write_text(json.dumps(result, indent=2))
    return result


def evaluate(config: str | Path, period: str = "val", overrides: dict | None = None) -> dict:
    """Score every variant and seed of one architecture on ``period``."""
    if period not in ("val", "test"):
        raise ValueError(f"unknown period {period!r}")
    cfg = load_config(config, overrides)
    ec, root, device = cfg["evaluate"], Path(cfg["output_dir"]), get_device()
    hmms, data = load_context(cfg, allow_test=period == "test")
    core = trained_names(data)
    windows = {
        n: {
            o: markov_order_beliefs(hmms[n].token, d.series.tokens[None], o)[0]
            for o in ec["window_orders"]
        }
        for n, d in data.items()
    }

    readouts, nll, probes = {}, {}, {}
    for variant in (*VARIANTS, "untrained"):
        for seed in cfg["seeds"]:
            model = network(cfg, data, variant, seed, device)
            features, seed_nll, pred = network_readouts(model, data, ec["alphas"])
            readouts.setdefault(variant, []).append(features)
            nll.setdefault(variant, []).append(seed_nll)
            probes.setdefault(variant, []).append(probe_scores(data, pred, windows, period))
            if variant == "sim_real":
                _, _, shuffled = network_readouts(model, data, ec["alphas"], shuffle_seed=seed)
                probes.setdefault("shuffled_targets", []).append(
                    probe_scores(data, shuffled, windows, period)
                )
        print(f"{variant}: readouts done")

    mean_nll = {
        v: {n: np.mean([s[n] for s in runs], axis=0) for n in data} for v, runs in nll.items()
    }
    for b in data[core[0]].nll:
        mean_nll[b] = {n: d.nll[b] for n, d in data.items()}

    def nll_level(values: dict) -> dict:
        return {
            n: float(values[n][d.token_days[period]].mean())
            for n, d in data.items()
            if d.token_days[period].any()
        }

    forecasts = {
        "+".join(blocks): mean_loss(data, forecast(data, {}, blocks, ec["alphas"]), core, period)
        for blocks in ((b,) for b in data[core[0]].features)
    }
    cache: dict = {}
    tests = {
        b: {
            f"{variant}/{r}": compare(
                data,
                runs,
                (b,),
                (b, r),
                core,
                period,
                ec,
                control=None if variant == "untrained" else readouts["untrained"],
                cache=cache,
            )
            for variant, runs in readouts.items()
            for r in ("r1", "r2", "r3")
        }
        for b in ec["baselines"]
    }
    secondary = {
        name: compare(
            data,
            readouts["sim_real"],
            (b,),
            (b, r),
            names,
            period,
            ec,
            control=readouts["untrained"],
            cache=cache,
        )
        for name, (b, r, names) in secondary_specs(data).items()
        if any(data[n].days[period].any() for n in names)
    }
    episodes, trajectories = event_study(data, readouts, period, ec)
    np.savez_compressed(root / f"trajectories_{period}.npz", **trajectories)
    result = {
        "period": period,
        "nll": {k: nll_level(v) for k, v in mean_nll.items()},
        "nll_vs_sim_real": {
            k: compare_nll(data, mean_nll["sim_real"], v, core, period, ec)
            for k, v in mean_nll.items()
            if k != "sim_real"
        },
        "probes": probes,
        "window_beliefs_r2": {
            n: {
                str(o): belief_metrics(d.belief[m], w[m])["r2"]
                for o, w in windows[n].items()
            }
            for n, d in data.items()
            if (m := d.token_days[period]).any()
        },
        "volatility_mse_baselines": forecasts,
        "headline": headline(tests),
        "volatility_tests": tests,
        "secondary": secondary,
        "by_source": by_source(data, readouts, period, ec, cache),
        "events": episodes,
    }  # fmt: skip
    out = root / f"evaluation_{period}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    return result
