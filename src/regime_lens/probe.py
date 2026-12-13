"""Linear probes from residual-stream activations to exact belief states, with controls.

Controls (see docs/DESIGN.md §5–6):
  * random-init network — same architecture, untrained: is the geometry just architecture?
  * Markov-order-n beliefs — how much of the true belief a short token window already
    determines. A probe only counts as evidence of belief tracking if it beats this ceiling.
  * shuffled targets — probe fitted to permuted beliefs; must score ~0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from regime_lens.config import build_process, load_config
from regime_lens.metrics import mc_kl_to_optimal, metrics_method, ratio_ci
from regime_lens.processes.hmm import HMMProcess, markov_order_beliefs
from regime_lens.train import load_model
from regime_lens.utils import get_device, set_seed


@torch.no_grad()
def collect_residuals(
    model, tokens: np.ndarray, batch_size: int = 4096, positions: np.ndarray | None = None
) -> dict:
    """Activations per layer plus all layers concatenated, each (n_seq, n_positions, d).

    ``positions`` (n_seq, k) keeps only those positions of each sequence, which bounds memory
    for long contexts; by default every position is kept.
    """
    device = next(model.parameters()).device
    chunks: dict[str, list[np.ndarray]] = {}
    for i in range(0, len(tokens), batch_size):
        t = torch.from_numpy(tokens[i : i + batch_size]).to(device)
        _, resid = model(t, cache=True)
        for name, act in resid.items():
            if positions is not None:
                idx = torch.from_numpy(positions[i : i + batch_size]).to(device)
                act = act.gather(1, idx[..., None].expand(-1, -1, act.shape[-1]))
            chunks.setdefault(name, []).append(act.float().cpu().numpy())
    out = {k: np.concatenate(v) for k, v in chunks.items()}
    out["concat"] = np.concatenate(list(out.values()), -1)
    return out


def belief_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p = np.clip(y_pred, 1e-6, None)
    p = p / p.sum(-1, keepdims=True)
    q = np.clip(y_true, 1e-12, None)
    kl = (q * (np.log(q) - np.log(p))).sum(-1)
    return {
        "r2": float(r2_score(y_true, y_pred, multioutput="variance_weighted")),
        "rmse": float(np.sqrt(((y_true - y_pred) ** 2).mean())),
        "kl": float(kl.mean()),
    }


def beyond_window_r2(y_true: np.ndarray, y_pred: np.ndarray, y_window: np.ndarray) -> float:
    """Fraction of the belief variance *not* explained by an n-token window that the probe recovers.

    1 - sum ||eta - probe||^2 / sum ||eta - eta_window||^2. Plain R^2 saturates on Mess3 because a
    3-token window already explains ~99% of belief variance; this metric isolates the remainder,
    which only a model tracking beliefs over longer context can capture.
    """
    denom = ((y_true - y_window) ** 2).sum()
    return float(1.0 - ((y_true - y_pred) ** 2).sum() / denom) if denom > 0 else float("nan")


@dataclass
class ProbeResult:
    name: str
    metrics: dict
    pred_test: np.ndarray  # (n_test, L, S)
    alpha: float
    model: object = None  # fitted sklearn pipeline


def fit_probe(name, X_train, Y_train, X_test, Y_test, alphas, min_pos=0) -> ProbeResult:
    """Fit on (n, l, d) training activations and score (n_test, L, d) from ``min_pos`` on."""
    n_test, L, D = X_test.shape
    S = Y_test.shape[-1]
    sl = slice(min_pos, None)
    probe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    probe.fit(X_train.reshape(-1, D), Y_train.reshape(-1, S))
    pred = probe.predict(X_test.reshape(-1, D)).reshape(n_test, L, S)
    m = belief_metrics(Y_test[:, sl].reshape(-1, S), pred[:, sl].reshape(-1, S))
    m["r2_by_position"] = [
        float(r2_score(Y_test[:, t], pred[:, t], multioutput="variance_weighted"))
        if Y_test[:, t].var(0).sum() > 1e-12
        else float("nan")
        for t in range(L)
    ]
    return ProbeResult(name, m, pred, float(probe[-1].alpha_), probe)


def linear_maps(probe, X_train: np.ndarray, Y_train: np.ndarray) -> dict[str, np.ndarray]:
    """Affine maps between raw activations and beliefs, used by the steering test.

    ``W, b``: the fitted probe with its standardisation folded in, eta_hat = W h + b.
    ``M``: least-squares map from beliefs to activations (the direction in which activations
    actually vary with the belief, as opposed to the direction the probe reads).
    """
    scaler, ridge = probe[0], probe[-1]
    W = ridge.coef_ / scaler.scale_
    b = ridge.intercept_ - W @ scaler.mean_
    X = X_train.reshape(-1, X_train.shape[-1]).astype(np.float64)
    Y = Y_train.reshape(-1, Y_train.shape[-1])
    # Beliefs sum to one, so they span K - 1 directions: use a pseudo-inverse.
    M = (np.linalg.pinv(Y - Y.mean(0), rcond=1e-8) @ (X - X.mean(0))).T
    return {"W": W, "b": b, "M": M}


@torch.no_grad()
def predict_enumerated(model, probe, tokens: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Apply a fitted concat-layer probe to many sequences without holding all activations."""
    out = []
    for i in range(0, len(tokens), batch_size):
        acts = collect_residuals(model, tokens[i : i + batch_size])["concat"]
        b, L, D = acts.shape
        out.append(probe.predict(acts.reshape(-1, D)).reshape(b, L, -1).astype(np.float32))
    return np.concatenate(out)


@torch.no_grad()
def exact_kl_to_optimal(model, process: HMMProcess) -> dict:
    """Expected KL(Bayes-optimal || model) per position, computed exactly by enumeration."""
    L = model.cfg.n_ctx
    tokens, probs, beliefs = process.enumerate_sequences(L)
    device = next(model.parameters()).device
    kls = np.zeros(L)
    for i in range(0, len(tokens), 8192):
        t = torch.from_numpy(tokens[i : i + 8192]).to(device)
        logits, _ = model(t)
        logq = torch.log_softmax(logits.double(), -1).cpu().numpy()
        p = process.next_token_probs(beliefs[i : i + 8192])
        kl = (p * (np.log(np.clip(p, 1e-300, None)) - logq)).sum(-1)  # (b, L)
        kls += (probs[i : i + 8192, None] * kl).sum(0)
    return {"kl_by_position": kls.tolist(), "kl_mean": float(kls.mean())}


def run_probe(
    config_path: str | Path, run_dir: str | Path | None = None, overrides: dict | None = None
) -> dict:
    cfg = load_config(config_path, overrides)
    run_dir = Path(run_dir or cfg["output_dir"])
    pc = cfg["probe"]
    set_seed(cfg["seed"])
    device = get_device()
    process = build_process(cfg["process"])
    model = load_model(run_dir, device).to(device)
    L = model.cfg.n_ctx

    rng = np.random.default_rng(cfg["seed"] + 123)
    tokens, beliefs = process.sample(pc["n_seq"], L, rng)
    perm = rng.permutation(pc["n_seq"])
    n_test = int(pc["test_frac"] * pc["n_seq"])
    test_idx, train_idx = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    min_pos = pc["min_position"]
    alphas = pc["alphas"]
    S = process.n_states
    method = metrics_method(cfg)

    # Training positions: all from min_pos on, or a random subset per sequence (long contexts).
    per_seq = pc.get("positions_per_seq")
    if per_seq:
        pos_rng = np.random.default_rng(cfg["seed"] + 456)
        offsets = pos_rng.random((len(train_idx), L - min_pos)).argsort(1)[:, :per_seq]
        train_pos = np.sort(offsets + min_pos, axis=1)
    else:
        train_pos = np.broadcast_to(np.arange(min_pos, L), (len(train_idx), L - min_pos)).copy()
    batch_size = pc.get("batch_size", 4096)
    Y_test = beliefs[test_idx]

    def at_train_pos(Y: np.ndarray) -> np.ndarray:
        return np.take_along_axis(Y, train_pos[..., None], axis=1)

    def activations(m) -> tuple[dict, dict]:
        return (
            collect_residuals(m, tokens[train_idx], batch_size, train_pos),
            collect_residuals(m, tokens[test_idx], batch_size),
        )

    Y_train = at_train_pos(beliefs[train_idx])
    results: dict[str, ProbeResult] = {}
    acts_train, acts_test = activations(model)
    maps = {}
    for name, X in acts_train.items():
        results[name] = fit_probe(name, X, Y_train, acts_test[name], Y_test, alphas, min_pos)
        if name != "concat":
            fitted = linear_maps(results[name].model, X, Y_train)
            maps |= {f"{name}/{k}": v for k, v in fitted.items()}
        print(
            f"{name:>8s}  R2={results[name].metrics['r2']:.4f}  "
            f"RMSE={results[name].metrics['rmse']:.4f}"
        )
    np.savez(run_dir / "probe_maps.npz", **maps)

    # --- controls
    Y_shuffled = at_train_pos(beliefs[rng.permutation(train_idx)])
    shuf = fit_probe(
        "shuffled", acts_train["concat"], Y_shuffled, acts_test["concat"], Y_test, alphas, min_pos
    )
    shuf.metrics.pop("r2_by_position")
    del acts_train, acts_test
    set_seed(cfg["seed"] + 999)
    rand_model = type(model)(model.cfg).to(device).eval()
    rand_train, rand_test = activations(rand_model)
    rand_fits = {
        name: fit_probe(name, X, Y_train, rand_test[name], Y_test, alphas, min_pos)
        for name, X in rand_train.items()
    }
    del rand_train, rand_test
    rand = rand_fits.pop("concat")
    # Matched-dimension random control: every single layer of the untrained network.
    rand_layers = {f"random_{name}": r for name, r in rand_fits.items()}
    markov = {}
    for order in pc["markov_orders"]:
        mb = markov_order_beliefs(process, tokens[test_idx], order)
        markov[f"order_{order}"] = belief_metrics(
            Y_test[:, min_pos:].reshape(-1, process.n_states),
            mb[:, min_pos:].reshape(-1, process.n_states),
        )

    # Beyond-window R^2 for every probe and the random controls, scored only at positions
    # where the model has seen more than `order` tokens (elsewhere the window is exact).
    window_beliefs = {
        o: markov_order_beliefs(process, tokens[test_idx], o) for o in pc["markov_orders"]
    }

    def beyond(pred: np.ndarray) -> tuple[dict, dict]:
        value, ci = {}, {}
        for o, wb in window_beliefs.items():
            sl = slice(max(o, min_pos), None)
            y, p, w = Y_test[:, sl], pred[:, sl], wb[:, sl]
            value[f"order_{o}"] = beyond_window_r2(
                y.reshape(-1, S), p.reshape(-1, S), w.reshape(-1, S)
            )
            if method == "monte_carlo":
                sse, sse_w = ((y - p) ** 2).sum((1, 2)), ((y - w) ** 2).sum((1, 2))
                low, high = ratio_ci(sse, sse_w)["ci95"]
                ci[f"order_{o}"] = [1 - high, 1 - low]
        return value, ci

    for r in [*results.values(), rand, *rand_layers.values()]:
        r.metrics["beyond_window_r2"], ci = beyond(r.pred_test)
        if ci:
            r.metrics["beyond_window_r2_ci95"] = ci

    print(f"random-init R2={rand.metrics['r2']:.4f}  shuffled R2={shuf.metrics['r2']:.4f}")
    for name, r in {**results, "random_concat": rand, **rand_layers}.items():  # disjoint keys
        bw = r.metrics["beyond_window_r2"]
        print(f"{name:>14s}  beyond-window R2: " + "  ".join(f"{k}={v:.3f}" for k, v in bw.items()))
    for k, v in markov.items():
        print(f"markov {k}: R2={v['r2']:.4f}")

    arrays = {}
    if method == "exact":
        kl_key, kl = "exact_kl_to_optimal", exact_kl_to_optimal(model, process)
        print(f"exact KL(optimal || model) = {kl['kl_mean']:.5f} nats/token")

        # Dense view for the figure: every possible input sequence the probe was not fitted on.
        # (The paper's Figure 5 likewise plots the full set of reachable belief states.)
        enum_tokens, _, enum_beliefs = process.enumerate_sequences(L)
        seen = {t.tobytes() for t in tokens[train_idx]}
        held_out = np.array([t.tobytes() not in seen for t in enum_tokens])
        enum_tokens, enum_beliefs = enum_tokens[held_out], enum_beliefs[held_out]
        arrays = {
            "enum_beliefs": enum_beliefs.astype(np.float32),
            "enum_pred_concat": predict_enumerated(model, results["concat"].model, enum_tokens),
            "enum_pred_random": predict_enumerated(rand_model, rand.model, enum_tokens),
        }
        print(f"dense held-out view: {held_out.sum():,} of {len(held_out):,} sequences")
    else:
        kl_key = "mc_kl_to_optimal"
        kl = mc_kl_to_optimal(
            model,
            process,
            cfg["metrics"]["n_seq"],
            np.random.default_rng(30_000),
            window_orders=pc["markov_orders"],
            min_position=min_pos,
        )
        low, high = kl["kl_mean_ci95"]
        print(
            f"Monte Carlo KL(optimal || model) = {kl['kl_mean']:.2e} nats/token "
            f"(95% CI {low:.2e} to {high:.2e}, {kl['n_sequences']} sequences)"
        )
        arrays = {
            f"window_{o}": wb.astype(np.float32) for o, wb in window_beliefs.items() if o == 10
        }

    best = max((r for k, r in results.items()), key=lambda r: r.metrics["r2"])
    summary = {
        "probes": {k: {**r.metrics, "alpha": r.alpha} for k, r in results.items()},
        "best_probe": best.name,
        "controls": {
            "random_init": rand.metrics,
            "random_init_by_layer": {k: r.metrics for k, r in rand_layers.items()},
            "shuffled_targets": shuf.metrics,
            "markov_order_beliefs": markov,
        },
        kl_key: kl,
        "n_test_sequences": int(n_test),
        "min_position": min_pos,
    }
    (run_dir / "probe_metrics.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        run_dir / "probe_predictions.npz",
        beliefs_test=Y_test,
        pred_best=best.pred_test,
        pred_concat=results["concat"].pred_test,
        pred_random=rand.pred_test,
        best_name=best.name,
        **arrays,
    )
    return summary
