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
from regime_lens.models.gpt import GPT, GPTConfig
from regime_lens.processes.hmm import HMMProcess, markov_order_beliefs
from regime_lens.train import load_model
from regime_lens.utils import get_device, set_seed


@torch.no_grad()
def collect_residuals(model: GPT, tokens: np.ndarray, batch_size: int = 4096) -> dict:
    device = next(model.parameters()).device
    chunks: dict[str, list[np.ndarray]] = {}
    for i in range(0, len(tokens), batch_size):
        t = torch.from_numpy(tokens[i : i + batch_size]).to(device)
        _, resid = model(t, cache=True)
        for name, act in resid.items():
            chunks.setdefault(name, []).append(act.float().cpu().numpy())
    out = {k: np.concatenate(v) for k, v in chunks.items()}
    out["concat"] = np.concatenate([out[k] for k in GPT.layer_names(model.cfg.n_layers)], -1)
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


def fit_probe(name, X, Y, train_idx, test_idx, alphas, min_pos=0) -> ProbeResult:
    n, L, D = X.shape
    S = Y.shape[-1]
    sl = slice(min_pos, None)
    Xtr = X[train_idx][:, sl].reshape(-1, D)
    Ytr = Y[train_idx][:, sl].reshape(-1, S)
    probe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    probe.fit(Xtr, Ytr)
    pred = probe.predict(X[test_idx].reshape(-1, D)).reshape(len(test_idx), L, S)
    m = belief_metrics(Y[test_idx][:, sl].reshape(-1, S), pred[:, sl].reshape(-1, S))
    m["r2_by_position"] = [
        float(r2_score(Y[test_idx][:, t], pred[:, t], multioutput="variance_weighted"))
        if Y[test_idx][:, t].var(0).sum() > 1e-12
        else float("nan")
        for t in range(L)
    ]
    return ProbeResult(name, m, pred, float(probe[-1].alpha_), probe)


@torch.no_grad()
def predict_enumerated(model: GPT, probe, tokens: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Apply a fitted concat-layer probe to many sequences without holding all activations."""
    out = []
    for i in range(0, len(tokens), batch_size):
        acts = collect_residuals(model, tokens[i : i + batch_size])["concat"]
        b, L, D = acts.shape
        out.append(probe.predict(acts.reshape(-1, D)).reshape(b, L, -1).astype(np.float32))
    return np.concatenate(out)


@torch.no_grad()
def exact_kl_to_optimal(model: GPT, process: HMMProcess) -> dict:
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


def run_probe(config_path: str | Path, run_dir: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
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

    results: dict[str, ProbeResult] = {}
    acts = collect_residuals(model, tokens)
    for name, X in acts.items():
        results[name] = fit_probe(name, X, beliefs, train_idx, test_idx, alphas, min_pos)
        print(
            f"{name:>8s}  R2={results[name].metrics['r2']:.4f}  "
            f"RMSE={results[name].metrics['rmse']:.4f}"
        )

    # --- controls
    set_seed(cfg["seed"] + 999)
    rand_model = GPT(GPTConfig(**model.cfg.to_dict())).to(device).eval()
    rand_acts = collect_residuals(rand_model, tokens)
    rand = fit_probe(
        "random_init", rand_acts["concat"], beliefs, train_idx, test_idx, alphas, min_pos
    )
    shuffled_beliefs = beliefs.copy()
    shuffled_beliefs[train_idx] = beliefs[rng.permutation(train_idx)]
    shuf = fit_probe(
        "shuffled", acts["concat"], shuffled_beliefs, train_idx, test_idx, alphas, min_pos
    )
    shuf.metrics = belief_metrics(
        beliefs[test_idx][:, min_pos:].reshape(-1, process.n_states),
        shuf.pred_test[:, min_pos:].reshape(-1, process.n_states),
    )
    markov = {}
    for order in pc["markov_orders"]:
        mb = markov_order_beliefs(process, tokens[test_idx], order)
        markov[f"order_{order}"] = belief_metrics(
            beliefs[test_idx][:, min_pos:].reshape(-1, process.n_states),
            mb[:, min_pos:].reshape(-1, process.n_states),
        )
    # Matched-dimension random control: best single layer of the untrained network.
    rand_layers = {
        f"random_{name}": fit_probe(
            f"random_{name}", X, beliefs, train_idx, test_idx, alphas, min_pos
        )
        for name, X in rand_acts.items()
        if name != "concat"
    }

    # Beyond-window R^2 for every probe and the random controls, scored only at positions
    # where the model has seen more than `order` tokens (elsewhere the window is exact).
    S = process.n_states
    window_beliefs = {
        o: markov_order_beliefs(process, tokens[test_idx], o) for o in pc["markov_orders"]
    }

    def beyond(pred: np.ndarray) -> dict:
        out = {}
        for o, wb in window_beliefs.items():
            sl = slice(o, None)
            out[f"order_{o}"] = beyond_window_r2(
                beliefs[test_idx][:, sl].reshape(-1, S),
                pred[:, sl].reshape(-1, S),
                wb[:, sl].reshape(-1, S),
            )
        return out

    for r in [*results.values(), rand, *rand_layers.values()]:
        r.metrics["beyond_window_r2"] = beyond(r.pred_test)

    print(f"random-init R2={rand.metrics['r2']:.4f}  shuffled R2={shuf.metrics['r2']:.4f}")
    for name, r in {**results, "random_concat": rand, **rand_layers}.items():  # disjoint keys
        bw = r.metrics["beyond_window_r2"]
        print(f"{name:>14s}  beyond-window R2: " + "  ".join(f"{k}={v:.3f}" for k, v in bw.items()))
    for k, v in markov.items():
        print(f"markov {k}: R2={v['r2']:.4f}")

    kl = exact_kl_to_optimal(model, process)
    print(f"exact KL(optimal || model) = {kl['kl_mean']:.5f} nats/token")

    # Dense view for the figure: every possible input sequence the probe was not fitted on.
    # (The paper's Figure 5 likewise plots the full set of reachable belief states.)
    enum_tokens, _, enum_beliefs = process.enumerate_sequences(L)
    seen = {t.tobytes() for t in tokens[train_idx]}
    held_out = np.array([t.tobytes() not in seen for t in enum_tokens])
    enum_tokens, enum_beliefs = enum_tokens[held_out], enum_beliefs[held_out]
    enum_pred = predict_enumerated(model, results["concat"].model, enum_tokens)
    enum_pred_random = predict_enumerated(rand_model, rand.model, enum_tokens)
    print(f"dense held-out view: {held_out.sum():,} of {len(held_out):,} sequences")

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
        "exact_kl_to_optimal": kl,
        "n_test_sequences": int(n_test),
        "min_position": min_pos,
    }
    (run_dir / "probe_metrics.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        run_dir / "probe_predictions.npz",
        beliefs_test=beliefs[test_idx],
        pred_best=best.pred_test,
        pred_concat=results["concat"].pred_test,
        pred_random=rand.pred_test,
        best_name=best.name,
        enum_beliefs=enum_beliefs.astype(np.float32),
        enum_pred_concat=enum_pred,
        enum_pred_random=enum_pred_random,
    )
    return summary
