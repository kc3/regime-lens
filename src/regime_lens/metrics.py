"""Optimality metrics: exact by enumeration for short contexts, Monte Carlo otherwise.

The Monte Carlo estimators sample only the context. Given a context, the KL divergence (or
entropy) over the next token is computed in closed form from the exact belief, so next-token
noise does not enter. Positions within a sequence are correlated, so confidence intervals for
position-averaged quantities use one value per independent sequence.
"""

from __future__ import annotations

import numpy as np
import torch

from regime_lens.processes.hmm import HMMProcess, markov_order_beliefs

Z95 = 1.959963984540054


def metrics_method(cfg: dict) -> str:
    method = cfg.get("metrics", {}).get("method", "exact")
    if method not in ("exact", "monte_carlo"):
        raise ValueError(f"unknown metrics.method {method!r}")
    return method


def mean_ci(x: np.ndarray) -> dict:
    """Mean of i.i.d. values along axis 0 with a normal-approximation 95% CI."""
    x = np.asarray(x, dtype=np.float64)
    m = x.mean(0)
    half = Z95 * x.std(0, ddof=1) / np.sqrt(len(x))
    return {"mean": m.tolist(), "ci95": np.stack([m - half, m + half], -1).tolist()}


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """sum(num) / sum(den) with a 95% bootstrap CI over independent sequences."""
    rng = np.random.default_rng(seed)
    n = len(num)
    # Multinomial counts are equivalent to resampling sequences with replacement.
    w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    boot = (w @ num) / (w @ den)
    return {
        "value": float(num.sum() / den.sum()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) over the last axis, in nats."""
    p, q = np.clip(p, 1e-300, None), np.clip(q, 1e-300, None)
    return (p * (np.log(p) - np.log(q))).sum(-1)


@torch.no_grad()
def model_probs(model, tokens: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Next-token distributions (n, L, V) in float64."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(tokens), batch_size):
        logits, _ = model(torch.from_numpy(tokens[i : i + batch_size]).to(device))
        out.append(torch.softmax(logits.double(), -1).cpu().numpy())
    return np.concatenate(out)


def mc_optimal_loss(process: HMMProcess, n_ctx: int, n_seq: int, rng: np.random.Generator) -> dict:
    """Bayes-optimal cross-entropy when predicting from 1..n_ctx tokens of context."""
    _, beliefs = process.sample(n_seq, n_ctx, rng)
    p = np.clip(process.next_token_probs(beliefs), 1e-300, None)
    h = -(p * np.log(p)).sum(-1)  # (n, L)
    pos, avg = mean_ci(h), mean_ci(h.mean(1))
    return {
        "method": "monte_carlo",
        "n_sequences": n_seq,
        "mean": avg["mean"],
        "mean_ci95": avg["ci95"],
        "by_position": pos["mean"],
        "by_position_ci95": pos["ci95"],
    }


def mc_kl_to_optimal(
    model,
    process: HMMProcess,
    n_seq: int,
    rng: np.random.Generator,
    window_orders: list[int] | tuple[int, ...] = (),
    min_position: int = 0,
) -> dict:
    """KL(Bayes-optimal || model), with reference predictors scored on the same sequences.

    References: the stationary token distribution (no context) and the optimal predictor that
    sees only the last n tokens. They give the scale against which the model's KL is read.
    ``kl_mean`` averages all positions; the ``from_min_position`` block skips the first ones.
    """
    tokens, beliefs = process.sample(n_seq, model.cfg.n_ctx, rng)
    p = process.next_token_probs(beliefs)
    kl = kl_divergence(p, model_probs(model, tokens))
    pos, avg = mean_ci(kl), mean_ci(kl.mean(1))
    late = {"model": mean_ci(kl[:, min_position:].mean(1))}
    stat = process.next_token_probs(process.stationary)
    late["no_context"] = mean_ci(kl_divergence(p, stat)[:, min_position:].mean(1))
    for o in window_orders:
        q = process.next_token_probs(markov_order_beliefs(process, tokens, o))
        late[f"window_{o}"] = mean_ci(kl_divergence(p, q)[:, min_position:].mean(1))
    return {
        "method": "monte_carlo",
        "n_sequences": n_seq,
        "kl_mean": avg["mean"],
        "kl_mean_ci95": avg["ci95"],
        "kl_by_position": pos["mean"],
        "kl_by_position_ci95": pos["ci95"],
        "from_min_position": {"min_position": min_position, **late},
    }
