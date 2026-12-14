"""Fitted regime HMMs and their filtered posteriors.

hmmlearn is used for fitting only. Its ``predict_proba`` is smoothed (it conditions on the whole
sequence, including the future), so posteriors are computed here with a forward pass.
States are always ordered by volatility: 0 calm, 1 volatile, 2 crisis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from hmmlearn.hmm import CategoricalHMM, GaussianHMM

from regime_lens.processes.hmm import HMMProcess
from regime_lens.processes.regime_hmm import (
    FactoredHMMProcess,
    GaussianRegimeHMM,
    stationary_distribution,
)

# hmmlearn warns when the likelihood falls by rounding error at convergence.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


@dataclass(frozen=True)
class FitReport:
    """Agreement between random starts, in nats of total log-likelihood below the best start."""

    log_likelihood: float
    gaps: list[float]

    @property
    def share_near_best(self) -> float:
        return float(np.mean(np.array(self.gaps) < 1.0))


def _best_of(models: list, x: np.ndarray) -> tuple[object, FitReport]:
    scores = np.array([m.score(x) for m in models])
    if not np.isfinite(scores).any():
        raise RuntimeError("no HMM start converged to a finite likelihood")
    scores[~np.isfinite(scores)] = -np.inf
    best = int(scores.argmax())
    return models[best], FitReport(float(scores[best]), (scores[best] - scores).tolist())


def _sticky(K: int, rng: np.random.Generator) -> np.ndarray:
    stay = rng.uniform(0.9, 0.995, size=K)
    A = np.outer(1 - stay, np.ones(K)) / (K - 1)
    A[np.diag_indices(K)] = stay
    return A


def fit_gaussian_hmm(
    returns: np.ndarray, n_states: int = 3, n_starts: int = 20, seed: int = 0, n_iter: int = 500
) -> tuple[GaussianRegimeHMM, FitReport]:
    """Best of ``n_starts`` EM fits, from sticky starts with spread-out volatilities."""
    scale = returns.std()
    x = (returns / scale)[:, None]
    rng = np.random.default_rng(seed)
    models = []
    for _ in range(n_starts):
        m = GaussianHMM(
            n_states, covariance_type="diag", n_iter=n_iter, tol=1e-3, min_covar=1e-4,
            init_params="", implementation="scaling",
        )  # fmt: skip
        m.startprob_ = np.full(n_states, 1 / n_states)
        m.transmat_ = _sticky(n_states, rng)
        m.means_ = rng.normal(0, 0.1, size=(n_states, 1))
        m.covars_ = np.sort(np.exp(rng.uniform(np.log(0.1), np.log(6), size=n_states)))[:, None]
        models.append(m.fit(x))
    best, report = _best_of(models, x)
    sigma = np.sqrt(best.covars_.reshape(n_states))
    order = np.argsort(sigma)
    hmm = GaussianRegimeHMM(
        A=best.transmat_[np.ix_(order, order)],
        mu=best.means_[order, 0] * scale,
        sigma=sigma[order] * scale,
    )
    return hmm, report


def factored(A: np.ndarray, E: np.ndarray, name: str) -> FactoredHMMProcess:
    return FactoredHMMProcess(T=np.einsum("ij,jb->bij", A, E), name=name, A=A, E=E)


def fit_token_hmm(
    sequences: list[np.ndarray],
    bin_variance: np.ndarray,
    init: list[FactoredHMMProcess],
    n_starts: int = 20,
    seed: int = 0,
    n_iter: int = 500,
) -> tuple[FactoredHMMProcess, FitReport]:
    """EM directly on tokens, from ``init`` and from perturbed copies of it.

    ``bin_variance`` (mean squared return per bin) orders the states by implied volatility.
    """
    K, V = init[0].E.shape
    x = np.concatenate(sequences)[:, None]
    lengths = [len(s) for s in sequences]
    rng = np.random.default_rng(seed)
    models = []
    for i in range(max(n_starts, len(init))):
        start = init[i % len(init)]
        A, E = start.A, start.E
        if i >= len(init):
            A = _sticky(K, rng)
            E = E * np.exp(rng.normal(0, 0.5, size=E.shape))
            E /= E.sum(1, keepdims=True)
        m = CategoricalHMM(
            K, n_features=V, n_iter=n_iter, tol=1e-3, init_params="", implementation="scaling"
        )
        m.startprob_, m.transmat_, m.emissionprob_ = stationary_distribution(A), A, E
        models.append(m.fit(x, lengths))
    scores = np.array([m.score(x, lengths) for m in models])
    best = models[int(scores.argmax())]
    order = np.argsort(best.emissionprob_ @ bin_variance)
    A, E = best.transmat_[np.ix_(order, order)], best.emissionprob_[order]
    report = FitReport(float(scores.max()), (scores.max() - scores).tolist())
    # EM can leave rows a rounding error away from one.
    A, E = A / A.sum(1, keepdims=True), E / E.sum(1, keepdims=True)
    return factored(A, E, "token_hmm_em"), report


def filter_tokens(process: HMMProcess, tokens: np.ndarray) -> np.ndarray:
    """Filtered beliefs (n, S) for one token sequence, starting from the stationary prior."""
    T, eta = process.T, process.stationary
    out = np.empty((len(tokens), process.n_states))
    for t, x in enumerate(tokens):
        eta = eta @ T[x]
        eta = eta / eta.sum()
        out[t] = eta
    return out


def filter_returns(hmm: GaussianRegimeHMM, returns: np.ndarray) -> np.ndarray:
    """Filtered beliefs (n, K) from continuous returns: the model sees more than the tokens."""
    z = (returns[:, None] - hmm.mu) / hmm.sigma
    log_density = -0.5 * z**2 - np.log(hmm.sigma)
    density = np.exp(log_density - log_density.max(1, keepdims=True))
    eta = stationary_distribution(hmm.A)
    out = np.empty(density.shape)
    for t, d in enumerate(density):
        eta = (eta @ hmm.A) * d
        eta = eta / eta.sum()
        out[t] = eta
    return out


def bin_second_moment(returns: np.ndarray, tokens: np.ndarray, n_bins: int) -> np.ndarray:
    return np.array([np.mean(returns[tokens == b] ** 2) for b in range(n_bins)])


def regime_summary(hmm: GaussianRegimeHMM, beliefs: np.ndarray) -> dict:
    """Are the fitted regimes distinct, persistent and used? ``beliefs`` from the fitting period."""
    stay = np.diag(hmm.A)
    occupancy = beliefs.mean(0)
    return {
        "sigma_daily_pct": (100 * hmm.sigma).tolist(),
        "mu_daily_pct": (100 * hmm.mu).tolist(),
        "stay_probability": stay.tolist(),
        "mean_duration_days": (1 / np.clip(1 - stay, 1e-12, None)).tolist(),
        "occupancy": occupancy.tolist(),
        "sigma_ratios": (hmm.sigma[1:] / hmm.sigma[:-1]).tolist(),
        "mean_max_belief": float(beliefs.max(1).mean()),
        "transition": hmm.A.tolist(),
    }
