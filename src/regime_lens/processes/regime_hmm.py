"""Gaussian regime-switching returns and the exact HMM they induce over quantile tokens.

Regime k emits returns r ~ N(mu_k, sigma_k^2) and regimes follow a Markov chain A. Binning the
returns gives each regime a discrete emission vector E[k, b] = P(bin b | regime k), and

    T[b] = A @ diag(E[:, b])

is an exact token-level HMM. Beliefs are filtered from tokens, not from the continuous returns,
because tokens are all the model sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from regime_lens.processes.hmm import HMMProcess
from regime_lens.tokenize import QuantileTokenizer


def stationary_distribution(A: np.ndarray) -> np.ndarray:
    """Solve pi A = pi, sum(pi) = 1."""
    S = len(A)
    lhs = np.vstack([A.T - np.eye(S), np.ones(S)])
    return np.linalg.lstsq(lhs, np.r_[np.zeros(S), 1.0], rcond=None)[0]


def sample_chain(A: np.ndarray, n_seq: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Regime paths (n_seq, length) of a stationary Markov chain."""
    cum = np.cumsum(A, axis=1)
    cum[:, -1] = 1.0
    s = rng.choice(len(A), size=n_seq, p=stationary_distribution(A))
    out = np.empty((n_seq, length), dtype=np.int64)
    out[:, 0] = s
    for t in range(1, length):
        s = (rng.random(n_seq)[:, None] > cum[s]).sum(axis=1)
        out[:, t] = s
    return out


@dataclass(frozen=True)
class FactoredHMMProcess(HMMProcess):
    """An HMM with T[b] = A @ diag(E[:, b]), which allows a cheaper token sampler."""

    A: np.ndarray = field(kw_only=True)  # (S, S) row-stochastic
    E: np.ndarray = field(kw_only=True)  # (S, V) row-stochastic
    tokenizer: QuantileTokenizer | None = field(default=None, kw_only=True)

    def sample_tokens(self, n_seq: int, length: int, rng: np.random.Generator) -> np.ndarray:
        regimes = sample_chain(self.A, n_seq, length, rng)
        u = rng.random(regimes.shape)
        tokens = np.zeros(regimes.shape, dtype=np.int64)
        for edge in np.cumsum(self.E, axis=1)[:, :-1].T:  # one threshold per interior bin edge
            tokens += u > edge[regimes]
        return tokens


@dataclass(frozen=True)
class GaussianRegimeHMM:
    A: np.ndarray  # (K, K) regime transition matrix
    mu: np.ndarray  # (K,) mean return per regime
    sigma: np.ndarray  # (K,) return standard deviation per regime

    def __post_init__(self) -> None:
        for name in ("A", "mu", "sigma"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        K = len(self.mu)
        if self.A.shape != (K, K) or self.sigma.shape != (K,):
            raise ValueError("A, mu and sigma have inconsistent shapes")
        if (self.A < 0).any() or not np.allclose(self.A.sum(1), 1.0, atol=1e-10):
            raise ValueError("A must be row-stochastic")
        if (self.sigma <= 0).any():
            raise ValueError("sigma must be positive")

    def sample_returns(
        self, n_seq: int, length: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Continuous returns and the regimes that emitted them, both (n_seq, length)."""
        regimes = sample_chain(self.A, n_seq, length, rng)
        return rng.normal(self.mu[regimes], self.sigma[regimes]), regimes

    def emissions(self, tokenizer: QuantileTokenizer) -> np.ndarray:
        """E[k, b] = P(bin b | regime k), exact for the given edges."""
        cdf = norm.cdf((tokenizer.edges[None] - self.mu[:, None]) / self.sigma[:, None])
        K = len(self.mu)
        return np.diff(np.hstack([np.zeros((K, 1)), cdf, np.ones((K, 1))]), axis=1)

    def token_process(self, tokenizer: QuantileTokenizer) -> FactoredHMMProcess:
        E = self.emissions(tokenizer)
        T = np.einsum("ij,jb->bij", self.A, E)
        return FactoredHMMProcess(
            T=T, name=f"regime_hmm(B={tokenizer.n_bins})", A=self.A, E=E, tokenizer=tokenizer
        )


def regime_hmm(
    transition: list[list[float]],
    mu: list[float],
    sigma: list[float],
    n_bins: int,
    fit_seed: int = 0,
    fit_seqs: int = 4000,
    fit_length: int = 250,
) -> FactoredHMMProcess:
    """Build the token-level process: fit the tokenizer on sampled returns, then derive E and T."""
    gen = GaussianRegimeHMM(A=transition, mu=mu, sigma=sigma)
    returns, _ = gen.sample_returns(fit_seqs, fit_length, np.random.default_rng(fit_seed))
    return gen.token_process(QuantileTokenizer.fit(returns, n_bins))
