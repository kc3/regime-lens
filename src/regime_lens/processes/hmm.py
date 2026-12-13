"""Edge-emitting hidden Markov models and their exact belief-state (forward) filters.

Convention
----------
A process is defined by a tensor ``T`` of shape ``(V, S, S)`` where

    T[x, i, j] = P(next hidden state = j, emitted token = x | current hidden state = i)

and ``T.sum(axis=0)`` is row-stochastic.

The belief ``eta_t`` is the posterior over the *current* hidden state after observing
tokens ``x_1 .. x_t``. It starts at the stationary distribution ``pi`` and is updated by

    eta' = eta @ T[x] / (eta @ T[x] @ 1)

The next-token distribution is linear in the belief: ``P(x | eta) = eta @ T[x] @ 1``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HMMProcess:
    T: np.ndarray  # (V, S, S)
    name: str = "hmm"

    def __post_init__(self) -> None:
        T = np.asarray(self.T, dtype=np.float64)
        if T.ndim != 3 or T.shape[1] != T.shape[2]:
            raise ValueError(f"T must have shape (V, S, S), got {T.shape}")
        if (T < 0).any():
            raise ValueError("T must be non-negative")
        rows = T.sum(axis=(0, 2))
        if not np.allclose(rows, 1.0, atol=1e-10):
            raise ValueError(f"sum_x T[x] must be row-stochastic; row sums {rows}")
        object.__setattr__(self, "T", T)

    # ------------------------------------------------------------------ basics
    @property
    def n_tokens(self) -> int:
        return self.T.shape[0]

    @property
    def n_states(self) -> int:
        return self.T.shape[1]

    @property
    def stationary(self) -> np.ndarray:
        """Stationary distribution of the hidden-state chain sum_x T[x]."""
        A = self.T.sum(axis=0)
        evals, evecs = np.linalg.eig(A.T)
        v = np.real(evecs[:, np.argmin(np.abs(evals - 1.0))])
        v = np.abs(v)
        return v / v.sum()

    def next_token_probs(self, eta: np.ndarray) -> np.ndarray:
        """P(x | eta) for a belief or a batch of beliefs (..., S) -> (..., V)."""
        # eta @ T[x] @ 1  ==  eta @ (T[x].sum(-1))
        emit = self.T.sum(axis=2).T  # (S, V): P(x | state i)
        return eta @ emit

    def update(self, eta: np.ndarray, x: np.ndarray | int) -> np.ndarray:
        """Bayesian belief update. eta: (..., S); x: int or (...) int array."""
        Tx = self.T[x]  # (S, S) or (..., S, S)
        unnorm = np.einsum("...i,...ij->...j", eta, Tx)
        return unnorm / unnorm.sum(axis=-1, keepdims=True)

    # ---------------------------------------------------------------- sampling
    def sample(
        self, n_seq: int, length: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample token sequences and their exact beliefs.

        Returns
        -------
        tokens : (n_seq, length) int64
        beliefs : (n_seq, length, S) — beliefs[:, t] is the posterior after tokens[:, : t + 1]
        """
        V, S = self.n_tokens, self.n_states
        pi = self.stationary
        states = rng.choice(S, size=n_seq, p=pi)
        # joint[i] is the flattened (x, j) distribution from hidden state i
        joint = self.T.transpose(1, 0, 2).reshape(S, V * S)
        cum = np.cumsum(joint, axis=1)
        cum[:, -1] = 1.0
        tokens = np.empty((n_seq, length), dtype=np.int64)
        beliefs = np.empty((n_seq, length, S), dtype=np.float64)
        eta = np.broadcast_to(pi, (n_seq, S)).copy()
        for t in range(length):
            u = rng.random(n_seq)
            idx = (u[:, None] > cum[states]).sum(axis=1)
            x, states = np.divmod(idx, S)
            tokens[:, t] = x
            eta = self.update(eta, x)
            beliefs[:, t] = eta
        return tokens, beliefs

    def sample_tokens(self, n_seq: int, length: int, rng: np.random.Generator) -> np.ndarray:
        """Token sequences only. Subclasses may override this with a cheaper sampler."""
        return self.sample(n_seq, length, rng)[0]

    # ------------------------------------------------------------- exact stats
    def enumerate_sequences(self, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All V**length sequences with their probabilities and belief trajectories."""
        V, S = self.n_tokens, self.n_states
        tokens = np.array(list(itertools.product(range(V), repeat=length)), dtype=np.int64)
        n = tokens.shape[0]
        eta = np.broadcast_to(self.stationary, (n, S)).copy()
        logp = np.zeros(n)
        beliefs = np.empty((n, length, S))
        for t in range(length):
            p = self.next_token_probs(eta)[np.arange(n), tokens[:, t]]
            logp += np.log(np.clip(p, 1e-300, None))
            eta = self.update(eta, tokens[:, t])
            beliefs[:, t] = eta
        return tokens, np.exp(logp), beliefs

    def optimal_loss_by_position(self, length: int) -> np.ndarray:
        """Exact minimum cross-entropy (nats) for predicting token t+1 from tokens 1..t.

        Entry 0 is the loss of predicting the first token from nothing (entropy of the
        stationary token distribution); entry k uses a context of k tokens.
        """
        losses = [_entropy(self.next_token_probs(self.stationary))]
        if length > 1:
            _, probs, beliefs = self.enumerate_sequences(length - 1)
            for t in range(length - 1):
                h = _entropy(self.next_token_probs(beliefs[:, t]))
                # marginalise over the prefix: probs of full sequences sum per prefix
                losses.append(float(np.sum(probs * h)))
        return np.array(losses)

    def entropy_rate(
        self, rng: np.random.Generator, n_seq: int = 2000, burn_in: int = 200, length: int = 400
    ) -> float:
        """Monte-Carlo estimate of the entropy rate h_mu (nats/token)."""
        tokens, beliefs = self.sample(n_seq, length, rng)
        eta = beliefs[:, burn_in - 1 : length - 1]
        nxt = tokens[:, burn_in:length]
        p = self.next_token_probs(eta)
        p_obs = np.take_along_axis(p, nxt[..., None], axis=-1)[..., 0]
        return float(-np.log(p_obs).mean())


def markov_order_beliefs(process: HMMProcess, tokens: np.ndarray, order: int) -> np.ndarray:
    """Belief computed from only the last ``order`` tokens (starting from the stationary prior).

    This is the "n-gram" control: anything a probe recovers that is also recoverable from
    a short window is not evidence of long-range belief tracking.
    """
    n, L = tokens.shape
    S = process.n_states
    out = np.empty((n, L, S))
    pi = process.stationary
    for t in range(L):
        start = max(0, t - order + 1)
        eta = np.broadcast_to(pi, (n, S)).copy()
        for k in range(start, t + 1):
            eta = process.update(eta, tokens[:, k])
        out[:, t] = eta
    return out


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-300, None)
    return -(p * np.log(p)).sum(axis=-1)
