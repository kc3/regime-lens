import itertools

import numpy as np
import pytest

from regime_lens.processes.hmm import HMMProcess, markov_order_beliefs
from regime_lens.processes.mess3 import mess3


@pytest.fixture
def proc() -> HMMProcess:
    return mess3()


def brute_force_posterior(proc: HMMProcess, tokens: list[int]) -> np.ndarray:
    """P(current hidden state | tokens) by summing over every hidden path explicitly."""
    S = proc.n_states
    post = np.zeros(S)
    for path in itertools.product(range(S), repeat=len(tokens) + 1):
        p = proc.stationary[path[0]]
        for t, x in enumerate(tokens):
            p *= proc.T[x, path[t], path[t + 1]]
        post[path[-1]] += p
    return post / post.sum()


def test_mess3_is_valid_hmm(proc):
    assert proc.T.shape == (3, 3, 3)
    np.testing.assert_allclose(proc.T.sum(axis=(0, 2)), 1.0)
    np.testing.assert_allclose(proc.stationary, np.ones(3) / 3, atol=1e-12)


def test_belief_filter_matches_brute_force(proc):
    rng = np.random.default_rng(0)
    for _ in range(20):
        toks = list(rng.integers(0, 3, size=5))
        eta = proc.stationary
        for x in toks:
            eta = proc.update(eta, x)
        np.testing.assert_allclose(eta, brute_force_posterior(proc, toks), atol=1e-12)


def test_sampled_beliefs_match_filter(proc):
    rng = np.random.default_rng(1)
    tokens, beliefs = proc.sample(50, 8, rng)
    for n in range(5):
        eta = proc.stationary
        for t in range(8):
            eta = proc.update(eta, tokens[n, t])
            np.testing.assert_allclose(beliefs[n, t], eta, atol=1e-12)


def test_sampler_token_statistics(proc):
    """Empirical first-token and bigram frequencies match the process."""
    rng = np.random.default_rng(2)
    tokens, _ = proc.sample(200_000, 2, rng)
    p1 = proc.next_token_probs(proc.stationary)
    emp = np.bincount(tokens[:, 0], minlength=3) / len(tokens)
    np.testing.assert_allclose(emp, p1, atol=5e-3)
    # P(x2 | x1 = 0)
    eta = proc.update(proc.stationary, 0)
    p2 = proc.next_token_probs(eta)
    sel = tokens[tokens[:, 0] == 0, 1]
    np.testing.assert_allclose(np.bincount(sel, minlength=3) / len(sel), p2, atol=1e-2)


def test_enumeration_probabilities_sum_to_one(proc):
    toks, probs, beliefs = proc.enumerate_sequences(6)
    assert toks.shape == (3**6, 6)
    np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(beliefs.sum(-1), 1.0, atol=1e-12)


def test_optimal_loss_decreases_towards_entropy_rate(proc):
    losses = proc.optimal_loss_by_position(8)
    assert np.isclose(losses[0], np.log(3))
    assert np.all(np.diff(losses) <= 1e-12)  # more context never hurts
    h = proc.entropy_rate(np.random.default_rng(3), n_seq=500, length=300, burn_in=100)
    assert losses[-1] >= h - 0.01


def test_markov_order_beliefs(proc):
    rng = np.random.default_rng(4)
    tokens, beliefs = proc.sample(100, 6, rng)
    full = markov_order_beliefs(proc, tokens, order=6)
    np.testing.assert_allclose(full, beliefs, atol=1e-12)
    m1 = markov_order_beliefs(proc, tokens, order=1)
    np.testing.assert_allclose(m1[:, 0], beliefs[:, 0], atol=1e-12)
    assert not np.allclose(m1[:, 5], beliefs[:, 5])


def test_invalid_transition_tensor_rejected():
    with pytest.raises(ValueError):
        HMMProcess(T=np.ones((2, 2, 2)))
