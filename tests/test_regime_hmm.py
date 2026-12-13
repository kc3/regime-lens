import itertools

import numpy as np
import pytest
from scipy.stats import norm

from regime_lens.processes.hmm import HMMProcess, markov_order_beliefs
from regime_lens.processes.regime_hmm import GaussianRegimeHMM, regime_hmm
from regime_lens.tokenize import QuantileTokenizer

A = np.array([[0.995, 0.004, 0.001], [0.01, 0.98, 0.01], [0.01, 0.02, 0.97]])
# Faster switching makes every transition matter within a short brute-force sequence.
A_FAST = np.array([[0.7, 0.2, 0.1], [0.15, 0.6, 0.25], [0.3, 0.2, 0.5]])
MU = np.array([0.0005, 0.0, -0.0015])
SIGMA = np.array([0.006, 0.012, 0.03])


def make(n_bins, A=A):
    return regime_hmm(A.tolist(), MU.tolist(), SIGMA.tolist(), n_bins, fit_seqs=400)


def stationary(A):
    return np.linalg.matrix_power(A, 20_000)[0]


def brute_force(A, edges, tokens):
    """Posterior over the final regime from first principles: never touches T or E."""
    bounds = np.r_[-np.inf, edges, np.inf]
    pi = stationary(A)
    post = np.zeros(3)
    for path in itertools.product(range(3), repeat=len(tokens)):
        p = pi[path[0]]
        for s, s_next in itertools.pairwise(path):
            p *= A[s, s_next]
        for s, b in zip(path, tokens, strict=True):
            regime = norm(MU[s], SIGMA[s])
            p *= regime.cdf(bounds[b + 1]) - regime.cdf(bounds[b])
        post[path[-1]] += p
    return post / post.sum()


@pytest.mark.parametrize("n_bins", [5, 7, 9])
@pytest.mark.parametrize("trans", [A, A_FAST], ids=["sticky", "fast"])
def test_filter_matches_brute_force(n_bins, trans):
    proc = make(n_bins, trans)
    rng = np.random.default_rng(n_bins)
    for _ in range(3):
        toks = rng.integers(0, n_bins, size=5)
        eta = proc.stationary
        for x in toks:
            eta = proc.update(eta, x)
        np.testing.assert_allclose(eta, brute_force(trans, proc.tokenizer.edges, toks), atol=1e-10)


@pytest.mark.parametrize("n_bins", [5, 7, 9])
def test_token_process_structure(n_bins):
    proc = make(n_bins)
    assert proc.T.shape == (n_bins, 3, 3)
    np.testing.assert_allclose(proc.T.sum(0), A, atol=1e-12)
    for b in range(n_bins):
        np.testing.assert_allclose(proc.T[b], A @ np.diag(proc.E[:, b]), atol=1e-15)
    np.testing.assert_allclose(proc.stationary, stationary(A), atol=1e-9)


def test_tokenized_returns_match_token_process():
    """The continuous generator + tokenizer and the derived token HMM are the same process."""
    gen = GaussianRegimeHMM(A=A_FAST, mu=MU, sigma=SIGMA)
    proc = make(5, A_FAST)
    returns, _ = gen.sample_returns(100_000, 2, np.random.default_rng(1))
    toks = proc.tokenizer.transform(returns)
    _assert_bigrams(proc, toks)


def _assert_bigrams(proc, toks):
    V = proc.n_tokens
    expected = np.einsum("i,aij,bjk->ab", proc.stationary, proc.T, proc.T)
    got = np.bincount(toks[:, 0] * V + toks[:, 1], minlength=V * V).reshape(V, V) / len(toks)
    np.testing.assert_allclose(got, expected, atol=5e-3)


def test_factored_and_generic_samplers_agree():
    proc = make(5, A_FAST)
    _assert_bigrams(proc, proc.sample_tokens(100_000, 2, np.random.default_rng(2)))
    _assert_bigrams(proc, HMMProcess.sample(proc, 100_000, 2, np.random.default_rng(3))[0])
    # Long-range statistic: the last token of a longer sequence is still stationary.
    last = proc.sample_tokens(100_000, 12, np.random.default_rng(4))[:, -1]
    freq = np.bincount(last, minlength=5) / len(last)
    np.testing.assert_allclose(freq, proc.next_token_probs(proc.stationary), atol=6e-3)


def test_sampled_beliefs_and_windows_at_long_context():
    proc = make(5)
    tokens, beliefs = proc.sample(20, 256, np.random.default_rng(5))
    assert np.isfinite(beliefs).all()
    np.testing.assert_allclose(beliefs.sum(-1), 1.0, atol=1e-12)
    w = markov_order_beliefs(proc, tokens, 10)
    np.testing.assert_allclose(w[:, :10], beliefs[:, :10], atol=1e-12)
    assert np.abs(w[:, 100:] - beliefs[:, 100:]).max() > 0.05


def test_tokenizer_round_trip_and_balance():
    x = np.random.default_rng(0).normal(size=50_000)
    tok = QuantileTokenizer.fit(x, 7)
    assert tok.n_bins == 7 and (np.diff(tok.edges) > 0).all()
    mids = np.r_[tok.edges[0] - 1, (tok.edges[1:] + tok.edges[:-1]) / 2, tok.edges[-1] + 1]
    np.testing.assert_array_equal(tok.transform(mids), np.arange(7))
    np.testing.assert_allclose(np.bincount(tok.transform(x)) / len(x), 1 / 7, atol=1e-3)


def test_tokenizer_has_no_look_ahead():
    """Edges depend only on the data passed to fit; transforming other data leaves them fixed."""
    rng = np.random.default_rng(0)
    train, future = rng.normal(size=1000), rng.normal(5.0, 10.0, size=1000)
    tok = QuantileTokenizer.fit(train, 5)
    before = tok.edges.copy()
    tok.transform(future)
    np.testing.assert_array_equal(tok.edges, before)
    np.testing.assert_array_equal(before, np.quantile(train, [0.2, 0.4, 0.6, 0.8]))


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        QuantileTokenizer(np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        GaussianRegimeHMM(A=np.ones((3, 3)), mu=MU, sigma=SIGMA)
