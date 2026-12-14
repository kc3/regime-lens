import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pytest

from regime_lens.baselines import hmm as H
from regime_lens.data import sources
from regime_lens.data.panel import load_panel, load_spec, quality_report
from regime_lens.processes.regime_hmm import GaussianRegimeHMM
from regime_lens.tokenize import QuantileTokenizer

A = [[0.985, 0.012, 0.003], [0.015, 0.97, 0.015], [0.01, 0.03, 0.96]]
MU, SIGMA = [0.0005, 0.0, -0.0015], [0.005, 0.012, 0.030]
SPEC = {
    "n_bins": 7, "train_end": "1989-12-31", "val_end": "1999-12-31", "test_end": "2005-12-31",
    "series": {"a": {"group": "x", "role": "trained"}, "b": {"group": "y", "role": "transfer"}},
    "simulated": {"transition": A, "mu": MU, "sigma": SIGMA, "seed": 0,
                  "start": "1970-01-01", "end": "2005-12-31"},
}  # fmt: skip


def french_zip(rows_vw, rows_ew=()):
    text = "created using the 202610 CRSP database.\n\n  Value Weighted\n,Aa,Bb\n"
    text += "\n".join(rows_vw) + "\n\n  Equal Weighted\n,Aa,Bb\n" + "\n".join(rows_ew) + "\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("f.csv", text)
    return buf.getvalue()


def test_parse_french_first_table_only_and_missing_rows():
    raw = french_zip(
        ["19260701,  1.00, 2.00", "19260702 ,-99.99 , 1.0", "19260706, -1.0, 0.5"],
        ["19260701, 50.0, 50.0"],
    )
    dates, r = sources.parse_french(raw, ["Aa"])
    assert [str(d) for d in dates] == ["1926-07-01", "1926-07-06"]
    np.testing.assert_allclose(r, np.log([1.01, 0.99]))
    np.testing.assert_allclose(sources.parse_french(raw, ["Aa", "Bb"])[1][0], np.log(1.03))
    assert sources.french_vintage(raw) == "202610 CRSP"


def test_parse_fred_skips_holidays_and_bond_return():
    raw = b"observation_date,X\n2000-01-03,4.00\n2000-01-04,\n2000-01-05,4.10\n"
    dates, r = sources.parse_fred_bond(raw)
    assert [str(d) for d in dates] == ["2000-01-05"]
    # A 10 bp rise costs about duration (8.2 years) x 0.1%, less a day of carry.
    assert r[0] == pytest.approx(-0.0082 + 0.04 / 252, abs=1e-4)
    assert sources.par_bond_return(5.0, 5.0) == pytest.approx(0.05 / 252)


def test_join_has_no_return_across_sources():
    d = np.arange("2000-01-01", "2000-01-07", dtype="datetime64[D]")
    (dates, r), source = sources.join((d[:4], np.ones(4)), (d, np.full(6, 2.0)), "2000-01-03")
    np.testing.assert_array_equal(dates, d)
    np.testing.assert_array_equal(r, [1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(source, [0, 0, 0, 1, 1, 1])


def test_test_period_is_withheld_by_default():
    panel = load_panel(SPEC)
    for s in panel.values():
        assert s.dates.max() <= np.datetime64("1999-12-31")
    full = load_panel(SPEC, allow_test=True)
    assert full["a"].dates.max() > np.datetime64("2005-01-01")
    # Seeing the test period changes nothing that was fitted.
    for k in panel:
        np.testing.assert_array_equal(panel[k].tokenizer.edges, full[k].tokenizer.edges)
        np.testing.assert_array_equal(panel[k].tokens, full[k].tokens[: len(panel[k])])


def test_fit_windows_differ_by_role():
    panel = load_panel(SPEC)
    assert panel["a"].dates[panel["a"].fit_mask].max() <= np.datetime64("1989-12-31")
    assert panel["b"].fit_mask.all()
    report = quality_report(panel["a"])
    np.testing.assert_allclose(report["fit_token_share"], 1 / 7, atol=1e-3)


def test_committed_series_file_is_valid():
    spec = load_spec(Path(__file__).parent.parent / "configs" / "phase2_data.yaml")
    assert spec["train_end"] < spec["val_end"] < spec["test_end"]
    roles = [s["role"] for s in spec["series"].values()]
    assert (roles.count("trained"), roles.count("transfer")) == (10, 2)


@pytest.fixture(scope="module")
def fitted():
    gen = GaussianRegimeHMM(A=A, mu=MU, sigma=SIGMA)
    r, _ = gen.sample_returns(1, 12_000, np.random.default_rng(0))
    r = r[0]
    tok = QuantileTokenizer.fit(r, 7)
    hmm, report = H.fit_gaussian_hmm(r, n_starts=4)
    return r, tok, hmm, report


def test_gaussian_fit_recovers_parameters(fitted):
    _, _, hmm, report = fitted
    np.testing.assert_allclose(hmm.sigma, SIGMA, rtol=0.08)
    np.testing.assert_allclose(np.diag(hmm.A), np.diag(A), atol=0.015)
    assert report.gaps[int(np.argmin(report.gaps))] == 0


def test_token_em_beats_its_starting_point(fitted):
    r, tok, hmm, _ = fitted
    tokens = tok.transform(r)
    start = hmm.token_process(tok)
    moments = H.bin_second_moment(r, tokens, 7)
    em, _ = H.fit_token_hmm([tokens], moments, [start], n_starts=3)

    def nll(p):
        prior = np.vstack([p.stationary, H.filter_tokens(p, tokens)[:-1]])
        return -np.log(p.next_token_probs(prior)[np.arange(len(tokens)), tokens]).mean()

    assert nll(em) <= nll(start) + 1e-6
    implied = em.E @ moments
    assert (np.diff(implied) > 0).all()


def test_token_filter_matches_brute_force(fitted):
    _, tok, hmm, _ = fitted
    p = hmm.token_process(tok)
    tokens = np.array([0, 3, 6, 6, 1])
    pi, post = p.stationary, np.zeros(3)
    for path in itertools.product(range(3), repeat=6):  # state before the first token, then five
        w = pi[path[0]]
        for t, x in enumerate(tokens):
            w *= p.A[path[t], path[t + 1]] * p.E[path[t + 1], x]
        post[path[-1]] += w
    np.testing.assert_allclose(H.filter_tokens(p, tokens)[-1], post / post.sum(), atol=1e-12)


def test_return_filter_matches_hmmlearn_at_the_last_step(fitted):
    """At the final day filtered and smoothed posteriors coincide; before it they differ."""
    r, _, hmm, _ = fitted
    x = r[:400]
    ours = H.filter_returns(hmm, x)
    m = H.GaussianHMM(3, covariance_type="diag")
    m.startprob_ = H.stationary_distribution(hmm.A)
    m.transmat_, m.means_, m.covars_ = hmm.A, hmm.mu[:, None], hmm.sigma[:, None] ** 2
    smoothed = m.predict_proba(x[:, None])
    np.testing.assert_allclose(ours[-1], smoothed[-1], atol=1e-8)
    assert np.abs(ours[:-1] - smoothed[:-1]).max() > 0.1


def test_filters_ignore_the_future(fitted):
    r, tok, hmm, _ = fitted
    changed = np.r_[r[:300], 5 * r[300:600]]
    p = hmm.token_process(tok)
    a, b = H.filter_returns(hmm, r[:600]), H.filter_returns(hmm, changed)
    np.testing.assert_array_equal(a[:300], b[:300])
    a, b = (H.filter_tokens(p, tok.transform(v)) for v in (r[:600], changed))
    np.testing.assert_array_equal(a[:300], b[:300])
