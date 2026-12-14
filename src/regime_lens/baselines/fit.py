"""Fit the regime HMMs of every Phase 2 series and describe the fitted regimes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from regime_lens.baselines import hmm as H
from regime_lens.data.panel import MarketSeries, load_panel, quality_report, trained
from regime_lens.data.sources import manifest
from regime_lens.processes.hmm import HMMProcess
from regime_lens.processes.regime_hmm import FactoredHMMProcess, GaussianRegimeHMM


@dataclass(frozen=True)
class FittedHMMs:
    gaussian: GaussianRegimeHMM  # fitted on returns
    token: FactoredHMMProcess  # the token HMM the Gaussian fit induces (main comparison)
    token_em: FactoredHMMProcess  # fitted on tokens directly


def token_nll(process: HMMProcess, tokens: np.ndarray) -> np.ndarray:
    """One-step-ahead negative log-likelihood of every token, filtering from the first one."""
    prior = np.vstack([process.stationary, H.filter_tokens(process, tokens)[:-1]])
    return -np.log(process.next_token_probs(prior)[np.arange(len(tokens)), tokens])


def _fit_series(s: MarketSeries, n_starts: int, seed: int) -> tuple[FittedHMMs, dict]:
    r, tokens = s.returns[s.fit_mask], s.tokens[s.fit_mask]
    gaussian, report = H.fit_gaussian_hmm(r, n_starts=n_starts, seed=seed)
    token = gaussian.token_process(s.tokenizer)
    moments = H.bin_second_moment(r, tokens, s.n_bins)
    em, em_report = H.fit_token_hmm([tokens], moments, [token], n_starts=n_starts, seed=seed)
    beliefs = H.filter_tokens(token, tokens)
    info = H.regime_summary(gaussian, beliefs)
    reference = H.filter_returns(gaussian, r)
    info |= {
        "n_fit_days": len(r),
        "starts_within_1_nat": report.share_near_best,
        "token_em_starts_within_1_nat": em_report.share_near_best,
        # How much regime information survives tokenization.
        "token_vs_return_belief_correlation": [
            float(np.corrcoef(beliefs[:, k], reference[:, k])[0, 1]) for k in range(3)
        ],
        "token_em_stay_probability": np.diag(em.A).tolist(),
    }
    return FittedHMMs(gaussian, token, em), info


def run_baselines(spec: dict, out: str | Path) -> dict:
    """Fit on each series' fitting period; score the trained series on the validation period."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panel = load_panel(spec)
    hc = spec["hmm"]
    fits = Parallel(n_jobs=-1)(
        delayed(_fit_series)(s, hc["n_starts"], hc["seed"]) for s in panel.values()
    )
    hmms = {name: f for name, (f, _) in zip(panel, fits, strict=True)}
    regimes = {name: info for name, (_, info) in zip(panel, fits, strict=True)}

    train = trained(panel)
    sequences = [s.tokens[s.fit_mask] for s in train.values()]
    moments = np.mean(
        [
            H.bin_second_moment(s.returns[s.fit_mask], q, s.n_bins) / s.returns[s.fit_mask].var()
            for s, q in zip(train.values(), sequences, strict=True)
        ],
        axis=0,
    )
    pooled, pooled_report = H.fit_token_hmm(
        sequences,
        moments,
        [hmms[n].token_em for n in train],
        n_starts=max(hc["n_starts"], len(train)),
        seed=hc["seed"],
    )
    for name, s in train.items():
        val = ~s.fit_mask
        base = np.bincount(s.tokens[s.fit_mask], minlength=s.n_bins) / s.fit_mask.sum()
        f = hmms[name]
        regimes[name]["validation_nll"] = {
            "frequencies": float(-np.log(base[s.tokens[val]]).mean()),
            "token_hmm": float(token_nll(f.token, s.tokens)[val].mean()),
            "token_hmm_em": float(token_nll(f.token_em, s.tokens)[val].mean()),
            "pooled_token_hmm_em": float(token_nll(pooled, s.tokens)[val].mean()),
        }

    fitted = {
        name: {
            "A": f.gaussian.A.tolist(),
            "mu": f.gaussian.mu.tolist(),
            "sigma": f.gaussian.sigma.tolist(),
            "edges": panel[name].tokenizer.edges.tolist(),
            "em_A": f.token_em.A.tolist(),
            "em_E": f.token_em.E.tolist(),
        }
        for name, f in hmms.items()
    }
    fitted["_pooled"] = {"em_A": pooled.A.tolist(), "em_E": pooled.E.tolist()}
    result = {"series": regimes, "pooled_starts_within_1_nat": pooled_report.share_near_best}
    (out / "fitted_hmms.json").write_text(json.dumps(fitted, indent=2))
    (out / "regimes.json").write_text(json.dumps(result, indent=2))
    data = {"series": {n: quality_report(s) for n, s in panel.items()}}
    if "root" in spec and "simulated" not in spec:
        data["raw_files"] = manifest(spec["root"], spec["test_end"])
    (out / "data.json").write_text(json.dumps(data, indent=2))
    return result


def load_pooled(path: str | Path) -> FactoredHMMProcess:
    """The single token HMM fitted on all trained series together."""
    f = json.loads((Path(path) / "fitted_hmms.json").read_text())["_pooled"]
    return H.factored(np.array(f["em_A"]), np.array(f["em_E"]), "pooled_token_hmm_em")


def yearly_refit(
    s: MarketSeries, token: FactoredHMMProcess, n_starts: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Filtered beliefs and per-day token NLL of a regime HMM refitted every January.

    Each calendar year after the fitting period uses a Gaussian HMM fitted on all earlier returns;
    bin edges stay fixed. Fitting-period days use ``token``, the original fit.
    """
    beliefs, nll = H.filter_tokens(token, s.tokens), token_nll(token, s.tokens)
    years = s.dates.astype("datetime64[Y]")
    for year in np.unique(years[~s.fit_mask]):
        hmm, _ = H.fit_gaussian_hmm(s.returns[years < year], n_starts=n_starts, seed=seed)
        process, stop = hmm.token_process(s.tokenizer), np.searchsorted(years, year, "right")
        rows = years[:stop] == year
        beliefs[:stop][rows] = H.filter_tokens(process, s.tokens[:stop])[rows]
        nll[:stop][rows] = token_nll(process, s.tokens[:stop])[rows]
    return beliefs, nll


def load_fitted(path: str | Path, panel: dict[str, MarketSeries]) -> dict[str, FittedHMMs]:
    """Read fitted HMMs, checking that the panel's bin edges are the ones they were fitted with."""
    fitted = json.loads((Path(path) / "fitted_hmms.json").read_text())
    out = {}
    for name, s in panel.items():
        f = fitted[name]
        if not np.allclose(f["edges"], s.tokenizer.edges, rtol=1e-9, atol=1e-12):
            raise ValueError(f"{name}: bin edges differ from the fitted HMM's; refit baselines")
        gaussian = GaussianRegimeHMM(A=f["A"], mu=f["mu"], sigma=f["sigma"])
        em = H.factored(np.array(f["em_A"]), np.array(f["em_E"]), "token_hmm_em")
        out[name] = FittedHMMs(gaussian, gaussian.token_process(s.tokenizer), em)
    return out
