"""The Phase 2 panel: tokenized series with time splits and a guarded test period."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from regime_lens.data.sources import load_raw
from regime_lens.processes.regime_hmm import GaussianRegimeHMM
from regime_lens.tokenize import QuantileTokenizer


@dataclass(frozen=True)
class MarketSeries:
    """One series. ``fit_end`` is the last day used to fit its tokenizer, HMM and scaling."""

    name: str
    group: str
    role: str  # "trained" or "transfer"
    dates: np.ndarray  # (n,) datetime64[D], strictly increasing
    returns: np.ndarray  # (n,) daily log returns
    fit_end: np.datetime64
    n_bins: int
    source: np.ndarray | None = None  # (n,) source index for joined series
    tokenizer: QuantileTokenizer = field(init=False)
    tokens: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.role not in ("trained", "transfer"):
            raise ValueError(f"unknown role {self.role!r}")
        if not (np.diff(self.dates) > np.timedelta64(0, "D")).all():
            raise ValueError(f"{self.name}: dates must be strictly increasing")
        if not np.isfinite(self.returns).all():
            raise ValueError(f"{self.name}: non-finite returns")
        tokenizer = QuantileTokenizer.fit(self.returns[self.fit_mask], self.n_bins)
        object.__setattr__(self, "tokenizer", tokenizer)
        object.__setattr__(self, "tokens", tokenizer.transform(self.returns))

    def __len__(self) -> int:
        return len(self.dates)

    @property
    def fit_mask(self) -> np.ndarray:
        return self.dates <= self.fit_end

    def between(self, start, end) -> np.ndarray:
        """Mask of days in ``(start, end]``."""
        return (self.dates > np.datetime64(start)) & (self.dates <= np.datetime64(end))


def simulated_raw(spec: dict, names: list[str]) -> dict:
    """Generated weekday returns for tests: no network access, known regimes."""
    gen = GaussianRegimeHMM(A=spec["transition"], mu=spec["mu"], sigma=spec["sigma"])
    start, end = np.datetime64(spec["start"]), np.datetime64(spec["end"])
    dates = np.arange(start, end + 1)
    dates = dates[np.is_busday(dates)]
    returns, _ = gen.sample_returns(len(names), len(dates), np.random.default_rng(spec["seed"]))
    return {n: ((dates, r), np.zeros(len(dates), int)) for n, r in zip(names, returns, strict=True)}


def load_spec(path: str | Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text())
    return {k: str(v) if k.endswith("_end") else v for k, v in spec.items()}


def load_panel(spec: dict, allow_test: bool = False) -> dict[str, MarketSeries]:
    """Build every series in ``spec['series']``.

    Without ``allow_test`` all days after ``val_end`` are removed before anything else sees them.
    """
    last = np.datetime64(spec["test_end"] if allow_test else spec["val_end"])
    if "simulated" in spec:
        raw = simulated_raw(spec["simulated"], list(spec["series"]))
    else:
        raw = load_raw(Path(spec["root"]))
    panel = {}
    for name, s in spec["series"].items():
        (dates, returns), source = raw[name]
        keep = dates <= last
        fit_end = spec["train_end"] if s["role"] == "trained" else spec["val_end"]
        panel[name] = MarketSeries(
            name=name,
            group=s["group"],
            role=s["role"],
            dates=dates[keep],
            returns=returns[keep],
            fit_end=np.datetime64(fit_end),
            n_bins=spec["n_bins"],
            source=source[keep],
        )
    return panel


def trained(panel: dict[str, MarketSeries]) -> dict[str, MarketSeries]:
    return {k: v for k, v in panel.items() if v.role == "trained"}


def quality_report(series: MarketSeries) -> dict:
    """Coverage and oddities, for the committed data report. Contains no prices or returns."""
    gaps = np.diff(series.dates).astype(int)
    decade = series.dates.astype("datetime64[Y]").astype(int) // 10 * 10 + 1970
    r = series.returns
    repeats = np.flatnonzero(np.diff(np.r_[False, r == 0, False].astype(int)))
    return {
        "group": series.group,
        "role": series.role,
        "first": str(series.dates[0]),
        "last": str(series.dates[-1]),
        "n_days": len(series),
        "n_fit_days": int(series.fit_mask.sum()),
        "longest_gap_days": int(gaps.max()),
        "longest_gap_ends": str(series.dates[1:][gaps.argmax()]),
        "share_zero_returns": float((r == 0).mean()),
        "longest_zero_run": int((repeats[1::2] - repeats[::2]).max(initial=0)),
        "moves_over_15pct": [str(d) for d in series.dates[np.abs(r) > 0.15]],
        "fit_token_share": (
            np.bincount(series.tokens[series.fit_mask], minlength=series.n_bins)
            / series.fit_mask.sum()
        ).tolist(),
        "token_share_by_decade": {
            str(y): (
                np.bincount(series.tokens[decade == y], minlength=series.n_bins)
                / (decade == y).sum()
            ).tolist()
            for y in np.unique(decade)
        },
    }
