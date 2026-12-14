"""Market declines and recoveries, and how a crisis belief moves through them.

Descriptive only. Episodes are defined with hindsight from the price index and are used for
scoring, never as model inputs. Regimes are sorted by volatility, so a falling crisis belief means
the market has calmed, not that prices have recovered; both dates are reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASES = ("other", "decline", "recovery")


@dataclass(frozen=True)
class Episode:
    """Day indices. ``recovery`` is None if the old high was not regained within the data."""

    peak: int
    trough: int
    recovery: int | None
    drawdown: float  # peak to trough, positive fraction


def find_episodes(returns: np.ndarray, threshold: float = 0.20) -> list[Episode]:
    """Spells below a previous high whose deepest fall is at least ``threshold``.

    ``returns`` are daily log returns. The index before the first day counts as a high, reported
    as day 0.
    """
    level = np.cumsum(returns)
    high = np.maximum(np.maximum.accumulate(level), 0.0)
    below = level < high - 1e-12
    edges = np.flatnonzero(np.diff(np.r_[False, below, False].astype(int)))
    out = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        trough = int(start + np.argmin(level[start:stop]))
        drawdown = float(1 - np.exp(level[trough] - high[start]))
        if drawdown >= threshold:
            recovery = int(stop) if stop < len(level) else None
            out.append(Episode(max(int(start) - 1, 0), trough, recovery, drawdown))
    return out


def phase_labels(n: int, episodes: list[Episode]) -> np.ndarray:
    """Index into ``PHASES`` per day: decline is (peak, trough], recovery is (trough, recovery]."""
    out = np.zeros(n, dtype=int)
    for e in episodes:
        out[e.peak + 1 : e.trough + 1] = 1
        out[e.trough + 1 : n if e.recovery is None else e.recovery + 1] = 2
    return out


def entry_day(belief: np.ndarray, e: Episode, level: float = 0.5) -> int | None:
    """First day from the peak to the end of the episode with belief above ``level``."""
    stop = len(belief) if e.recovery is None else e.recovery + 1
    hits = np.flatnonzero(belief[e.peak : stop] > level)
    return e.peak + int(hits[0]) if len(hits) else None


def exit_day(belief: np.ndarray, e: Episode, level: float = 0.5, hold: int = 20) -> int | None:
    """First day from the trough that starts ``hold`` straight days with belief below ``level``."""
    calm = np.r_[0, np.cumsum(belief[e.trough :] < level)]
    hits = np.flatnonzero(calm[hold:] - calm[:-hold] == hold) if len(calm) > hold else []
    return e.trough + int(hits[0]) if len(hits) else None


def describe(
    dates: np.ndarray, belief: np.ndarray, episodes: list[Episode], scored: np.ndarray
) -> dict:
    """Entry and exit timing for episodes peaking on a scored day, and false alarms elsewhere.

    Delays are in trading days: entry from the peak, calm and price recovery from the trough.
    An entry delay of 0 means the belief was already above one half at the peak. Calm is None if
    the belief never entered, or never settled within the loaded days.
    """

    def day(i):
        return None if i is None else str(dates[i])

    def delay(i, start):
        return None if i is None else int(i - start)

    rows = []
    for e in episodes:
        if not scored[e.peak]:
            continue
        entry = entry_day(belief, e)
        # A belief that never entered the crisis regime cannot leave it.
        calm = None if entry is None else exit_day(belief, e)
        rows.append(
            {
                "peak": day(e.peak),
                "trough": day(e.trough),
                "price_recovery": day(e.recovery),
                "drawdown": e.drawdown,
                "entry": day(entry),
                "entry_delay": delay(entry, e.peak),
                "entry_before_trough": entry is not None and entry <= e.trough,
                "calm": day(calm),
                "calm_delay": delay(calm, e.trough),
                "price_recovery_delay": delay(e.recovery, e.trough),
            }
        )
    quiet = scored & (phase_labels(len(belief), episodes) == 0)
    alarm = belief > 0.5
    starts = alarm & ~np.r_[False, alarm[:-1]]
    return {
        "episodes": rows,
        "false_alarms": {
            "quiet_days": int(quiet.sum()),
            "share_of_quiet_days": float(alarm[quiet].mean()) if quiet.any() else None,
            "alarms_started": int((starts & quiet).sum()),
        },
    }


def phase_errors(
    phases: np.ndarray, scored: np.ndarray, target: np.ndarray, forecasts: dict[str, list]
) -> dict:
    """Volatility-forecast MSE by the phase the forecast day lies in, averaged over seeds."""
    out = {}
    for k, phase in enumerate(PHASES):
        days = scored & (phases == k)
        out[phase] = {"n_days": int(days.sum())}
        if days.any():
            out[phase]["mse"] = {
                name: float(np.mean([np.mean((target - f)[days] ** 2) for f in runs]))
                for name, runs in forecasts.items()
            }
    return out


def study(
    dates: np.ndarray,
    returns: np.ndarray,
    beliefs: dict[str, list[np.ndarray]],
    scored: np.ndarray,
    forecast_days: np.ndarray,
    target: np.ndarray,
    forecasts: dict[str, list[np.ndarray]],
) -> dict:
    """Episodes, crisis-belief timing and forecast error by phase for one series.

    ``beliefs`` holds daily crisis beliefs per source, one array per seed; timing is computed from
    the seed average, and per seed where there are several. Episodes come from the whole price
    history up to the last loaded day, so a fall that starts late may still be unfinished.
    """
    episodes = find_episodes(returns)
    timing = {}
    for name, runs in beliefs.items():
        timing[name] = describe(dates, np.mean(runs, axis=0), episodes, scored)
        if len(runs) > 1:
            each = [describe(dates, b, episodes, scored) for b in runs]
            for i, row in enumerate(timing[name]["episodes"]):
                for key in ("entry_delay", "calm_delay"):
                    row[f"{key}_by_seed"] = [e["episodes"][i][key] for e in each]
            timing[name]["false_alarms"]["share_by_seed"] = [
                e["false_alarms"]["share_of_quiet_days"] for e in each
            ]
    phases = phase_labels(len(returns), episodes)
    return {
        "timing": timing,
        "forecast_error_by_phase": phase_errors(phases, forecast_days, target, forecasts),
    }
