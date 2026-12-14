"""Download and parse the raw Phase 2 series.

Raw files are cached under a gitignored directory and never committed. ``manifest`` records
what was downloaded (URL, SHA-256, vintage) so a later download can be compared with it.

Every parser returns ``(dates, returns)``: datetime64[D] dates and daily log returns, where each
return runs from the previous available observation to that date.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np

Series = tuple[np.ndarray, np.ndarray]

_FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
_BOE = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
    "&Datefrom=01/Jan/1963&Dateto=now&SeriesCodes={}&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
)
_YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&period1=0&period2={}"
MANUAL = ("GLD.json", "VEIEX.json")


def raw_files(end: str) -> dict[str, str]:
    """Cache file name -> URL. ``end`` is the last date requested where the source allows it."""
    stop = int(dt.datetime.fromisoformat(end).replace(tzinfo=dt.UTC).timestamp()) + 2 * 86400
    files = {
        f"{name}.zip": _FRENCH.format(name)
        for name in (
            "F-F_Research_Data_Factors_daily",
            "5_Industry_Portfolios_daily",
            "49_Industry_Portfolios_daily",
            "Developed_ex_US_3_Factors_Daily",
        )
    }
    files |= {f"{s}.csv": _FRED.format(s) for s in ("DGS10", "DTWEXM", "DTWEXAFEGS")}
    files["XUDLGPD.csv"] = _BOE.format("XUDLGPD")
    files |= {name: _YAHOO.format(name.removesuffix(".json"), stop) for name in MANUAL}
    return files


def download(root: str | Path, end: str, force: bool = False) -> list[str]:
    """Fetch missing raw files with curl; returns the files that have to be saved by hand.

    Yahoo rejects clients that identify themselves as scripts, so its files are not fetched
    here: open the printed URL in a browser and save the response under the given name.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    by_hand = []
    for name, url in raw_files(end).items():
        path = root / name
        if path.exists() and not force:
            continue
        if name in MANUAL:
            if not path.exists():
                by_hand.append(name)
                print(f"save by hand as {path}: {url}")
            continue
        partial = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "-m", "120", "-o", str(partial), url], check=True)
        partial.replace(path)
        print(f"downloaded {name} ({path.stat().st_size:,} bytes)")
    return by_hand


# ------------------------------------------------------------------------------- parsers
def _log_returns(dates: list[str], prices: list[float]) -> Series:
    d = np.array(dates, dtype="datetime64[D]")
    p = np.array(prices, dtype=np.float64)
    if not (np.diff(d) > np.timedelta64(0, "D")).all():
        raise ValueError("dates must be strictly increasing")
    if not (np.isfinite(p) & (p > 0)).all():
        raise ValueError("prices must be positive")
    return d[1:], np.diff(np.log(p))


def parse_french(raw: bytes, columns: list[str]) -> Series:
    """Log return of the sum of ``columns`` (percent simple returns) in the file's first table.

    Industry files hold a value-weighted table followed by an equal-weighted one; parsing stops
    when the dates restart. Rows where any requested column is missing (-99.99) are dropped.
    """
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0]).decode("latin1")
    header, dates, rows = None, [], []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if re.fullmatch(r"\d{8}", cells[0]):
            if dates and cells[0] <= dates[-1]:
                break
            dates.append(cells[0])
            rows.append([float(c) for c in cells[1:] if c])
        elif header is None and cells[0] == "" and len(cells) > 1:
            header = cells[1:]
        elif dates:
            break
    if header is None or not dates:
        raise ValueError("no daily table found")
    x = np.array(rows)[:, [header.index(c) for c in columns]]
    keep = (x > -99).all(1)
    d = np.array([f"{s[:4]}-{s[4:6]}-{s[6:]}" for s in dates], dtype="datetime64[D]")
    return d[keep], np.log1p(x[keep].sum(1) / 100)


def french_vintage(raw: bytes) -> str | None:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        match = re.search(rb"created (?:by )?using the (\d{6} \w+)", z.read(z.namelist()[0]))
    return match[1].decode() if match else None


def _fred_levels(raw: bytes) -> tuple[list[str], list[float]]:
    rows = [r for r in list(csv.reader(io.StringIO(raw.decode())))[1:] if r[1] not in ("", ".")]
    return [r[0] for r in rows], [float(r[1]) for r in rows]


def parse_fred_level(raw: bytes) -> Series:
    return _log_returns(*_fred_levels(raw))


def par_bond_return(y0: np.ndarray, y1: np.ndarray, years: int = 10) -> np.ndarray:
    """Simple return of a par bond bought at yield ``y0`` (percent) and repriced at ``y1``.

    Semi-annual coupons, constant maturity, plus one trading day of carry.
    """
    c, r, n = np.asarray(y0) / 200, np.asarray(y1) / 200, 2 * years
    discount = (1 + r) ** -n
    return c * (1 - discount) / r + discount - 1 + np.asarray(y0) / 100 / 252


def parse_fred_bond(raw: bytes) -> Series:
    dates, y = _fred_levels(raw)
    y = np.array(y)
    return np.array(dates[1:], dtype="datetime64[D]"), np.log1p(par_bond_return(y[:-1], y[1:]))


def parse_boe(raw: bytes) -> Series:
    rows = [r for r in list(csv.reader(io.StringIO(raw.decode())))[1:] if len(r) > 1 and r[1]]
    dates = [dt.datetime.strptime(r[0], "%d %b %Y").date().isoformat() for r in rows]
    return _log_returns(dates, [float(r[1]) for r in rows])


def parse_yahoo(raw: bytes) -> Series:
    """Dividend- and split-adjusted closes, dated in the exchange's time zone."""
    result = json.loads(raw)["chart"]["result"][0]
    offset = result["meta"]["gmtoffset"]
    levels = {}
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    for stamp, price in zip(result["timestamp"], adjusted, strict=True):
        if price:
            levels[dt.datetime.fromtimestamp(stamp + offset, dt.UTC).date().isoformat()] = price
    return _log_returns(list(levels), list(levels.values()))


def join(first: Series, second: Series, last_first: str) -> tuple[Series, np.ndarray]:
    """``first`` up to and including ``last_first``, then ``second``, plus a source index.

    Returns are computed within each source beforehand, so no return spans the two sources.
    """
    cut = np.datetime64(last_first)
    a, b = first[0] <= cut, second[0] > cut
    dates = np.concatenate([first[0][a], second[0][b]])
    returns = np.concatenate([first[1][a], second[1][b]])
    return (dates, returns), np.r_[np.zeros(a.sum(), int), np.ones(b.sum(), int)]


# ------------------------------------------------------------------------------- series
MARKET = ["Mkt-RF", "RF"]


def load_raw(root: str | Path) -> dict[str, tuple[Series, np.ndarray]]:
    """All Phase 2 series by name, each with a per-day source index."""
    root = Path(root)

    def read(name: str) -> bytes:
        path = root / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `regime-lens data --download` first")
        return path.read_bytes()

    us = read("F-F_Research_Data_Factors_daily.zip")
    industries = read("5_Industry_Portfolios_daily.zip")
    single = {"us_market": parse_french(us, MARKET)}
    for name, column in (
        ("us_consumer", "Cnsmr"),
        ("us_manufacturing", "Manuf"),
        ("us_hitec", "HiTec"),
        ("us_health", "Hlth"),
        ("us_other", "Other"),
    ):
        single[name] = parse_french(industries, [column])
    single["gold_miners"] = parse_french(read("49_Industry_Portfolios_daily.zip"), ["Gold"])
    single["us_treasury_10y"] = parse_fred_bond(read("DGS10.csv"))
    single["developed_ex_us"] = parse_french(read("Developed_ex_US_3_Factors_Daily.zip"), MARKET)
    single["emerging"] = parse_yahoo(read("VEIEX.json"))
    out = {k: (v, np.zeros(len(v[0]), int)) for k, v in single.items()}
    out["gold"] = join(
        parse_boe(read("XUDLGPD.csv")), parse_yahoo(read("GLD.json")), last_first="2017-05-26"
    )
    out["us_dollar"] = join(
        parse_fred_level(read("DTWEXM.csv")),
        parse_fred_level(read("DTWEXAFEGS.csv")),
        last_first="2019-12-31",
    )
    return out


def manifest(root: str | Path, end: str) -> dict:
    root, files = Path(root), {}
    for name, url in raw_files(end).items():
        raw = (root / name).read_bytes()
        files[name] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        if name.endswith(".zip"):
            files[name]["vintage"] = french_vintage(raw)
    return files
