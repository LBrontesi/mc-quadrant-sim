"""Long-history total-return proxies built from public historical data.

These extend selected ETFs before their inception with *observed* market data,
not simulated returns:

- ``SPY`` <- US stock market total return (Kenneth French data library,
  ``Mkt-RF + RF``, monthly from July 1926). Includes dividends.
- ``IEF`` <- average of 7- and 10-year constant-maturity Treasury par-bond
  returns rebuilt from FRED month-end yields (``DGS7`` from 1969; ``DGS10``
  alone from 1962 until then).
- ``SHY`` <- average of 1- and 3-year Treasury par-bond returns rebuilt from
  FRED month-end yields (``DGS1`` and ``DGS3``, from 1962).

A rebuilt par bond is bought at last month's yield, repriced at this month's
yield with one month less to maturity, and earns one month of coupon. This
ignores roll-down, so it runs below the ETFs by roughly 0.1-0.7% a year.
Proxies fill only the months before an ETF's first complete month, so
observed ETF returns always take precedence.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable, Mapping
from functools import lru_cache
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

FRENCH_FACTORS_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
)
_MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024

LONG_HISTORY_PROXIES: dict[str, str] = {
    "SPY": "us_equity_total_return",
    "IEF": "treasury_7_10y",
    "SHY": "treasury_1_3y",
}
PROXY_DESCRIPTIONS: dict[str, str] = {
    "us_equity_total_return": "US stock market total return (Kenneth French data library)",
    "treasury_7_10y": "7-10 year Treasury total return rebuilt from FRED yields",
    "treasury_1_3y": "1-3 year Treasury total return rebuilt from FRED yields",
}
_TREASURY_SERIES = {"treasury_7_10y": ("DGS7", "DGS10"), "treasury_1_3y": ("DGS1", "DGS3")}
_MATURITIES = {"DGS1": 1.0, "DGS3": 3.0, "DGS7": 7.0, "DGS10": 10.0}


def parse_french_factors(text: str) -> pd.DataFrame:
    """Parse the monthly block of ``F-F_Research_Data_Factors.csv``.

    Returns month-end-indexed decimal ``mkt_rf`` and ``rf``. Annual rows
    (four-digit years) and header text are ignored; malformed monthly rows
    raise rather than being skipped silently.
    """

    rows: list[tuple[pd.Timestamp, float, float]] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5 or len(parts[0]) != 6 or not parts[0].isdigit():
            continue
        year, month = int(parts[0][:4]), int(parts[0][4:])
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month in French factors file: {parts[0]}")
        try:
            mkt_rf, rf = float(parts[1]), float(parts[4])
        except ValueError as exc:
            raise ValueError(f"Invalid French factors row: {line!r}") from exc
        rows.append((pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0), mkt_rf, rf))
    if not rows:
        raise ValueError("No monthly rows found in the French factors file.")
    frame = pd.DataFrame(rows, columns=["date", "mkt_rf", "rf"]).set_index("date").sort_index()
    if frame.index.has_duplicates:
        raise ValueError("French factors file contains duplicate months.")
    values = frame / 100.0
    if (values["mkt_rf"] + values["rf"] <= -1.0).any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("French factors file contains invalid returns.")
    return values


@lru_cache(maxsize=1)
def fetch_french_factors(url: str = FRENCH_FACTORS_URL, timeout: float = 30.0) -> pd.DataFrame:
    """Download and parse the monthly Fama-French factors (about 13 KB zipped)."""

    request = Request(url, headers={"User-Agent": "mc-quadrant-sim"})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read(_MAX_DOWNLOAD_BYTES + 1)
    except OSError as exc:
        raise ValueError("Could not download the Kenneth French factors file.") from exc
    if len(payload) > _MAX_DOWNLOAD_BYTES:
        raise ValueError("The Kenneth French factors file is unexpectedly large.")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError("Expected one CSV file in the French factors archive.")
            text = archive.read(names[0]).decode("ascii")
    except (zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise ValueError("The Kenneth French factors file could not be read.") from exc
    return parse_french_factors(text)


def us_equity_log_returns(factors: pd.DataFrame) -> pd.Series:
    """Monthly log total return of the US stock market from French factors."""

    return np.log1p(factors["mkt_rf"] + factors["rf"]).rename("us_equity_total_return")


def par_bond_log_returns(yields_percent: pd.Series, maturity_years: float) -> pd.Series:
    """Monthly log return of a constant-maturity par bond from month-end yields."""

    if maturity_years <= 1.0 / 12.0:
        raise ValueError("maturity_years must exceed one month.")
    previous = pd.to_numeric(yields_percent, errors="coerce").shift(1) / 100.0
    current = pd.to_numeric(yields_percent, errors="coerce") / 100.0
    periods = 2.0 * (maturity_years - 1.0 / 12.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        discount = (1.0 + current / 2.0) ** (-periods)
        coupon_value = np.where(current.abs() > 1e-12, previous / current * (1.0 - discount),
                                previous / 2.0 * periods)
    price = pd.Series(coupon_value, index=current.index) + discount
    simple = price - 1.0 + previous / 12.0
    return np.log1p(simple)


def treasury_log_returns(yields: pd.DataFrame, kind: str) -> pd.Series:
    """Equal-weight average of two rebuilt par bonds; the longer one alone where the shorter is missing."""

    short_code, long_code = _TREASURY_SERIES[kind]
    long_returns = par_bond_log_returns(yields[long_code], _MATURITIES[long_code])
    short_returns = par_bond_log_returns(yields[short_code], _MATURITIES[short_code])
    both = np.log((np.exp(short_returns) + np.exp(long_returns)) / 2.0)
    combined = both.where(short_returns.notna() & long_returns.notna(), long_returns)
    return combined.rename(kind)


def required_fred_series(assets: Iterable[str]) -> tuple[str, ...]:
    codes: list[str] = []
    for asset in assets:
        kind = LONG_HISTORY_PROXIES.get(asset)
        if kind in _TREASURY_SERIES:
            codes.extend(code for code in _TREASURY_SERIES[kind] if code not in codes)
    return tuple(codes)


def proxy_log_returns(
    assets: Iterable[str],
    month_end_yields: pd.DataFrame | None,
    french_factors: pd.DataFrame | None,
) -> dict[str, pd.Series]:
    """Monthly log-return proxies for the supported assets among ``assets``."""

    proxies: dict[str, pd.Series] = {}
    for asset in assets:
        kind = LONG_HISTORY_PROXIES.get(asset)
        if kind == "us_equity_total_return":
            if french_factors is None:
                raise ValueError("US equity long history requires the French factors data.")
            proxies[asset] = us_equity_log_returns(french_factors)
        elif kind in _TREASURY_SERIES:
            if month_end_yields is None:
                raise ValueError("Treasury long history requires FRED yields.")
            proxies[asset] = treasury_log_returns(month_end_yields, kind)
    return {asset: series.dropna() for asset, series in proxies.items()}


def splice_long_history(
    returns: pd.DataFrame,
    first_price_dates: Mapping[str, pd.Timestamp],
    proxies: Mapping[str, pd.Series],
    start: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Fill months before each asset's first complete month with proxy returns.

    The month containing an asset's first price is partial (its first daily
    return is undefined), so it is replaced by the proxy's full-month return.
    Only months from ``start`` onward are added. Returns the extended monthly
    returns and a per-asset report.
    """

    extended = returns.copy()
    report: dict[str, dict[str, object]] = {}
    for asset, proxy in proxies.items():
        if asset not in extended.columns or proxy.empty:
            continue
        first_price = first_price_dates.get(asset)
        if first_price is None or pd.isna(first_price):
            continue
        cutoff = pd.Timestamp(first_price) + pd.offsets.MonthEnd(0)
        if cutoff <= pd.Timestamp(start) + pd.offsets.MonthEnd(0):
            continue  # the asset already covers the requested window
        fill = proxy.loc[(proxy.index >= start) & (proxy.index <= cutoff)]
        if fill.empty:
            continue
        extended = extended.reindex(extended.index.union(fill.index)).sort_index()
        extended.loc[fill.index, asset] = fill.to_numpy(dtype=float)
        kind = LONG_HISTORY_PROXIES[asset]
        report[asset] = {
            "proxy": kind,
            "description": PROXY_DESCRIPTIONS[kind],
            "proxy_start": fill.index.min().strftime("%Y-%m"),
            "proxy_end": fill.index.max().strftime("%Y-%m"),
            "proxy_months": int(len(fill)),
        }
    return extended, report
