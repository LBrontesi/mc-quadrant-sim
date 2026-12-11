"""Alternative growth and inflation signals for quadrant classification.

The default quadrants split the *level* of industrial production YoY and CPI
YoY at a historical median. This module builds an AQR-style alternative,
following "Mapping Investable Return Sources to Macro Environments" (AQR
Alternative Thinking, Q4 2013) and Ilmanen, Maloney and Ross (2014):

* growth    = mean of z(CFNAI) and z(industrial-production surprise)
* inflation = mean of z(detrended CPI YoY) and z(CPI surprise)

A surprise is realized four-quarter growth minus the forecast made four
quarters earlier. AQR used proprietary consensus forecasts; here the median
forecasts of the Philadelphia Fed Survey of Professional Forecasters (SPF)
stand in for them. Unlike the original study, every normalization is causal:
the statistics at month ``t`` use only observations strictly before ``t``.

The resulting composites are dimensionless and are meant as regime-signal
columns, not as replacements for the YoY percent series that feed the macro
VAR and real-return calculations.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

SPF_BASE_URL = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
    "survey-of-professional-forecasters/data-files/files/"
)
# Median responses. INDPROD growth columns are annualized quarter-on-quarter
# percent changes of the quarterly-average index; CPI columns are already
# annualized quarter-on-quarter headline CPI inflation rates.
SPF_FILES: Mapping[str, tuple[str, str]] = {
    "indprod": ("Median_INDPROD_Growth.xlsx", "dindprod"),
    "cpi": ("median_cpi_level.xlsx", "cpi"),
}
SPF_FORECAST_HORIZONS = (3, 4, 5, 6)
AQR_COMPONENT_COLUMNS = ("cfnai_z", "ip_surprise_z", "cpi_detrended_z", "cpi_surprise_z")


def causal_zscore(values: pd.Series, min_periods: int = 36) -> pd.Series:
    """Standardize with the expanding mean and std of strictly earlier values."""

    if min_periods < 2:
        raise ValueError("min_periods must be at least 2.")
    series = pd.to_numeric(values, errors="coerce").astype(float)
    prior = series.shift(1)
    mean = prior.expanding(min_periods=min_periods).mean()
    std = prior.expanding(min_periods=min_periods).std(ddof=1)
    std = std.where(std > 1e-12)
    return (series - mean) / std


def causal_detrend(values: pd.Series, window: int = 60, min_periods: int = 24) -> pd.Series:
    """Subtract the trailing mean of strictly earlier values.

    A one-sided trailing mean is used instead of a two-sided filter such as
    Hodrick-Prescott, whose end points depend on future observations.
    """

    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError("Use 2 <= min_periods <= window.")
    series = pd.to_numeric(values, errors="coerce").astype(float)
    trend = series.shift(1).rolling(window, min_periods=min_periods).mean()
    return series - trend


def spf_four_quarter_forecast(frame: pd.DataFrame, prefix: str) -> pd.Series:
    """Return each survey's forecast of four-quarter growth, in percent.

    ``frame`` holds one row per survey with ``YEAR``, ``QUARTER`` and the
    annualized quarterly rates ``{prefix}3`` to ``{prefix}6`` (horizon 2 is
    the survey quarter, horizons 3-6 the four following quarters). The
    compounded result is the expected growth of the quarterly average from
    the survey quarter to four quarters later, indexed by the end of the
    survey quarter.
    """

    columns = {str(column).lower(): column for column in frame.columns}
    needed = ["year", "quarter", *[f"{prefix.lower()}{h}" for h in SPF_FORECAST_HORIZONS]]
    missing = [name for name in needed if name not in columns]
    if missing:
        raise KeyError(f"SPF data is missing columns: {missing}")
    rates = frame.loc[:, [columns[f"{prefix.lower()}{h}"] for h in SPF_FORECAST_HORIZONS]]
    rates = rates.apply(pd.to_numeric, errors="coerce")
    quarterly_factors = (1.0 + rates / 100.0) ** 0.25
    forecast = (quarterly_factors.prod(axis=1, min_count=len(SPF_FORECAST_HORIZONS)) - 1.0) * 100.0
    years = pd.to_numeric(frame[columns["year"]], errors="coerce").astype("Int64")
    quarters = pd.to_numeric(frame[columns["quarter"]], errors="coerce").astype("Int64")
    valid = years.notna() & quarters.notna()
    index = pd.PeriodIndex.from_fields(
        year=years[valid].astype(int).to_numpy(),
        quarter=quarters[valid].astype(int).to_numpy(),
        freq="Q",
    ).to_timestamp("Q").normalize()
    result = pd.Series(forecast[valid].to_numpy(dtype=float), index=index, name=f"{prefix}_4q_forecast")
    return result.dropna().sort_index().groupby(level=0).last()


def fetch_spf_median_forecasts(variable: str, source: str | None = None) -> pd.DataFrame:
    """Load SPF median forecasts from a local file or the Philadelphia Fed site.

    ``source`` may be a path or URL to the workbook (or a CSV export of it).
    Reading ``.xlsx`` requires ``openpyxl``.
    """

    key = str(variable).lower()
    if key not in SPF_FILES:
        raise ValueError(f"Unknown SPF variable {variable!r}; use one of {sorted(SPF_FILES)}.")
    location = source or SPF_BASE_URL + SPF_FILES[key][0]
    if str(location).lower().endswith(".csv"):
        return pd.read_csv(location)
    try:
        if str(location).startswith(("http://", "https://")):
            with urlopen(location, timeout=60) as response:
                content = io.BytesIO(response.read())
        else:
            content = location
        return pd.read_excel(content)
    except ImportError as exc:
        raise ImportError("Reading SPF workbooks requires: pip install -e '.[data]'") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"Could not load SPF {key} forecasts from {location}.") from exc


def forecast_surprise(levels: pd.Series, forecasts: pd.Series) -> pd.Series:
    """Realized four-quarter growth minus the forecast made four quarters earlier.

    ``levels`` is a monthly index level (IP or CPI). Its quarterly average is
    compared with the same quarter one year earlier; the forecast is the SPF
    survey taken in that earlier quarter. The surprise is stamped on the last
    month of the realized quarter and carried forward until the next quarter
    completes, so it is never known before the quarter's last observation.
    """

    monthly = pd.to_numeric(levels, errors="coerce").astype(float).dropna()
    if monthly.empty:
        return pd.Series(dtype=float)
    periods = monthly.index.to_period("Q")
    counts = monthly.groupby(periods).count()
    quarterly = monthly.groupby(periods).mean().loc[counts == 3]
    quarterly.index = quarterly.index.to_timestamp("Q").normalize()
    full_quarters = quarterly.asfreq("QE-DEC")
    realized = (full_quarters / full_quarters.shift(4) - 1.0) * 100.0
    prior_forecast = forecasts.reindex(full_quarters.index).shift(4)
    surprise = (realized - prior_forecast).dropna()
    month_end = monthly.index.to_period("M").to_timestamp("M")
    monthly_index = pd.DatetimeIndex(month_end.unique()).sort_values()
    stamped = surprise.copy()
    stamped.index = stamped.index.to_period("M").to_timestamp("M")
    return stamped.reindex(monthly_index.union(stamped.index)).ffill(limit=2).reindex(monthly_index)


def aqr_style_signals(
    ip_level: pd.Series,
    cpi_level: pd.Series,
    cfnai: pd.Series,
    ip_forecasts: pd.Series,
    cpi_forecasts: pd.Series,
    zscore_min_periods: int = 36,
    detrend_window: int = 60,
    require_all_components: bool = True,
) -> pd.DataFrame:
    """Build AQR-style growth and inflation composites on a monthly calendar.

    Inputs are monthly series indexed by month end (levels for IP and CPI,
    the CFNAI as published). Forecasts are quarterly SPF four-quarter
    forecasts from :func:`spf_four_quarter_forecast`. With
    ``require_all_components`` a composite is missing until both of its
    components exist, as in the original definition; otherwise the average
    of whatever components are available is used.
    """

    def month_end(series: pd.Series) -> pd.Series:  # Put every input on a month-end index.
        clean = pd.to_numeric(series, errors="coerce").astype(float)
        clean.index = pd.DatetimeIndex(clean.index).to_period("M").to_timestamp("M")
        return clean.groupby(level=0).last()

    ip_level, cpi_level, cfnai = month_end(ip_level), month_end(cpi_level), month_end(cfnai)
    index = ip_level.index.union(cpi_level.index).union(cfnai.index)
    cpi_yoy = (cpi_level / cpi_level.shift(12) - 1.0) * 100.0
    components = pd.DataFrame(
        {
            "cfnai_z": causal_zscore(cfnai, zscore_min_periods),
            "ip_surprise_z": causal_zscore(forecast_surprise(ip_level, ip_forecasts), zscore_min_periods),
            "cpi_detrended_z": causal_zscore(causal_detrend(cpi_yoy, detrend_window), zscore_min_periods),
            "cpi_surprise_z": causal_zscore(forecast_surprise(cpi_level, cpi_forecasts), zscore_min_periods),
        }
    ).reindex(index)
    growth_parts = components[["cfnai_z", "ip_surprise_z"]]
    inflation_parts = components[["cpi_detrended_z", "cpi_surprise_z"]]
    minimum = 2 if require_all_components else 1
    components["growth_aqr"] = growth_parts.mean(axis=1).where(growth_parts.notna().sum(axis=1) >= minimum)
    components["inflation_aqr"] = inflation_parts.mean(axis=1).where(
        inflation_parts.notna().sum(axis=1) >= minimum
    )
    return components


def regime_durations(labels: pd.Series) -> pd.Series:
    """Return the length of every uninterrupted run of the same label."""

    clean = labels.dropna()
    if clean.empty:
        return pd.Series(dtype=int)
    run_id = (clean != clean.shift()).cumsum()
    return clean.groupby(run_id).size().reset_index(drop=True)

