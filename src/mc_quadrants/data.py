from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import timedelta
from functools import lru_cache
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from mc_quadrants.backfill import (
    DEFAULT_ANCHOR_UNIVERSE,
    simulate_regime_conditioned_pre_inception_returns,
)
from mc_quadrants.mnts import fit_mnts_parameters, sample_mnts_subordinators
from mc_quadrants.types import RegimeMoments


def read_prices_csv(path: str, date_col: str = "Date") -> pd.DataFrame:
    """Read a wide price CSV with one date column and one column per asset."""

    prices = pd.read_csv(path, parse_dates=[date_col])
    return prices.set_index(date_col).sort_index()


def read_macro_csv(path: str, date_col: str = "Date") -> pd.DataFrame:
    """Read a macro CSV with one date column and macro indicator columns."""

    macro = pd.read_csv(path, parse_dates=[date_col])
    return macro.set_index(date_col).sort_index()


def prices_to_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """Convert prices to log or simple returns."""

    method = str(method).lower()
    if method not in {"log", "simple"}:
        raise ValueError("method must be 'log' or 'simple'.")
    if prices.empty:
        raise ValueError("prices must contain at least one row.")
    if prices.index.has_duplicates:
        raise ValueError("prices must not contain duplicate dates.")
    try:
        numeric_prices = prices.sort_index().apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("prices must contain only numeric values.") from exc
    values = numeric_prices.to_numpy(dtype=float)
    invalid = np.isinf(values) | (np.isfinite(values) & (values <= 0))
    if invalid.any():
        raise ValueError("Price levels must be finite and greater than zero when present.")
    if method == "log":
        return np.log(numeric_prices / numeric_prices.shift(1))
    if method == "simple":
        return numeric_prices.pct_change()


def backfill_prices(
    prices: pd.DataFrame,
    historical_proxies: Mapping[str, pd.Series | pd.DataFrame],
) -> pd.DataFrame:
    """Fill missing asset history with level-scaled proxy series.

    Primary observations always win. Each proxy must overlap its asset at
    least once so its level can be scaled to the primary series; the proxy is
    then used only where the primary value is missing.
    """

    if prices.index.has_duplicates:
        raise ValueError("prices must not contain duplicate dates.")

    extended = prices.sort_index().copy()
    for asset, proxy in historical_proxies.items():
        asset = str(asset).strip()
        if not asset:
            raise ValueError("Historical proxy asset names must not be empty.")

        if isinstance(proxy, pd.DataFrame):
            if proxy.shape[1] != 1:
                raise ValueError(f"Historical proxy for {asset} must contain exactly one series.")
            proxy_series = proxy.iloc[:, 0]
        else:
            proxy_series = proxy
        if not isinstance(proxy_series, pd.Series):
            raise TypeError(f"Historical proxy for {asset} must be a Series or one-column DataFrame.")
        if proxy_series.index.has_duplicates:
            raise ValueError(f"Historical proxy for {asset} has duplicate dates.")

        try:
            proxy_series = proxy_series.sort_index().apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Historical proxy for {asset} must be numeric.") from exc
        proxy_values = proxy_series.to_numpy(dtype=float)
        invalid = np.isinf(proxy_values) | (np.isfinite(proxy_values) & (proxy_values <= 0))
        if invalid.any():
            raise ValueError(f"Historical proxy for {asset} contains invalid price levels.")

        if asset not in extended.columns:
            extended[asset] = np.nan
        extended = extended.reindex(extended.index.union(proxy_series.index)).sort_index()
        overlap = pd.concat(
            [extended[asset].rename("primary"), proxy_series.rename("proxy")],
            axis=1,
            join="inner",
        ).dropna()
        if overlap.empty:
            raise ValueError(f"Historical proxy for {asset} must overlap the primary price history.")

        primary_anchor, proxy_anchor = overlap.iloc[-1].to_numpy(dtype=float)
        if primary_anchor <= 0 or proxy_anchor <= 0:
            raise ValueError(f"Historical proxy for {asset} has a non-positive overlap value.")
        scaled_proxy = proxy_series * (primary_anchor / proxy_anchor)
        extended[asset] = extended[asset].combine_first(scaled_proxy)

    return extended.sort_index()


def simulate_pre_inception_returns(
    returns: pd.DataFrame,
    assets: Sequence[str] | str,
    start: str | pd.Timestamp,
    random_seed: int = 42,
    frequency: str = "ME",
) -> pd.DataFrame:
    """Generate source-labeled monthly returns before each asset's inception.

    The observed return mean and covariance are used as calibration inputs. A
    generated series ends immediately before the first observed return for its
    asset, so it cannot overwrite or overlap the observed source.
    """

    if returns.empty:
        raise ValueError("returns must contain at least one row.")
    if returns.index.has_duplicates:
        raise ValueError("returns must not contain duplicate dates.")

    raw_assets = (assets,) if isinstance(assets, str) else assets
    asset_list = list(dict.fromkeys(str(asset).strip() for asset in raw_assets))
    if not asset_list or any(not asset for asset in asset_list):
        raise ValueError("At least one non-empty asset is required.")
    missing_assets = [asset for asset in asset_list if asset not in returns.columns]
    if missing_assets:
        raise KeyError(f"Returns are missing synthetic assets: {', '.join(missing_assets)}")

    try:
        observed = returns.sort_index().loc[:, asset_list].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must contain only numeric values.") from exc
    if np.isinf(observed.to_numpy(dtype=float)).any():
        raise ValueError("returns must contain only finite values.")

    first_observations: dict[str, pd.Timestamp] = {}
    for asset in asset_list:
        valid = observed[asset].dropna()
        if len(valid) < 2:
            raise ValueError(f"At least two observed returns are required for synthetic asset: {asset}")
        first_observations[asset] = pd.Timestamp(valid.index[0])

    first_observation = max(first_observations.values())
    start_period = pd.Timestamp(start).to_period("M").to_timestamp("M")
    end_period = first_observation - pd.offsets.MonthEnd(1)
    columns = [f"{asset}_SIM" for asset in asset_list]
    if start_period > end_period:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name=observed.index.name))
    simulation_index = pd.date_range(start_period, end_period, freq=frequency)

    means = observed.mean().to_numpy(dtype=float)
    covariance = observed.cov().reindex(index=asset_list, columns=asset_list)
    variances = observed.var(ddof=1).to_numpy(dtype=float)
    covariance_values = covariance.to_numpy(dtype=float)
    for index, variance in enumerate(variances):
        if not np.isfinite(covariance_values[index, index]):
            covariance_values[index, index] = variance if np.isfinite(variance) else 0.0
    covariance_values = np.nan_to_num(covariance_values, nan=0.0, posinf=0.0, neginf=0.0)
    covariance_values = (covariance_values + covariance_values.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_values)
    covariance_values = (eigenvectors * np.clip(eigenvalues, 1e-12, None)) @ eigenvectors.T
    covariance_values = (covariance_values + covariance_values.T) / 2.0

    volatility = np.sqrt(np.maximum(np.diag(covariance_values), 1e-12))
    correlation_values = covariance_values / np.outer(volatility, volatility)
    np.fill_diagonal(correlation_values, 1.0)
    moments = RegimeMoments(
        mean=pd.Series(means, index=asset_list),
        covariance=pd.DataFrame(covariance_values, index=asset_list, columns=asset_list),
        correlation=pd.DataFrame(correlation_values, index=asset_list, columns=asset_list),
        observations=int(observed.dropna().shape[0]),
    )
    calibration_values = observed.dropna()
    parameters = fit_mnts_parameters(
        moments,
        calibration_values,
        calibration_values,
    )
    rng = np.random.default_rng(random_seed)
    subordinator = sample_mnts_subordinators(
        rng,
        len(simulation_index),
        parameters.tail_index,
        parameters.tempering,
    )
    skewness = parameters.skewness.reindex(asset_list).to_numpy(dtype=float)
    variance_t = (2.0 - parameters.tail_index) / (2.0 * parameters.tempering)
    gaussian_scale = np.sqrt(np.maximum(1.0 - skewness**2 * variance_t, 1e-10))
    correlation_factor = np.linalg.cholesky(
        parameters.gaussian_correlation.to_numpy(dtype=float)
        + np.eye(len(asset_list)) * 1e-10
    )
    latent = rng.standard_normal((len(simulation_index), len(asset_list))) @ correlation_factor.T
    standardized = (
        skewness * (subordinator[:, None] - 1.0)
        + np.sqrt(subordinator)[:, None] * gaussian_scale * latent
    )
    draws = means + standardized * volatility

    simulated = pd.DataFrame(np.nan, index=simulation_index, columns=columns)
    for index, asset in enumerate(asset_list):
        asset_dates = simulation_index < first_observations[asset]
        simulated.loc[asset_dates, f"{asset}_SIM"] = draws[asset_dates, index]
    simulated.index.name = observed.index.name
    return simulated


def combine_observed_and_simulated_returns(
    observed_returns: pd.DataFrame,
    simulated_returns: pd.DataFrame,
    simulation_suffix: str = "_SIM",
    stitched_suffix: str = "SIM",
) -> pd.DataFrame:
    """Keep source columns and add a full stitched ``ASSETSIM`` series."""

    if observed_returns.index.has_duplicates or simulated_returns.index.has_duplicates:
        raise ValueError("Observed and simulated returns must not contain duplicate dates.")
    if not simulation_suffix or not stitched_suffix:
        raise ValueError("Source suffixes must not be empty.")

    simulated = simulated_returns.sort_index()
    combined_index = observed_returns.index.union(simulated.index)
    combined = observed_returns.sort_index().reindex(combined_index)
    for simulation_column in simulated.columns:
        if not str(simulation_column).endswith(simulation_suffix):
            raise ValueError(f"Simulated return column must end with {simulation_suffix}: {simulation_column}")
        asset = str(simulation_column)[: -len(simulation_suffix)]
        if asset not in combined.columns:
            raise KeyError(f"Observed returns are missing simulated asset: {asset}")
        stitched_column = f"{asset}{stitched_suffix}"
        if stitched_column in combined.columns:
            raise ValueError(f"Stitched return column already exists: {stitched_column}")
        simulated_series = simulated[simulation_column].reindex(combined_index)
        combined[simulation_column] = simulated_series
        combined[stitched_column] = combined[asset].combine_first(simulated_series)

    return combined.sort_index()


def convert_returns_to_base_currency(
    returns: pd.DataFrame,
    asset_currencies: Mapping[str, str] | None = None,
    base_currency: str = "USD",
    fx_rates: pd.DataFrame | None = None,
    fx_quote: str = "base_per_foreign",
    default_asset_currency: str = "USD",
    fx_frequency: str = "ME",
) -> pd.DataFrame:
    """Convert log returns into a base currency using historical FX levels.

    ``fx_rates`` must contain positive levels quoted as base-currency units per
    unit of foreign currency, such as ``EURUSD=X`` for EUR assets in a USD
    portfolio. A static spot quote changes the value level but cannot model FX
    risk, so historical levels are required whenever a foreign asset is used.
    """

    if returns.empty:
        raise ValueError("returns must contain at least one row.")
    if returns.index.has_duplicates:
        raise ValueError("returns must not contain duplicate dates.")
    if fx_quote not in {"base_per_foreign", "foreign_per_base"}:
        raise ValueError("fx_quote must be 'base_per_foreign' or 'foreign_per_base'.")

    base = str(base_currency).strip().upper()
    default = str(default_asset_currency).strip().upper()
    if len(base) != 3 or len(default) != 3:
        raise ValueError("Currency codes must be three-letter ISO codes.")

    currencies = {str(asset).strip().upper(): str(currency).strip().upper() for asset, currency in (asset_currencies or {}).items()}
    normalized_returns = returns.sort_index().copy()
    foreign_assets: dict[str, str] = {}
    for asset in normalized_returns.columns:
        asset_name = str(asset).strip().upper()
        base_asset = asset_name.removesuffix("_SIM").removesuffix("SIM")
        currency = currencies.get(asset_name, currencies.get(base_asset, default))
        if len(currency) != 3:
            raise ValueError(f"Invalid currency for asset {asset}: {currency}")
        if currency != base:
            foreign_assets[asset] = currency

    if not foreign_assets:
        return normalized_returns
    if fx_rates is None:
        raise ValueError(
            f"Historical FX rates are required to convert {base} portfolio returns from: "
            + ", ".join(sorted(set(foreign_assets.values())))
        )
    if not isinstance(fx_rates.index, pd.DatetimeIndex) or fx_rates.index.has_duplicates:
        raise ValueError("fx_rates must use a unique DatetimeIndex.")
    try:
        levels = fx_rates.sort_index().apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("fx_rates must contain only numeric values.") from exc
    levels.columns = [str(column).strip().upper() for column in levels.columns]
    level_values = levels.to_numpy(dtype=float)
    invalid = np.isinf(level_values) | (np.isfinite(level_values) & (level_values <= 0))
    if invalid.any():
        raise ValueError("fx_rates must contain positive finite levels when present.")

    missing_currencies = sorted(set(foreign_assets.values()).difference(levels.columns))
    if missing_currencies:
        raise KeyError(f"FX rates are missing currencies: {', '.join(missing_currencies)}")
    period_levels = levels.ffill().resample(fx_frequency).last()
    fx_returns = np.log(period_levels / period_levels.shift(1))
    aligned_fx_returns = fx_returns.reindex(normalized_returns.index, method="ffill").fillna(0.0)

    converted = normalized_returns.copy()
    for asset, currency in foreign_assets.items():
        adjustment = aligned_fx_returns[currency]
        if fx_quote == "base_per_foreign":
            converted[asset] = converted[asset] + adjustment
        else:
            converted[asset] = converted[asset] - adjustment
    return converted


def fetch_yahoo_fx_rates(
    currencies: Sequence[str],
    base_currency: str,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch Yahoo FX levels quoted as base currency per foreign currency."""

    base = str(base_currency).strip().upper()
    requested = list(dict.fromkeys(str(currency).strip().upper() for currency in currencies))
    requested = [currency for currency in requested if currency and currency != base]
    if len(base) != 3 or any(len(currency) != 3 for currency in requested):
        raise ValueError("Currency codes must be three-letter ISO codes.")
    if not requested:
        return pd.DataFrame()

    frames: dict[str, pd.Series] = {}
    missing: list[str] = []
    for currency in requested:
        direct_ticker = f"{currency}{base}=X"
        inverse_ticker = f"{base}{currency}=X"
        direct = fetch_yahoo_prices([direct_ticker], start=start, end=end)
        direct_column = direct_ticker.upper()
        if direct_column in direct.columns and direct[direct_column].notna().sum() >= 2:
            frames[currency] = direct[direct_column].rename(currency)
            continue

        inverse = fetch_yahoo_prices([inverse_ticker], start=start, end=end)
        inverse_column = inverse_ticker.upper()
        if inverse_column in inverse.columns and inverse[inverse_column].notna().sum() >= 2:
            frames[currency] = (1.0 / inverse[inverse_column]).rename(currency)
        else:
            missing.append(currency)

    if missing:
        raise ValueError(f"Yahoo Finance returned no usable FX history for: {', '.join(missing)}")
    return pd.concat(frames.values(), axis=1).sort_index()


def fetch_yahoo_prices(
    tickers: Sequence[str] | str,
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted prices with yfinance when the optional dependency is installed."""

    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install optional dependency with: pip install -e '.[data]'") from exc

    ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)
    ticker_list = list(dict.fromkeys(str(ticker).strip().upper() for ticker in ticker_list if str(ticker).strip()))
    if not ticker_list:
        raise ValueError("At least one Yahoo Finance ticker is required.")
    data = yf.download(
        ticker_list,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
    )

    if isinstance(data.columns, pd.MultiIndex):
        price_field = "Close" if auto_adjust else "Adj Close"
        if price_field not in data.columns.get_level_values(0):
            price_field = "Close"
        prices = data[price_field]
    else:
        price_field = "Close" if auto_adjust else "Adj Close"
        if isinstance(data, pd.Series):
            prices = data.to_frame(name=ticker_list[0])
        elif price_field in data.columns:
            prices = data[[price_field]].rename(columns={price_field: ticker_list[0]})
        elif "Close" in data.columns:
            prices = data[["Close"]].rename(columns={"Close": ticker_list[0]})
        else:
            prices = data

    return prices.dropna(how="all").sort_index()


def fetch_fred_initial_release(
    series: Mapping[str, str],
    start: str,
    end: str | None = None,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Fetch ALFRED initial-release observations and their availability dates.

    FRED's ``output_type=4`` returns the first published value instead of the
    latest revised history. Release dates are retained in ``frame.attrs`` so
    callers can align information by when it became available to investors.
    The API key is read from ``FRED_API_KEY`` when not passed explicitly.
    """

    key = str(api_key or os.environ.get("FRED_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "Initial-release ALFRED data requires the server environment variable FRED_API_KEY."
        )
    frames: list[pd.Series] = []
    release_frames: list[pd.Series] = []
    for output_name, fred_code in series.items():
        query = urlencode(
            {
                "series_id": fred_code,
                "api_key": key,
                "file_type": "json",
                "output_type": 4,
                "observation_start": pd.Timestamp(start).strftime("%Y-%m-%d"),
                "observation_end": (
                    pd.Timestamp(end).strftime("%Y-%m-%d") if end else "9999-12-31"
                ),
            }
        )
        try:
            with urlopen(
                f"https://api.stlouisfed.org/fred/series/observations?{query}",
                timeout=30,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"FRED API request failed for {fred_code}.") from exc
        if payload.get("error_message"):
            raise ValueError(f"FRED API error for {fred_code}: {payload['error_message']}")
        observations = payload.get("observations", [])
        values: dict[pd.Timestamp, float] = {}
        releases: dict[pd.Timestamp, pd.Timestamp] = {}
        for observation in observations:
            raw_value = observation.get("value")
            if raw_value in {None, "."}:
                continue
            observation_date = pd.Timestamp(observation["date"])
            values[observation_date] = float(raw_value)
            releases[observation_date] = pd.Timestamp(observation["realtime_start"])
        frames.append(pd.Series(values, name=output_name, dtype=float))
        release_frames.append(pd.Series(releases, name=output_name, dtype="datetime64[ns]"))

    result = pd.concat(frames, axis=1).sort_index()
    result.attrs["release_dates"] = pd.concat(release_frames, axis=1).sort_index()
    result.attrs["data_vintage"] = "initial_release"
    result.attrs["point_in_time"] = True
    return result


def align_macro_to_availability(macro: pd.DataFrame) -> pd.DataFrame:
    """Move macro observations to the month when every input was available."""

    release_dates = macro.attrs.get("release_dates")
    if not isinstance(release_dates, pd.DataFrame) or release_dates.empty:
        result = macro.copy()
        result.attrs.update(macro.attrs)
        return result
    aligned_release_dates = release_dates.reindex(index=macro.index, columns=macro.columns)
    availability = aligned_release_dates.max(axis=1).dropna()
    available = macro.loc[availability.index].copy()
    available.index = pd.DatetimeIndex(availability).to_period("M").to_timestamp("M")
    available = available.groupby(level=0).last().sort_index()
    available.attrs.update(macro.attrs)
    available.attrs["observation_dates"] = pd.Series(
        availability.index,
        index=pd.DatetimeIndex(availability).to_period("M").to_timestamp("M"),
    ).groupby(level=0).last()
    available.attrs["availability_aligned"] = True
    return available


def fetch_fred_macro(
    series: Mapping[str, str],
    start: str,
    end: str | None = None,
    vintage: str = "latest",
    api_key: str | None = None,
) -> pd.DataFrame:
    """Fetch latest FRED history or point-in-time ALFRED initial releases."""

    vintage = str(vintage).lower().replace("-", "_")
    if vintage in {"initial", "initial_release", "alfred"}:
        return fetch_fred_initial_release(series, start, end, api_key=api_key)
    if vintage not in {"latest", "revised", "latest_revised"}:
        raise ValueError("vintage must be 'latest' or 'initial_release'.")

    try:
        from pandas_datareader import data as pdr
    except ImportError as exc:
        raise ImportError("Install optional dependency with: pip install -e '.[data]'") from exc

    frames = []
    for output_name, fred_code in series.items():
        raw = pdr.DataReader(fred_code, "fred", start, end)
        frames.append(raw.rename(columns={fred_code: output_name}))

    result = pd.concat(frames, axis=1).sort_index()
    result.attrs["data_vintage"] = "latest_revised"
    result.attrs["point_in_time"] = False
    return result


@lru_cache(maxsize=8)
def _load_market_data_cached(
    tickers: tuple[str, ...],
    start: str,
    end: str,
    historical_proxies: tuple[tuple[str, str], ...] = (),
    synthetic_assets: tuple[str, ...] = (),
    synthetic_seed: int = 42,
    synthetic_method: str = "regime",
    synthetic_categories: tuple[tuple[str, str], ...] = (),
    growth_threshold: str | float = "median",
    inflation_threshold: str | float = "median",
    threshold_window: int | None = None,
    macro_lag_periods: int = 1,
    macro_vintage: str = "latest",
    regime_signals: str = "level",
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...], dict[str, dict[str, object]]]:  # Cache the complete market-data loading and backfill workflow.
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)
    if end_date <= start_date:
        raise ValueError("History end must be after history start.")
    if regime_signals not in REGIME_SIGNAL_OPTIONS:
        raise ValueError(f"regime_signals must be one of {sorted(REGIME_SIGNAL_OPTIONS)}.")

    fetch_tickers = list(tickers)
    for asset in synthetic_assets:
        if asset not in fetch_tickers:
            fetch_tickers.append(asset)
    needs_anchors = bool(synthetic_assets) and synthetic_method == "regime"
    if needs_anchors:
        for anchor in DEFAULT_ANCHOR_UNIVERSE:
            if anchor not in fetch_tickers:
                fetch_tickers.append(anchor)

    prices = fetch_yahoo_prices(
        list(fetch_tickers),
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
    )
    prices = prices.copy()
    prices.columns = [str(column).strip().upper() for column in prices.columns]
    prices = prices.reindex(columns=list(fetch_tickers))

    if historical_proxies:
        proxy_tickers = tuple(proxy for _, proxy in historical_proxies)
        proxy_prices = fetch_yahoo_prices(
            list(proxy_tickers),
            start=start_date.strftime("%Y-%m-%d"),
            end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
        )
        proxy_prices = proxy_prices.copy()
        proxy_prices.columns = [str(column).strip().upper() for column in proxy_prices.columns]
        proxy_series = {}
        for asset, proxy_ticker in historical_proxies:
            if proxy_ticker not in proxy_prices.columns:
                raise ValueError(f"Yahoo Finance returned no history for proxy ticker: {proxy_ticker}")
            proxy_series[asset] = proxy_prices[proxy_ticker]
        prices = backfill_prices(prices, proxy_series)

    available = tuple(
        ticker
        for ticker in tickers
        if ticker in prices.columns and prices[ticker].notna().sum() >= 2
    )
    if not available:
        raise ValueError("Yahoo Finance did not return usable price history for these tickers.")

    returns = prices_to_returns(prices.loc[:, list(available)], method="log")
    returns = returns.resample("ME").sum(min_count=1).dropna(how="all")
    is_current_date = end_date.normalize() >= pd.Timestamp.today().normalize()
    if not end_date.is_month_end or is_current_date:
        last_complete_month = end_date - pd.offsets.MonthEnd(1)
        returns = returns.loc[returns.index <= last_complete_month]
    if returns.empty:
        raise ValueError("No complete monthly return observations are available for the selected dates.")

    macro_source = fetch_fred_macro(
        {
            "growth": "INDPRO",
            "inflation": "CPIAUCSL",
            "interest_rate": "FEDFUNDS",
            "bond_yield": "DGS7",
            "bond_yield_2y": "DGS2",
            "bond_yield_5y": "DGS5",
            "bond_yield_10y": "DGS10",
            "bond_yield_20y": "DGS20",
            "real_bond_yield": "DFII10",
            **({"cfnai": "CFNAI"} if regime_signals == "aqr" else {}),
        },
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        vintage=macro_vintage,
    )
    macro_attrs = dict(macro_source.attrs)
    macro_levels = macro_source.resample("ME").last()
    macro_levels.attrs.update(macro_attrs)
    if isinstance(macro_attrs.get("release_dates"), pd.DataFrame):
        macro_levels.attrs["release_dates"] = macro_attrs["release_dates"].resample("ME").last()
    # Growth and inflation are year-over-year changes in index levels, whereas
    # FEDFUNDS is already an annual percentage rate and must remain in levels.
    macro = yoy_change(macro_levels.loc[:, ["growth", "inflation"]]).apply(
        pd.to_numeric,
        errors="coerce",
    )
    if "interest_rate" in macro_levels:
        macro["interest_rate"] = pd.to_numeric(macro_levels["interest_rate"], errors="coerce")
    macro["cpi_monthly_log"] = np.log(macro_levels["inflation"]).diff()
    macro.attrs.update(macro_attrs)
    # Realized CPI stays on the economic observation calendar even when macro
    # predictors move to their publication dates. Used only as validation truth.
    macro.attrs["observed_price_index"] = {
        str(date): float(value) for date, value in macro_levels["inflation"].dropna().items()
    }
    if isinstance(macro_attrs.get("release_dates"), pd.DataFrame):
        macro.attrs["release_dates"] = macro_levels.attrs["release_dates"].reindex(
            index=macro.index,
            columns=macro.columns,
        )
    if isinstance(macro.attrs.get("release_dates"), pd.DataFrame):
        macro.attrs["release_dates"]["cpi_monthly_log"] = macro.attrs["release_dates"]["inflation"]
    macro.attrs["rate_col"] = "interest_rate" if "interest_rate" in macro.columns else None
    optional_columns = {"cpi_monthly_log"}
    if regime_signals == "aqr":
        signal_columns = _add_aqr_regime_signals(macro, macro_levels)
        optional_columns.update(signal_columns)
    macro = macro.dropna(subset=[column for column in macro if column not in optional_columns], how="any")
    if macro.attrs.get("point_in_time"):
        macro = align_macro_to_availability(macro)
    if macro.empty:
        raise ValueError("Not enough FRED history to calculate year-over-year growth and inflation.")

    synthetic_report: dict[str, dict[str, object]] = {}
    if synthetic_assets:
        if synthetic_method == "regime":
            anchor_columns = [anchor for anchor in DEFAULT_ANCHOR_UNIVERSE if anchor in prices.columns]
            anchor_returns = (
                prices_to_returns(prices.loc[:, anchor_columns], method="log")
                .resample("ME")
                .sum(min_count=1)
                .dropna(how="all")
                if anchor_columns
                else None
            )
            category_map = {asset: category for asset, category in synthetic_categories}
            simulated_returns, synthetic_report = simulate_regime_conditioned_pre_inception_returns(
                returns,
                macro,
                assets=list(synthetic_assets),
                growth_threshold=growth_threshold,
                inflation_threshold=inflation_threshold,
                threshold_window=threshold_window,
                macro_lag_periods=(
                    0 if bool(macro.attrs.get("availability_aligned", False)) else macro_lag_periods
                ),
                anchor_returns=anchor_returns,
                random_seed=synthetic_seed,
                categories=category_map,
            )
        else:
            simulated_returns = simulate_pre_inception_returns(
                returns,
                assets=synthetic_assets,
                start=start_date,
                random_seed=synthetic_seed,
            )
        if not simulated_returns.empty:
            returns = combine_observed_and_simulated_returns(returns, simulated_returns)
        available = tuple(returns.columns)
    # Market yields retain their observation calendar, independently of macro
    # publication lags. Keep this optional factor out of synthetic backfill.
    for column in ("bond_yield", "bond_yield_2y", "bond_yield_5y", "bond_yield_10y", "bond_yield_20y", "real_bond_yield"):
        if column in macro_levels:
            macro[column] = pd.to_numeric(macro_levels[column], errors="coerce").reindex(macro.index)
    macro["tips_inflation_log"] = np.log(macro_levels["inflation"]).diff().shift(3).reindex(macro.index)
    return macro, returns, available, synthetic_report


def load_market_data(
    tickers: Sequence[str],
    start: str,
    end: str,
    historical_proxies: Mapping[str, str] | None = None,
    synthetic_assets: Sequence[str] | str = (),
    synthetic_seed: int = 42,
    synthetic_method: str = "regime",
    synthetic_categories: Mapping[str, str] | None = None,
    growth_threshold: str | float = "median",
    inflation_threshold: str | float = "median",
    threshold_window: int | None = None,
    macro_lag_periods: int = 1,
    macro_vintage: str = "latest",
    regime_signals: str = "level",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, dict[str, object]]]:
    """Load Yahoo prices/FRED macro data, optionally backfilling with proxies.

    ``synthetic_method="regime"`` generates pre-inception history conditioned on
    the actual historical macro regime at each date plus a factor model; the
    ``"full_sample"`` method uses the asset's observed moments only. The last
    return value is a per-asset synthetic feasibility report.

    ``regime_signals="aqr"`` also fetches the CFNAI and SPF median forecasts
    and adds AQR-style ``growth_aqr`` and ``inflation_aqr`` composite columns
    (see :mod:`mc_quadrants.macro_definitions`). The ``growth`` and
    ``inflation`` YoY columns are left unchanged.
    """

    raw_tickers = (tickers,) if isinstance(tickers, str) else tickers
    normalized_tickers = tuple(dict.fromkeys(str(ticker).strip().upper() for ticker in raw_tickers))
    normalized_proxies: list[tuple[str, str]] = []
    for asset, proxy in (historical_proxies or {}).items():
        normalized_asset = str(asset).strip().upper()
        normalized_proxy = str(proxy).strip().upper()
        if normalized_asset not in normalized_tickers:
            raise ValueError(f"Historical proxy asset is not in the selected tickers: {normalized_asset}")
        if not normalized_proxy:
            raise ValueError(f"Historical proxy ticker is empty for asset: {normalized_asset}")
        normalized_proxies.append((normalized_asset, normalized_proxy))
    raw_synthetic_assets = (synthetic_assets,) if isinstance(synthetic_assets, str) else synthetic_assets
    normalized_synthetic_assets = tuple(
        dict.fromkeys(str(asset).strip().upper() for asset in raw_synthetic_assets if str(asset).strip())
    )
    missing_synthetic = [asset for asset in normalized_synthetic_assets if asset not in normalized_tickers]
    if missing_synthetic:
        raise ValueError(
            "Synthetic assets must be included in the selected tickers: "
            + ", ".join(missing_synthetic)
        )
    normalized_categories = tuple(
        (str(asset).strip().upper(), str(category).strip().upper())
        for asset, category in (synthetic_categories or {}).items()
    )

    macro, returns, available, synthetic_report = _load_market_data_cached(
        normalized_tickers,
        pd.Timestamp(start).strftime("%Y-%m-%d"),
        pd.Timestamp(end).strftime("%Y-%m-%d"),
        tuple(dict.fromkeys(normalized_proxies)),
        normalized_synthetic_assets,
        int(synthetic_seed),
        str(synthetic_method).lower(),
        normalized_categories,
        growth_threshold,
        inflation_threshold,
        threshold_window,
        int(macro_lag_periods),
        str(macro_vintage).lower(),
        str(regime_signals).strip().lower(),
    )
    return macro.copy(), returns.copy(), list(available), synthetic_report


REGIME_SIGNAL_OPTIONS = frozenset({"level", "aqr"})


def _add_aqr_regime_signals(macro: pd.DataFrame, macro_levels: pd.DataFrame) -> list[str]:
    """Add AQR-style composite columns to ``macro`` in place; return their names."""

    from mc_quadrants.macro_definitions import (
        AQR_COMPONENT_COLUMNS,
        SPF_FILES,
        aqr_style_signals,
        fetch_spf_median_forecasts,
        spf_four_quarter_forecast,
    )

    forecasts = {}
    for variable, (_, prefix) in SPF_FILES.items():
        source = os.environ.get(f"SPF_{variable.upper()}_SOURCE") or None
        forecasts[variable] = spf_four_quarter_forecast(fetch_spf_median_forecasts(variable, source), prefix)
    signals = aqr_style_signals(
        macro_levels["growth"],
        macro_levels["inflation"],
        macro_levels["cfnai"],
        forecasts["indprod"],
        forecasts["cpi"],
    )
    columns = ["growth_aqr", "inflation_aqr", *AQR_COMPONENT_COLUMNS]
    for column in columns:
        macro[column] = signals[column].reindex(macro.index)
    release_dates = macro.attrs.get("release_dates")
    if isinstance(release_dates, pd.DataFrame):
        level_releases = macro_levels.attrs.get("release_dates")
        cfnai_release = (
            level_releases["cfnai"].reindex(macro.index)
            if isinstance(level_releases, pd.DataFrame) and "cfnai" in level_releases
            else release_dates["growth"]
        )
        growth_release = pd.concat([release_dates["growth"], cfnai_release], axis=1).max(axis=1)
        for column in ("growth_aqr", "cfnai_z", "ip_surprise_z"):
            release_dates[column] = growth_release
        for column in ("inflation_aqr", "cpi_detrended_z", "cpi_surprise_z"):
            release_dates[column] = release_dates["inflation"]
    return columns


def yoy_change(data: pd.DataFrame, periods: int = 12, scale: float = 100.0) -> pd.DataFrame:
    """Compute year-over-year percent changes for monthly-style macro data."""

    result = data.pct_change(periods=periods) * scale
    result.attrs.update(data.attrs)
    release_dates = data.attrs.get("release_dates")
    if isinstance(release_dates, pd.DataFrame):
        current = release_dates.reindex(index=data.index, columns=data.columns)
        prior = current.shift(periods)
        combined = current.copy()
        for column in combined.columns:
            combined[column] = pd.concat([current[column], prior[column]], axis=1).max(axis=1)
        result.attrs["release_dates"] = combined
    return result
