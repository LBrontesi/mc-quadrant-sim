import numpy as np
import pandas as pd
import pytest

import mc_quadrants.data as data_module
from mc_quadrants.macro_definitions import (
    aqr_style_signals,
    causal_detrend,
    causal_zscore,
    forecast_surprise,
    regime_durations,
    spf_four_quarter_forecast,
)


def _monthly(values, start="2000-01-31"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="ME"), dtype=float)


def _spf_frame(start_year, quarters, rate, prefix):
    rows = []
    for offset in range(quarters):
        year, quarter = start_year + offset // 4, offset % 4 + 1
        rows.append({"YEAR": year, "QUARTER": quarter, **{f"{prefix}{h}": rate for h in range(2, 7)}})
    return pd.DataFrame(rows)


def _inputs(months=240, seed=0):
    rng = np.random.default_rng(seed)
    ip = _monthly(100.0 * np.exp(np.cumsum(0.002 + 0.01 * rng.standard_normal(months))))
    cpi = _monthly(100.0 * np.exp(np.cumsum(0.0025 + 0.002 * rng.standard_normal(months))))
    cfnai = _monthly(rng.standard_normal(months))
    years = months // 12 + 1
    ip_fc = spf_four_quarter_forecast(_spf_frame(2000, 4 * years, 2.0, "dINDPROD"), "dindprod")
    cpi_fc = spf_four_quarter_forecast(_spf_frame(2000, 4 * years, 3.0, "CPI"), "cpi")
    return ip, cpi, cfnai, ip_fc, cpi_fc


def test_causal_zscore_ignores_current_and_future_values():
    values = _monthly(np.arange(60, dtype=float))
    changed = values.copy()
    changed.iloc[40:] = 1e6
    base, perturbed = causal_zscore(values, 12), causal_zscore(changed, 12)
    pd.testing.assert_series_equal(base.iloc[:40], perturbed.iloc[:40])
    assert base.iloc[:12].isna().all()
    assert base.iloc[12] == pytest.approx((12 - 5.5) / np.std(np.arange(12), ddof=1))


def test_causal_detrend_uses_only_prior_window():
    values = _monthly([1.0] * 30 + [5.0])
    detrended = causal_detrend(values, window=24, min_periods=24)
    assert detrended.iloc[-1] == pytest.approx(4.0)
    assert detrended.iloc[:24].isna().all()


def test_spf_forecast_compounds_four_quarterly_rates():
    frame = pd.DataFrame(
        {"YEAR": [1990], "QUARTER": [2], "dINDPROD3": [4.0], "dINDPROD4": [4.0], "dINDPROD5": [0.0], "dINDPROD6": [0.0]}
    )
    forecast = spf_four_quarter_forecast(frame, "dindprod")
    assert forecast.index[0] == pd.Timestamp("1990-06-30")
    assert forecast.iloc[0] == pytest.approx((1.04**0.5 - 1.0) * 100.0)


def test_forecast_surprise_is_zero_when_growth_matches_forecast():
    months = 72
    monthly_rate = 1.02 ** (1 / 12)
    levels = _monthly(100.0 * monthly_rate ** np.arange(months))
    forecasts = spf_four_quarter_forecast(_spf_frame(2000, 24, 2.0, "dINDPROD"), "dindprod")
    surprise = forecast_surprise(levels, forecasts).dropna()
    assert not surprise.empty
    assert surprise.abs().max() < 1e-9
    # First realized four-quarter change ends in 2001Q1, stamped on its last month.
    assert surprise.index[0] == pd.Timestamp("2001-03-31")


def test_forecast_surprise_waits_for_complete_quarter_and_carries_two_months():
    levels = _monthly(100.0 * 1.01 ** np.arange(26))  # Jan 2000 .. Feb 2002
    forecasts = spf_four_quarter_forecast(_spf_frame(2000, 12, 0.0, "CPI"), "cpi")
    surprise = forecast_surprise(levels, forecasts)
    assert np.isnan(surprise.loc["2001-02-28"])
    assert surprise.loc["2001-03-31"] == surprise.loc["2001-05-31"]
    assert surprise.loc["2001-03-31"] > 0
    # 2002Q1 is incomplete in the data, so Q4 2001's value is not extended past February.
    assert surprise.loc["2002-02-28"] == surprise.loc["2001-12-31"]


def test_aqr_signals_have_no_lookahead():
    ip, cpi, cfnai, ip_fc, cpi_fc = _inputs()
    cut = 150
    base = aqr_style_signals(ip, cpi, cfnai, ip_fc, cpi_fc)
    shocked = aqr_style_signals(
        ip.where(ip.index < ip.index[cut], ip * 3.0),
        cpi.where(cpi.index < cpi.index[cut], cpi * 2.0),
        cfnai.where(cfnai.index < cfnai.index[cut], 50.0),
        ip_fc,
        cpi_fc,
    )
    columns = ["growth_aqr", "inflation_aqr"]
    pd.testing.assert_frame_equal(base[columns].iloc[:cut], shocked[columns].iloc[:cut])
    assert base[columns].iloc[cut:].notna().all().all()


def test_aqr_signals_require_both_components_by_default():
    ip, cpi, cfnai, ip_fc, cpi_fc = _inputs()
    strict = aqr_style_signals(ip, cpi, cfnai, ip_fc, cpi_fc)
    loose = aqr_style_signals(ip, cpi, cfnai, ip_fc, cpi_fc, require_all_components=False)
    first_strict = strict["growth_aqr"].first_valid_index()
    first_loose = loose["growth_aqr"].first_valid_index()
    assert first_loose < first_strict
    assert strict.loc[first_strict, "growth_aqr"] == pytest.approx(
        strict.loc[first_strict, ["cfnai_z", "ip_surprise_z"]].mean()
    )


def test_regime_durations_counts_runs():
    labels = pd.Series(["a", "a", "b", None, "b", "a"])
    assert regime_durations(labels).tolist() == [2, 2, 1]


def test_load_market_data_adds_aqr_columns_without_touching_yoy(monkeypatch):
    ip, cpi, cfnai, _, _ = _inputs(months=200)
    month_start = ip.index.to_period("M").to_timestamp()
    macro_levels = pd.DataFrame(
        {
            "growth": ip.to_numpy(),
            "inflation": cpi.to_numpy(),
            "interest_rate": np.linspace(1.0, 3.0, len(ip)),
            "cfnai": cfnai.to_numpy(),
        },
        index=month_start,
    )
    prices = pd.DataFrame(
        {"SPY": 100.0 * 1.001 ** np.arange(len(pd.bdate_range(ip.index[0], ip.index[-1])))},
        index=pd.bdate_range(ip.index[0], ip.index[-1]),
    )
    spf = {"indprod": _spf_frame(2000, 80, 2.0, "dINDPROD"), "cpi": _spf_frame(2000, 80, 3.0, "CPI")}
    requested = {}

    def fake_fred(series, *args, **kwargs):  # Record the FRED codes the loader asks for.
        requested.update(series)
        return macro_levels

    monkeypatch.setattr(data_module, "fetch_yahoo_prices", lambda *args, **kwargs: prices)
    monkeypatch.setattr(data_module, "fetch_fred_macro", fake_fred)
    monkeypatch.setattr(
        "mc_quadrants.macro_definitions.fetch_spf_median_forecasts", lambda variable, source=None: spf[variable]
    )
    data_module._load_market_data_cached.cache_clear()
    end = ip.index[-1].strftime("%Y-%m-%d")
    level_macro, _, _, _ = data_module.load_market_data(["SPY"], "2000-01-01", end)
    data_module._load_market_data_cached.cache_clear()
    aqr_macro, _, _, _ = data_module.load_market_data(["SPY"], "2000-01-01", end, regime_signals="aqr")
    data_module._load_market_data_cached.cache_clear()

    assert requested["cfnai"] == "CFNAI"
    assert {"growth_aqr", "inflation_aqr"}.issubset(aqr_macro.columns)
    assert aqr_macro["growth_aqr"].notna().sum() > 60
    pd.testing.assert_frame_equal(
        level_macro[["growth", "inflation"]], aqr_macro.loc[level_macro.index, ["growth", "inflation"]]
    )
    with pytest.raises(ValueError, match="regime_signals"):
        data_module.load_market_data(["SPY"], "2000-01-01", end, regime_signals="surprise")
