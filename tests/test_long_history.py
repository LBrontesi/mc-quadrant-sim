import numpy as np
import pandas as pd
import pytest

import mc_quadrants.data as data_module
from mc_quadrants import api
from mc_quadrants.long_history import (
    par_bond_log_returns,
    parse_french_factors,
    splice_long_history,
    treasury_log_returns,
)

FRENCH_SAMPLE = """This file was created using the 202610 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RF
192607,   2.89,  -2.42,  -2.75,   0.22
192608,   2.64,  -1.44,   4.13,   0.25

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1927,  29.47,  -2.04,  -3.80,   3.12
"""


def test_parse_french_factors_reads_monthly_block_only():
    factors = parse_french_factors(FRENCH_SAMPLE)
    assert list(factors.index) == [pd.Timestamp("1926-07-31"), pd.Timestamp("1926-08-31")]
    assert factors.loc["1926-07-31", "mkt_rf"] == pytest.approx(0.0289)
    assert factors.loc["1926-08-31", "rf"] == pytest.approx(0.0025)


def test_parse_french_factors_rejects_malformed_rows():
    with pytest.raises(ValueError):
        parse_french_factors(",Mkt-RF,SMB,HML,RF\n192613,  1.0, 0.0, 0.0, 0.1\n")
    with pytest.raises(ValueError):
        parse_french_factors("no data here\n")


def test_par_bond_earns_coupon_at_constant_yield_and_loses_on_rising_yield():
    dates = pd.date_range("2000-01-31", periods=4, freq="ME")
    flat = par_bond_log_returns(pd.Series([6.0, 6.0, 6.0, 6.0], index=dates), 10.0)
    assert flat.iloc[1:].to_numpy() == pytest.approx(np.log1p(0.06 / 12), rel=1e-6)
    rising = par_bond_log_returns(pd.Series([5.0, 6.0, 6.0, 6.0], index=dates), 10.0)
    # Roughly -duration x 1pp plus a month of coupon for a 10-year par bond.
    assert -0.08 < rising.iloc[1] < -0.06


def test_treasury_blend_uses_longer_bond_where_shorter_is_missing():
    dates = pd.date_range("1969-01-31", periods=6, freq="ME")
    yields = pd.DataFrame({"DGS7": [np.nan, np.nan, 6.0, 6.0, 6.2, 6.1],
                           "DGS10": [6.5, 6.4, 6.3, 6.3, 6.5, 6.4]}, index=dates)
    blended = treasury_log_returns(yields, "treasury_7_10y")
    ten_year = par_bond_log_returns(yields["DGS10"], 10.0)
    assert blended.iloc[1] == pytest.approx(ten_year.iloc[1])
    assert blended.iloc[4] != pytest.approx(ten_year.iloc[4])


def test_splice_fills_only_months_before_first_complete_month():
    months = pd.date_range("2002-07-31", periods=4, freq="ME")
    observed = pd.DataFrame({"IEF": [0.001, 0.02, 0.03, 0.04], "GLD": [0.0, 0.01, 0.01, 0.01]}, index=months)
    proxy = pd.Series(0.005, index=pd.date_range("1999-01-31", "2003-12-31", freq="ME"))
    extended, report = splice_long_history(
        observed, {"IEF": pd.Timestamp("2002-07-26")}, {"IEF": proxy}, pd.Timestamp("2000-01-01"),
    )
    assert extended.index.min() == pd.Timestamp("2000-01-31")
    # The partial inception month is replaced; later months keep observed ETF returns.
    assert extended.loc["2002-07-31", "IEF"] == pytest.approx(0.005)
    assert extended.loc["2002-08-31", "IEF"] == pytest.approx(0.02)
    assert extended.loc["2000-01-31":"2002-06-30", "GLD"].isna().all()
    assert report["IEF"]["proxy_start"] == "2000-01"
    assert report["IEF"]["proxy_end"] == "2002-07"
    assert report["IEF"]["proxy_months"] == 31


def test_splice_skips_assets_that_already_cover_the_window():
    months = pd.date_range("2010-01-31", periods=3, freq="ME")
    observed = pd.DataFrame({"SPY": [0.01, 0.02, 0.03]}, index=months)
    proxy = pd.Series(0.005, index=pd.date_range("2000-01-31", "2011-01-31", freq="ME"))
    extended, report = splice_long_history(
        observed, {"SPY": pd.Timestamp("2010-01-04")}, {"SPY": proxy}, pd.Timestamp("2010-01-01"),
    )
    pd.testing.assert_frame_equal(extended, observed)
    assert report == {}


def _fake_sources(monkeypatch):
    days = pd.bdate_range("2002-07-26", "2004-12-31")
    prices = pd.DataFrame({"IEF": np.linspace(80.0, 90.0, len(days)),
                           "GLD": np.linspace(40.0, 45.0, len(days))}, index=days)
    prices.loc[prices.index < "2004-11-18", "GLD"] = np.nan
    macro_dates = pd.date_range("1999-01-01", "2004-12-01", freq="MS")
    macro_levels = pd.DataFrame({
        "growth": np.linspace(100.0, 110.0, len(macro_dates)),
        "inflation": np.linspace(100.0, 108.0, len(macro_dates)),
        "interest_rate": np.linspace(5.0, 2.0, len(macro_dates)),
    }, index=macro_dates)
    yield_days = pd.date_range("1999-09-01", "2004-12-31", freq="D")
    yields = pd.DataFrame({"DGS7": np.linspace(6.0, 4.0, len(yield_days)),
                           "DGS10": np.linspace(6.5, 4.5, len(yield_days))}, index=yield_days)

    def fake_fred(series, start, end=None, vintage="latest", api_key=None):
        if set(series) == {"DGS7", "DGS10"}:
            return yields.loc[start:end]
        return macro_levels

    monkeypatch.setattr(data_module, "fetch_yahoo_prices", lambda *args, **kwargs: prices)
    monkeypatch.setattr(data_module, "fetch_fred_macro", fake_fred)
    data_module._load_market_data_cached.cache_clear()


def test_loader_extends_supported_assets_and_reports_sources(monkeypatch):
    _fake_sources(monkeypatch)
    macro, returns, available, _ = data_module.load_market_data(
        ["IEF", "GLD"], "2000-01-01", "2004-12-31", long_history=True,
    )
    assert returns["IEF"].first_valid_index() == pd.Timestamp("2000-01-31")
    assert returns["GLD"].first_valid_index() >= pd.Timestamp("2004-11-30")
    report = returns.attrs["long_history"]
    assert set(report) == {"IEF"}
    assert report["IEF"]["proxy_end"] == "2002-07"
    data_module._load_market_data_cached.cache_clear()


def test_loader_without_long_history_is_unchanged(monkeypatch):
    _fake_sources(monkeypatch)
    _, returns, _, _ = data_module.load_market_data(["IEF", "GLD"], "2000-01-01", "2004-12-31")
    assert returns["IEF"].first_valid_index() >= pd.Timestamp("2002-07-31")
    assert returns.attrs["long_history"] == {}
    data_module._load_market_data_cached.cache_clear()


def test_load_endpoint_message_names_long_history_sources(monkeypatch):
    _fake_sources(monkeypatch)
    monkeypatch.setattr(api, "load_market_data", data_module.load_market_data)
    _, returns, _, _, _, message = api.load_data_source({
        "source": "yahoo", "tickers": "IEF, GLD", "start": "2000-01-01", "end": "2004-12-31",
        "long_history": True,
    })
    assert "Long history: IEF 2000-01 to 2002-07" in message
    assert "Treasury" in message
    data_module._load_market_data_cached.cache_clear()
