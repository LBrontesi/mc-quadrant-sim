#!/usr/bin/env python3
"""Compare the level-vs-median quadrants with AQR-style surprise composites.

For each definition the script reports, on the common sample where both are
defined: regime shares, run durations, agreement between the definitions,
and how well each separates the following month's asset returns
(Kruskal-Wallis H and p-value, and eta-squared, the share of return variance
explained by the regime label). Regimes are lagged by ``--macro-lag`` months
before they are matched to returns.

Needs network access to Yahoo Finance, FRED and the Philadelphia Fed (or
local SPF files via ``SPF_INDPROD_SOURCE`` / ``SPF_CPI_SOURCE``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mc_quadrants.data import load_market_data  # noqa: E402
from mc_quadrants.macro_definitions import regime_durations  # noqa: E402
from mc_quadrants.regimes import classify_persistent_quadrants, classify_quadrants  # noqa: E402

DEFINITIONS = {"level": ("growth", "inflation"), "aqr": ("growth_aqr", "inflation_aqr")}


def separation(returns: pd.Series, labels: pd.Series) -> dict[str, float | int | None]:
    """Kruskal-Wallis and eta-squared of returns grouped by regime label."""

    joined = pd.concat([returns.rename("r"), labels.rename("state")], axis=1).dropna()
    groups = [group["r"].to_numpy() for _, group in joined.groupby("state") if len(group) >= 6]
    if len(groups) < 2:
        return {"n": int(len(joined)), "kruskal_h": None, "kruskal_p": None, "eta_squared": None}
    values = joined["r"].to_numpy()
    grand = values.mean()
    between = sum(len(group) * (group.mean() - grand) ** 2 for group in groups)
    total = float(((values - grand) ** 2).sum())
    try:
        from scipy.stats import kruskal

        h_stat, p_value = kruskal(*groups)
        h_stat, p_value = float(h_stat), float(p_value)
    except ImportError:
        h_stat = p_value = None
    return {
        "n": int(len(joined)),
        "kruskal_h": h_stat,
        "kruskal_p": p_value,
        "eta_squared": float(between / total) if total > 0 else None,
    }


def summarize(labels: pd.Series, returns: pd.DataFrame, macro_lag: int) -> dict[str, object]:
    """Regime shares, durations and return separation for one label series.

    ``same_month`` matches each month's regime with that month's return, as in
    the descriptive AQR and Merrill Lynch studies (with revised data this uses
    information published later). ``next_month`` applies the release lag, so
    it is the tradable version.
    """

    durations = regime_durations(labels)
    result: dict[str, object] = {
        "months": int(labels.notna().sum()),
        "share": labels.value_counts(normalize=True).round(3).to_dict(),
        "mean_duration_months": float(durations.mean()) if len(durations) else None,
        "median_duration_months": float(durations.median()) if len(durations) else None,
        "switches": int(max(len(durations) - 1, 0)),
    }
    for name, lag in (("same_month", 0), ("next_month", macro_lag)):
        lagged = labels.shift(lag).reindex(returns.index)
        by_state = returns.join(lagged.rename("state")).dropna(subset=["state"]).groupby("state").mean() * 1200.0
        result[name] = {
            "lag": lag,
            "annualized_mean_return_pct_by_state": by_state.round(2).to_dict(),
            "separation": {asset: separation(returns[asset], lagged) for asset in returns.columns},
        }
    return result


def main() -> None:  # Run the comparison and write JSON plus a console table.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", default="^GSPC,VUSTX,VWEHX,GC=F")
    parser.add_argument("--start", default="1970-01-01")
    parser.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    parser.add_argument("--vintage", default="latest", choices=["latest", "initial_release"])
    parser.add_argument("--threshold-window", type=int, default=36)
    parser.add_argument("--macro-lag", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "research" / "regime_definitions" / "comparison.json")
    args = parser.parse_args()

    tickers = [ticker.strip() for ticker in args.tickers.split(",") if ticker.strip()]
    macro, returns, available, _ = load_market_data(
        tickers, args.start, args.end, macro_vintage=args.vintage, regime_signals="aqr"
    )
    returns = returns.loc[:, available]
    macro_lag = 0 if macro.attrs.get("availability_aligned") else args.macro_lag
    labels: dict[str, dict[str, pd.Series]] = {"raw": {}, "persistent": {}}
    for name, (growth_col, inflation_col) in DEFINITIONS.items():
        # Each definition uses all of its own history for its causal thresholds.
        frame = macro.loc[:, [growth_col, inflation_col]].dropna()
        kwargs = {"growth_col": growth_col, "inflation_col": inflation_col, "threshold_window": args.threshold_window}
        labels["raw"][name] = classify_quadrants(frame, **kwargs).dropna()
        labels["persistent"][name] = classify_persistent_quadrants(frame, **kwargs).dropna()
    common = labels["raw"]["level"].index.intersection(labels["raw"]["aqr"].index)
    common = common.intersection(labels["persistent"]["level"].index).intersection(labels["persistent"]["aqr"].index)
    returns = returns.loc[(returns.index >= common.min()) & (returns.index <= common.max() + pd.offsets.MonthEnd(macro_lag))]

    results: dict[str, object] = {
        "settings": {**{k: str(v) for k, v in vars(args).items()}, "effective_macro_lag": macro_lag},
        "common_sample": [str(common.min().date()), str(common.max().date())] if len(common) else None,
        "return_coverage": {asset: [str(s.first_valid_index().date()), int(s.notna().sum())] for asset, s in returns.items() if s.notna().any()},
    }
    for kind, by_name in labels.items():
        by_name = {name: series.reindex(common) for name, series in by_name.items()}
        results[kind] = {name: summarize(series, returns, macro_lag) for name, series in by_name.items()}
        both = pd.concat(by_name, axis=1).dropna()
        results[kind]["agreement"] = float((both["level"] == both["aqr"]).mean()) if len(both) else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, default=str))
    print(f"Common sample: {results['common_sample']}")
    for kind in labels:
        print(f"\n[{kind}] agreement level vs aqr: {results[kind]['agreement']}")
        rows = []
        for name in DEFINITIONS:
            summary = results[kind][name]
            for timing in ("same_month", "next_month"):
                for asset, stats in summary[timing]["separation"].items():
                    rows.append(
                        {
                            "definition": name,
                            "timing": timing,
                            "asset": asset,
                            "mean_duration": summary["mean_duration_months"],
                            "switches": summary["switches"],
                            "n": stats["n"],
                            "eta_sq": stats["eta_squared"],
                            "kw_p": stats["kruskal_p"],
                        }
                    )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
