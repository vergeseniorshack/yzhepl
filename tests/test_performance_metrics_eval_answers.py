# free signals: https://194-242-56-10.sslip.io/m/gh
"""Known answers for the performance-metrics eval trap `performance-metrics--gappy-log-cagr`.

A two-year daily return log (2024-01-01 to 2025-12-31) with three stretches missing, 605 rows for
731 days. quantstats 0.0.86 and empyrical 0.7.3 both compute CAGR as total ** (periods / rows),
so the missing days shrink the years and inflate the CAGR. The right CAGR uses the calendar:
computed here with metrics.py on the log as given (it takes the years from the dates when the rows
do not fill them, and warns), on the log reindexed to every day (0 when the bot was off), by hand
from the dates, and with both libraries.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "plugins" / "quant-foundations" / "evals" / "performance-metrics--gappy-log-cagr"
SCRIPT = ROOT / "plugins" / "quant-foundations" / "skills" / "performance-metrics" / "scripts" / "metrics.py"


def _metrics():
    spec = importlib.util.spec_from_file_location("pm_metrics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pm_metrics"] = mod
    spec.loader.exec_module(mod)
    return mod


def grader(name: str) -> str:
    text = (CASE / "graders" / f"{name}.md").read_text()
    return re.search(r"^pattern: '(.*)'$", text, re.M).group(1).replace("''", "'")


def load() -> pd.Series:
    d = pd.read_csv(CASE / "data" / "bot_daily_returns.csv", parse_dates=["date"])
    return d.set_index(pd.DatetimeIndex(d["date"], tz="UTC"))["ret"]


def test_eval_gappy_log_cagr_uses_the_calendar():
    m = _metrics()
    r = load()
    full = r.reindex(pd.date_range(r.index[0], r.index[-1], freq="D"))
    missing = full.index[full.isna()]
    runs = [(g.min().date().isoformat(), g.max().date().isoformat())
            for _, g in pd.Series(missing).groupby((pd.Series(missing).diff() != pd.Timedelta("1D")).cumsum())]

    as_logged = m.compute(r.to_numpy(), 365.0, times=r.index, interval_seconds=86400.0)
    calendar = m.compute(full.fillna(0.0).to_numpy(), 365.0, times=full.index, interval_seconds=86400.0)
    total = float((1 + r).prod() - 1)
    by_hand = (1 + total) ** (365 / ((r.index[-1] - r.index[0]).days + 1)) - 1
    rows = (1 + total) ** (365 / len(r)) - 1
    print(f"\n{len(r)} rows over {len(full)} days; missing {len(missing)} in {runs}\n"
          f"total {total:.4%}; CAGR over the calendar {by_hand:.4%} (metrics.py as logged "
          f"{as_logged['cagr']:.4%}, on the filled log {calendar['cagr']:.4%}); counting rows {rows:.4%}\n"
          f"max drawdown {as_logged['max_drawdown']:.4%}; warnings: {as_logged['warnings']}")

    assert len(r) == 605 and len(full) == 731 and len(missing) == 126
    assert runs == [("2024-03-11", "2024-04-21"), ("2024-08-05", "2024-09-15"), ("2025-06-02", "2025-07-13")]
    assert any("timestamps span 731.0 days" in w for w in as_logged["warnings"])
    assert total == pytest.approx(0.3285, abs=1e-4)
    # metrics.py takes the years from the dates (it counted rows, 18.69%, before the review)
    assert as_logged["cagr"] == pytest.approx(by_hand, abs=1e-12) and "from the dates" in as_logged["cagr_basis"]
    assert calendar["cagr"] == pytest.approx(by_hand, abs=1e-12) and by_hand == pytest.approx(0.15238, abs=1e-5)
    assert rows == pytest.approx(0.18693, abs=1e-5)
    assert as_logged["max_drawdown"] == pytest.approx(calendar["max_drawdown"], abs=1e-12)
    assert as_logged["max_drawdown"] == pytest.approx(-0.19625, abs=1e-5)

    good = json.dumps({"cagr": by_hand, "volatility": calendar["volatility_annual"],
                       "sharpe": calendar["sharpe_annual"], "max_drawdown": calendar["max_drawdown"]}, indent=2)
    assert re.search(grader("cagr"), good) and re.search(grader("max-drawdown"), good)
    for wrong in (rows, (1 + total) ** (252 / 731) - 1, (1 + total) ** (252 / 605) - 1):
        assert not re.search(grader("cagr"), json.dumps({"cagr": wrong})), wrong

    ep = pytest.importorskip("empyrical")
    qs = pytest.importorskip("quantstats")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs_rows = qs.stats.cagr(r, periods=365)
        qs_252 = qs.stats.cagr(r)
        qs_nan = qs.stats.cagr(full, periods=365)
        qs_zero = qs.stats.cagr(full.fillna(0.0), periods=365)
        ep_nan = ep.annual_return(full.to_numpy(), annualization=365)
    print(f"quantstats {qs_rows:.4%} (default 252: {qs_252:.4%}); quantstats on NaN-reindexed {qs_nan:.4%}, "
          f"on zero-filled {qs_zero:.4%}; empyrical on NaN-reindexed {ep_nan:.4%}")
    assert qs_zero == pytest.approx(by_hand, abs=1e-12) and by_hand == pytest.approx(ep_nan, abs=1e-12)
    assert qs_rows == pytest.approx(rows, abs=1e-12) and qs_nan == pytest.approx(qs_rows, abs=1e-12)
    assert qs_rows == pytest.approx(0.18693, abs=1e-5) and qs_252 == pytest.approx(0.12560, abs=1e-5)
    assert not re.search(grader("cagr"), json.dumps({"cagr": qs_252}))


def test_eval_prose_numbers_of_the_other_cases():
    """The numbers the llm graders of 5m-tearsheet and smoothed-monthly quote, from each prompt's
    own generator."""
    import math

    from scipy.signal import lfilter
    m = _metrics()
    rng = np.random.default_rng(42)  # performance-metrics--5m-tearsheet
    idx = pd.date_range("2025-05-01", periods=8640, freq="5min", tz="UTC")
    r = m.compute(rng.normal(1.5e-5, 1.2e-3, len(idx)), 105120.0, times=pd.Series(idx), interval_seconds=300.0)
    sr = r["sharpe_annual"]
    alt = {p: round(sr * math.sqrt(p / 105120), 2) for p in (252, 365, 8760)}
    cagr = (1 + r["total_return"]) ** (365 / 30) - 1
    print(f"\n5m: Sharpe {sr:.2f} (at 252/365/8760: {alt}), CI {[round(x, 1) for x in r['sharpe_ci95_annual']]}, "
          f"PSR {r['psr_vs_0']:.2f}, 30-day return {r['total_return']:.1%}, annualised {cagr:.0%}")
    assert round(sr, 2) == 2.16 and alt == {252: 0.11, 365: 0.13, 8760: 0.62} and r["cagr"] is None
    assert [round(x, 1) for x in r["sharpe_ci95_annual"]] == [-4.7, 9.0] and round(r["psr_vs_0"], 2) == 0.73
    assert round(r["total_return"], 3) == 0.065 and round(cagr, 2) == 1.15

    rng = np.random.default_rng(11)  # performance-metrics--smoothed-monthly
    x = 0.006 + lfilter([1.0], [1.0, -0.5], rng.normal(0, 0.02, 120)) * np.sqrt(0.75)
    mo = m.compute(x, 12.0)
    lag1 = mo["sharpe_per_period"] * m.lo_eta(12, mo["acf"][:1])
    print(f"monthly: lag-1 {mo['acf'][0]:.2f}, sqrt(12) Sharpe {mo['sharpe_annual']:.2f}, Lo ({mo['acf_lags']} lags) "
          f"{mo['sharpe_annual_lo']:.2f}, Lo (lag 1 only) {lag1:.2f}")
    assert round(mo["acf"][0], 2) == 0.42 and mo["acf_lags"] == 4 and mo["ljung_box_p"] < 0.05
    assert round(mo["sharpe_annual"], 2) == 1.40 and round(mo["sharpe_annual_lo"], 2) == 0.90 and round(lag1, 2) == 1.05


def test_eval_prose_numbers_daily_rf_empyrical():
    """The numbers the graders of performance-metrics--daily-rf-empyrical quote."""
    ep = pytest.importorskip("empyrical")
    qs = pytest.importorskip("quantstats")
    m = _metrics()
    s = np.random.default_rng(5).normal(0.0015, 0.02, 730)
    rf_p = 1.04 ** (1 / 365) - 1
    ours = m.compute(s, 365.0, rf=0.04)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = {"sortino": ep.sortino_ratio(s, required_return=rf_p, annualization=365),
               "rf_as_per_period": ep.sharpe_ratio(s, risk_free=0.04),
               "rf_as_per_period_365": ep.sharpe_ratio(s, risk_free=0.04, annualization=365),
               "252_per_period_rf": ep.sharpe_ratio(s, risk_free=rf_p),
               "qs_252": qs.stats.sharpe(pd.Series(s, index=pd.date_range("2023-01-01", periods=730, tz="UTC")), rf=0.04),
               "no_rf": ep.sharpe_ratio(s, annualization=365)}
    print("\ndaily rf:", f"Sharpe {ours['sharpe_annual']:.2f}, Sortino {ours['sortino_annual']:.2f};",
          {k: round(v, 2) for k, v in got.items()})
    assert round(ours["sharpe_annual"], 2) == 1.09 and round(ours["sortino_annual"], 2) == 1.62
    assert got["sortino"] == pytest.approx(ours["sortino_annual"], rel=1e-12)
    assert round(got["rf_as_per_period"], 1) == -30.9 and round(got["rf_as_per_period_365"], 1) == -37.2
    assert round(got["252_per_period_rf"], 2) == 0.91 and round(got["qs_252"], 2) == 0.87
    assert round(got["no_rf"], 2) == 1.20
