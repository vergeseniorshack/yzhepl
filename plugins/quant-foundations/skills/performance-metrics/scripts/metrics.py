#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Performance statistics that are right for the market's calendar, with their uncertainty.

    python metrics.py --input returns.parquet                     # columns: time, ret
    python metrics.py --input equity.csv --equity-col equity --calendar equity
    python metrics.py --input bars.parquet --price-col close      # buy-and-hold of the price
    python metrics.py --source aperiodic --sample btc-5m          # free sample, buy-and-hold
    ... --rf 0.04 --benchmark-sr 1.0 --tearsheet out.html --json out.json

Periods per year come from the bar interval (inferred from the time column, or --interval) and
the calendar: 24/7 by default (365 days: 105,120 five-minute bars, 8,760 hours, 365 days), or
--calendar equity (252 days). It is printed on every report. Nothing here uses a silent 252.

What it reports: total return, CAGR only for a window of a year or more (years from the
timestamps, not the row count), volatility, Sharpe with an analytic 95% interval (Lo 2002 /
Opdyke 2007, skew and kurtosis included) and a stationary block-bootstrap interval, Sharpe scaled
by Lo's eta(q) for autocorrelation with a Newey-West interval (Lo 2002, non-IID), Sortino (downside
deviation over all periods), max drawdown and the longest time under water, skew and raw
kurtosis, hit rate, PSR and MinTRL. With quantstats and empyrical installed it checks that they
agree once given the same periods, and --tearsheet writes the quantstats HTML with those periods.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd

import qsio

N01 = NormalDist()
DAY = 86400.0


# --------------------------------------------------------------------------- annualisation
def infer_interval_seconds(times: pd.Series) -> float | None:
    """Median spacing of the time column, in seconds (None if it cannot be inferred)."""
    if times is None or len(times) < 3:
        return None
    d = pd.Series(pd.to_datetime(times, utc=True)).diff().dropna().dt.total_seconds()
    d = d[d > 0]
    return float(d.median()) if len(d) else None


def resolve_periods(times=None, interval: str | None = None, calendar: str = "24/7",
                    periods_per_year: float | None = None) -> tuple[float, float | None, str]:
    """Return (periods per year, interval seconds, a sentence saying where they came from)."""
    inferred = infer_interval_seconds(times)
    sec = None
    if inferred is not None and inferred < 1.0:
        raise SystemExit(f"the time column is spaced {inferred:.3g}s apart: integer epoch timestamps "
                         "were read as nanoseconds. Convert them first (pd.to_datetime(t, unit='s') "
                         "or unit='ms') or pass --interval with no time column")
    if interval:
        try:
            sec = float(qsio.INTERVAL_SECONDS[interval]) if interval in qsio.INTERVAL_SECONDS \
                else float(pd.Timedelta(interval).total_seconds())
        except ValueError:
            raise SystemExit(f"--interval {interval} is not an interval; one of "
                             f"{', '.join(qsio.INTERVAL_SECONDS)}") from None
        if inferred and abs(inferred - sec) / sec > 0.01:
            raise SystemExit(f"--interval {interval} is {sec:.0f}s but the time column is spaced "
                             f"{inferred:.0f}s apart (median). Fix one of them.")
    else:
        sec = inferred
    if periods_per_year:
        return float(periods_per_year), sec, f"{periods_per_year:,.6g} periods a year (given)"
    for lo, hi, ppy, name in ((6, 8, 52, "weekly"), (27, 32, 12, "monthly"), (88, 93, 4, "quarterly")):
        if sec is not None and lo * DAY <= sec <= hi * DAY:  # calendar months differ in length; 52
            # weeks a year on either calendar (as qsio.periods_per_year("1w")), not 252 / 7 = 36
            return float(ppy), sec, f"{ppy} periods a year ({name} returns)"
    if sec is None:
        raise SystemExit("cannot tell the bar interval: pass --interval (5m, 1h, 1d, ...) or "
                         "--periods-per-year, or give the file a time column")
    ppy = qsio.periods_per_year(sec, calendar)
    label = next((k for k, v in qsio.INTERVAL_SECONDS.items() if v == sec), f"{sec:.0f}s")
    why = ("24/7 calendar, 365 days" if calendar == "24/7"
           else "equity calendar, 252 days" + (", 6.5-hour sessions" if sec < DAY else ""))
    return ppy, sec, f"{ppy:,.6g} periods a year ({label} bars, {why})"


# --------------------------------------------------------------------------- statistics
def lo_eta(q: int, rhos) -> float:
    """Lo (2002) eq. 17: SR(q) = eta(q) * SR for q-period aggregation, autocorrelations rho_1..rho_L
    (zero beyond L). eta(q) = sqrt(q) when returns are serially uncorrelated."""
    q = int(round(q))
    rhos = np.asarray(rhos, dtype=float)[: max(q - 1, 0)]
    k = np.arange(1, len(rhos) + 1)
    denom = q + 2.0 * float(np.sum((q - k) * rhos))
    return float(q / math.sqrt(denom)) if denom > 0 else float("nan")


def lo_eta_ar1(q: int, rho: float) -> float:
    """eta(q) for AR(1) returns with coefficient rho (rho_k = rho**k)."""
    return lo_eta(q, rho ** np.arange(1, int(q)))


def sharpe_se(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Standard error of a per-period Sharpe estimate (Lo 2002 for iid normal; skew and RAW
    kurtosis terms as in Mertens 2002 / Opdyke 2007). Same denominator as the PSR."""
    v = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) / (n - 1)
    return math.sqrt(v) if v > 0 else float("nan")


def sharpe_se_hac(x, lags: int) -> float:
    """Standard error of the per-period Sharpe for serially dependent returns: Lo (2002, non-IID
    case), GMM on the moments (r - mu, (r - mu)^2 - sigma^2) with a Newey-West (Bartlett) long-run
    covariance over `lags`. With lags = 0 it is the skew and raw-kurtosis formula above (population
    moments, denominator n)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    d = x - x.mean()
    s2 = float(np.mean(d ** 2))
    if not s2 > 0 or n < 3:
        return float("nan")
    m = np.column_stack([d, d ** 2 - s2])
    S = m.T @ m / n
    for k in range(1, min(int(lags), n - 1) + 1):
        G = m[k:].T @ m[:-k] / n
        S += (1.0 - k / (lags + 1.0)) * (G + G.T)
    g = np.array([1.0 / math.sqrt(s2), -float(x.mean()) / (2.0 * s2 ** 1.5)])
    v = float(g @ S @ g) / n
    return math.sqrt(v) if v > 0 else float("nan")


def psr(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey and Lopez de Prado 2012). sr, sr_star PER PERIOD; kurt RAW."""
    se = sharpe_se(sr, n, skew, kurt)
    return float(N01.cdf((sr - sr_star) / se)) if se == se else float("nan")


def min_trl(sr: float, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0,
            alpha: float = 0.05) -> float:
    """Minimum track record length in observations for PSR(sr_star) >= 1 - alpha."""
    if math.isnan(sr) or math.isnan(skew) or math.isnan(kurt) or sr <= sr_star:
        return float("inf")
    return 1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) * (N01.inv_cdf(1 - alpha) / (sr - sr_star)) ** 2


def downside_deviation(r: np.ndarray, mar: float = 0.0) -> float:
    """sqrt(mean(min(r - mar, 0)^2)) over ALL periods (Sortino and Price 1994), not the std of
    the losing periods only."""
    return float(np.sqrt(np.mean(np.minimum(r - mar, 0.0) ** 2)))


def drawdowns(r: np.ndarray) -> dict:
    """Drawdowns of the simple-return equity curve, starting from capital 1 (a loss on the first
    period counts). Indices refer to the equity curve: 0 is the start, i is after return i."""
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    trough = int(np.argmin(dd))
    # the drawdown starts at the LAST time the equity stood at its running peak before the trough
    peak_i = int(np.nonzero(eq[: trough + 1] >= peak[trough])[0][-1])
    after = np.nonzero(eq[trough:] >= peak[trough])[0]
    rec = int(trough + after[0]) if len(after) and dd[trough] < 0 else None
    # longest spell under water, peak to recovery (or to the end if not recovered)
    longest, ongoing, start, span = 0, False, None, (0, 0)
    for i in range(1, len(eq)):
        if dd[i] < 0 and start is None:
            start = i - 1
        if start is not None and (dd[i] >= 0 or i == len(eq) - 1):
            end_open = dd[i] < 0
            length = i - start
            if length > longest:
                longest, ongoing, span = length, end_open, (start, i)
            start = None
    return {"max_drawdown": float(dd[trough]), "peak_index": peak_i, "trough_index": trough,
            "recovery_index": rec, "longest_underwater_periods": int(longest),
            "longest_underwater_ongoing": bool(ongoing), "longest_underwater_span": span, "equity": eq}


def _moments(x: np.ndarray) -> tuple[float, float]:
    """Sample skew and RAW kurtosis (normal = 3), bias-corrected as pandas and quantstats do."""
    s = pd.Series(x)
    return float(s.skew()), float(s.kurt()) + 3.0


def ljung_box_p(rhos, n: int) -> float:
    """Ljung-Box p-value from autocorrelations rho_1..rho_L: Q = n (n + 2) sum rho_k^2 / (n - k),
    chi-squared with L degrees of freedom. The same number as statsmodels' acorr_ljungbox, which
    recomputes the autocorrelations without the FFT: 55 seconds on a year of 1-minute returns."""
    from scipy.stats import chi2
    rhos = np.asarray(rhos, dtype=float)
    k = np.arange(1, len(rhos) + 1)
    q = n * (n + 2.0) * float(np.sum(rhos ** 2 / (n - k)))
    return float(chi2.sf(q, len(rhos)))


def newey_west_lags(n: int) -> int:
    return max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))


def bootstrap_sharpe(excess: np.ndarray, ppy: float, reps: int, seed: int = 0) -> tuple[float, float, float]:
    """Stationary block bootstrap (Politis and Romano 1994; block length by Politis and White 2004)
    interval for the annualised Sharpe. Keeps serial dependence the iid formula ignores."""
    from arch.bootstrap import StationaryBootstrap, optimal_block_length
    block = max(1.0, float(optimal_block_length(excess)["stationary"].iloc[0]))
    bs = StationaryBootstrap(block, excess, seed=np.random.default_rng(seed))
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = bs.apply(lambda a: np.array([a.mean() / a.std(ddof=1)]), reps)[:, 0] * math.sqrt(ppy)
    sims = sims[np.isfinite(sims)]
    if not len(sims):
        return float("nan"), float("nan"), block
    lo, hi = np.percentile(sims, [2.5, 97.5])
    return float(lo), float(hi), block


def compute(r, ppy: float, times=None, interval_seconds: float | None = None, rf: float = 0.0,
            mar: float | None = None, benchmark_sr: float = 0.0, acf_lags: int | None = None,
            min_years: float = 1.0, bootstrap: int = 0, seed: int = 0, split_weekend: bool = False) -> dict:
    """All statistics for simple per-period returns r. rf, mar and benchmark_sr are ANNUAL;
    they are converted to per period here (rf compounding: (1 + rf)^(1/ppy) - 1)."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 4:
        raise SystemExit(f"only {n} returns; need at least 4 (sample kurtosis requires 4)")
    warn: list[str] = []
    rf_p = (1.0 + rf) ** (1.0 / ppy) - 1.0
    mar_p = rf_p if mar is None else (1.0 + mar) ** (1.0 / ppy) - 1.0
    ex = r - rf_p
    mu, sd = float(ex.mean()), float(ex.std(ddof=1))
    sr = mu / sd if sd > 0 else float("nan")
    skew, kurt = _moments(ex)
    years = n / ppy
    out: dict = {"n_returns": n, "periods_per_year": ppy, "years_of_data": years,
                 "rf_annual": rf, "rf_per_period": rf_p}
    if not sd > 0:
        warn.append("the returns do not vary: Sharpe, its interval, PSR and the autocorrelation "
                    "are undefined (is the column constant, or all zero?)")

    t = None
    cagr_years, basis = years, "years = returns / periods per year"
    if times is not None and len(times) == n and interval_seconds:
        t = pd.to_datetime(pd.Series(times), utc=True).reset_index(drop=True)
        span_days = ((t.iloc[-1] - t.iloc[0]).total_seconds() + interval_seconds) / DAY
        out.update(start=str(t.iloc[0]), end=str(t.iloc[-1]), calendar_days=span_days)
        if abs(span_days / 365.0 - years) / years > 0.02:
            # CAGR is growth per calendar year: when the rows do not fill the dates (missing
            # bars, a wrong calendar), take the years from the dates; quantstats and empyrical
            # count rows and inflate it
            cagr_years, basis = span_days / 365.0, f"years from the dates ({span_days:.1f} days / 365), not the rows"
            why = ("bars are missing (gaps), or the calendar is wrong" if years * 365 < span_days
                   else "there are more bars than the calendar allows (e.g. holidays kept on an "
                        "equity calendar), or the calendar is wrong")
            warn.append(f"{n} returns at {ppy:,.6g} a year are {years * 365:.1f} days, but the "
                        f"timestamps span {span_days:.1f} days: {why}. CAGR and time under water "
                        "use the dates; Sharpe and volatility use the rows as given (reindex with 0 "
                        "where the strategy was flat)")
        if interval_seconds >= DAY and n > 20 and not (t.dt.day_of_week >= 5).any() and ppy > 300:
            warn.append("no weekend bars in a 24/7 calendar: if this is an equity series, pass "
                        "--calendar equity")
    if np.abs(r).max() > 1.0:
        warn.append(f"a single-period return of {np.abs(r).max():.2f} (over 100%): are these "
                    "percent rather than decimals? Divide by 100")

    total = float(np.prod(1.0 + r) - 1.0)
    out["total_return"] = total
    out.update(years_for_cagr=cagr_years, cagr_basis=basis)
    if total <= -1.0:
        out["cagr"] = None
        out["cagr_note"] = "not defined: compounded equity reached zero or below (total return <= -100%)"
    elif cagr_years >= min_years:
        out["cagr"] = float((1.0 + total) ** (1.0 / cagr_years) - 1.0)
    else:
        out["cagr"] = None
        out["cagr_note"] = (f"not annualised: the window is {cagr_years * 365:.0f} days, under "
                            f"{min_years * 365:.0f}; an annualised return from it is an extrapolation")
    out["volatility_annual"] = float(r.std(ddof=1) * math.sqrt(ppy))
    out["mean_return_per_period"] = float(r.mean())
    if out["volatility_annual"] > 3.0 and np.abs(r).max() <= 1.0:
        warn.append(f"annualised volatility of {out['volatility_annual']:.0%}: are these percent "
                    "rather than decimals (0.5 meaning 0.5%)? Divide by 100")

    # Sharpe: per period, iid scaling, interval, and Lo's autocorrelation-aware scaling
    se = sharpe_se(sr, n, skew, kurt)
    z = N01.inv_cdf(0.975)
    out.update(sharpe_per_period=sr, sharpe_annual=sr * math.sqrt(ppy),
               sharpe_if_252=sr * math.sqrt(252) if ppy > 252 * 1.01 else None,
               sharpe_se_per_period=se,
               sharpe_ci95_annual=[(sr - z * se) * math.sqrt(ppy), (sr + z * se) * math.sqrt(ppy)])
    lags = min(acf_lags or newey_west_lags(n), n - 1)
    from statsmodels.tsa.stattools import acf
    if sd > 0:
        rhos = acf(ex, nlags=lags, fft=True)[1:]
        lb_p = ljung_box_p(rhos, n)
    else:
        rhos, lb_p = np.full(lags, np.nan), float("nan")
    eta = lo_eta(int(round(ppy)), rhos)
    # Lo (2002) non-IID: a Newey-West standard error of the per-period Sharpe, and the annual
    # Sharpe and its interval both scaled by eta(q) (eta treated as known)
    se_hac = sharpe_se_hac(ex, lags) if sd > 0 else float("nan")
    lo_ok = eta == eta and se_hac == se_hac
    out.update(acf_lags=lags, acf=[float(x) for x in rhos], ljung_box_p=lb_p,
               autocorrelation_significant=bool(lb_p < 0.05), lo_eta=eta,
               sharpe_annual_lo=sr * eta if eta == eta else None,
               sharpe_se_per_period_hac=se_hac,
               sharpe_ci95_annual_lo=[(sr - z * se_hac) * eta, (sr + z * se_hac) * eta] if lo_ok else None)
    if lb_p < 0.05:
        warn.append(f"returns are autocorrelated (Ljung-Box p = {lb_p:.3g} at {lags} lags): quote the "
                    "Lo-adjusted Sharpe with the interval on its row, not sqrt(periods) scaling; PSR "
                    "and MinTRL assume independent returns (Newey-West versions are in the table)")
    if bootstrap and (n < 20 or not sd > 0):
        warn.append(f"no block-bootstrap interval: it needs at least 20 varying returns (have {n})")
    elif bootstrap:
        lo, hi, block = bootstrap_sharpe(ex, ppy, bootstrap, seed)
        out.update(sharpe_ci95_annual_bootstrap=[lo, hi], bootstrap_reps=bootstrap,
                   bootstrap_block=block)
        if eta == eta:  # the same per-period draws, scaled like the Lo-adjusted point
            out["sharpe_ci95_annual_lo_bootstrap"] = [lo / math.sqrt(ppy) * eta, hi / math.sqrt(ppy) * eta]

    dd_dev = downside_deviation(r, mar_p)
    out["sortino_annual"] = float((r.mean() - mar_p) / dd_dev * math.sqrt(ppy)) if dd_dev > 0 else None
    dd = drawdowns(r)
    out.update({k: v for k, v in dd.items() if k != "equity"})
    per_day = 365.0 / ppy  # calendar days per period
    out["longest_underwater_days"] = dd["longest_underwater_periods"] * per_day
    if times is not None and len(times) == n:
        tt = pd.to_datetime(pd.Series(times), utc=True).reset_index(drop=True)
        at = lambda j: None if j is None else ("start" if j == 0 else str(tt.iloc[j - 1]))  # noqa: E731
        out.update(peak_time=at(dd["peak_index"]), trough_time=at(dd["trough_index"]),
                   recovery_time=at(dd["recovery_index"]))
        if t is not None and dd["longest_underwater_periods"]:
            # equity point j stands at the close of return j - 1 (0 = the start): count the
            # calendar time between those points, so missing bars inside the spell count too
            close = lambda j: t.iloc[0] if j == 0 else t.iloc[j - 1] + pd.Timedelta(seconds=interval_seconds)  # noqa: E731
            a, b = dd["longest_underwater_span"]
            out["longest_underwater_days"] = (close(b) - close(a)).total_seconds() / DAY
    out["calmar"] = (out["cagr"] / abs(dd["max_drawdown"])) if out["cagr"] is not None and dd["max_drawdown"] < 0 else None

    out.update(skew=skew, kurtosis_raw=kurt, kurtosis_excess=kurt - 3.0,
               hit_rate=float((r > 0).mean()),
               hit_rate_nonzero=float((r[r != 0] > 0).mean()) if (r != 0).any() else None)
    sr_star = benchmark_sr / math.sqrt(ppy)
    out.update(psr_vs_0=psr(sr, n, skew, kurt, 0.0), benchmark_sr_annual=benchmark_sr,
               psr_vs_benchmark=psr(sr, n, skew, kurt, sr_star))
    mtrl = min_trl(sr, skew, kurt, sr_star)
    out.update(min_trl_periods=mtrl, min_trl_days=mtrl * per_day if mtrl != float("inf") else None)
    # the same two with the Newey-West variance per observation in place of the iid one
    if se_hac == se_hac:
        z95 = N01.inv_cdf(0.95)
        mt_hac = 1.0 + n * se_hac ** 2 * (z95 / (sr - sr_star)) ** 2 if sr > sr_star else float("inf")
        out.update(psr_vs_0_hac=float(N01.cdf(sr / se_hac)),
                   psr_vs_benchmark_hac=float(N01.cdf((sr - sr_star) / se_hac)),
                   min_trl_periods_hac=mt_hac,
                   min_trl_days_hac=mt_hac * per_day if mt_hac != float("inf") else None)

    if split_weekend and times is not None and len(times) == n:
        wk = pd.to_datetime(pd.Series(times), utc=True).dt.day_of_week.to_numpy() >= 5
        if wk.any() and (~wk).any():
            sd_wd, sd_we = float(r[~wk].std(ddof=1)), float(r[wk].std(ddof=1))
            out["by_session"] = {"weekday_vol_annual": sd_wd * math.sqrt(ppy),
                                 "weekend_vol_annual": sd_we * math.sqrt(ppy),
                                 "weekend_to_weekday_vol": sd_we / sd_wd if sd_wd > 0 else float("nan"),
                                 "weekday_n": int((~wk).sum()), "weekend_n": int(wk.sum())}
    out["warnings"] = warn
    return out


# --------------------------------------------------------------------------- libraries
def _series(r, times=None) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(times), utc=True)) if times is not None \
        else pd.date_range("2000-01-01", periods=len(r), freq="D", tz="UTC")
    return pd.Series(np.asarray(r, dtype=float), index=idx)


def library_check(r, ppy: float, rf: float = 0.0, times=None) -> dict:
    """Recompute with quantstats and empyrical, passing the periods explicitly, and report the
    largest difference from compute(). Libraries that are not installed are skipped."""
    ours = compute(r, ppy, rf=rf)
    s = _series(r, times)
    rf_p = (1.0 + rf) ** (1.0 / ppy) - 1.0
    got: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import quantstats as qs
            got["quantstats"] = {
                "sharpe_annual": float(qs.stats.sharpe(s, rf=rf, periods=ppy)),
                "sortino_annual": float(qs.stats.sortino(s, rf=rf, periods=ppy)),
                "volatility_annual": float(qs.stats.volatility(s, periods=ppy)),
                "max_drawdown": float(qs.stats.max_drawdown(s)),
                "psr_vs_0": float(qs.stats.probabilistic_sharpe_ratio(s, rf=rf, periods=ppy)),
                "total_return": float(qs.stats.comp(s)),
            }
            if ours["cagr"] is not None:
                got["quantstats"]["cagr"] = float(qs.stats.cagr(s, periods=ppy))
        except ImportError:
            pass
        try:
            import empyrical as ep
            got["empyrical"] = {
                "sharpe_annual": float(ep.sharpe_ratio(s.values, risk_free=rf_p, annualization=ppy)),
                "sortino_annual": float(ep.sortino_ratio(s.values, required_return=rf_p, annualization=ppy)),
                "volatility_annual": float(ep.annual_volatility(s.values, annualization=ppy)),
                "max_drawdown": float(ep.max_drawdown(s.values)),
            }
        except ImportError:
            pass
    def _gap(d):  # only statistics both sides define (a constant series has no Sharpe or Sortino)
        g = [abs(v - ours[k]) for k, v in d.items() if ours[k] is not None and math.isfinite(ours[k])
             and math.isfinite(v)]
        return max(g) if g else float("nan")
    diffs = {lib: _gap(d) for lib, d in got.items()}
    return {"values": got, "max_abs_diff": diffs}


def tearsheet(r, ppy: float, path: str, times=None, rf: float = 0.0, title: str = "Strategy") -> str:
    """quantstats HTML tearsheet with the right periods. The exact call is the one to copy:
    qs.reports.html(returns, rf=rf, periods_per_year=ppy, output=path, title=title)."""
    try:
        import quantstats as qs
    except ImportError:
        raise SystemExit("--tearsheet needs quantstats: pip install quantstats") from None
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    s = _series(r, times)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs.reports.html(s, rf=rf, periods_per_year=ppy, output=path, title=title)
    return path


# --------------------------------------------------------------------------- report
def _pct(x, d=2):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def _num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


def markdown(res: dict, provenance: str, how: str) -> str:
    L = [f"## Performance: {provenance}", ""]
    if "start" in res:
        L.append(f"Window: {res['start']} to {res['end']}, {res['n_returns']:,} returns "
                 f"({res['calendar_days']:.1f} calendar days).")
    else:
        L.append(f"{res['n_returns']:,} returns ({res['years_of_data'] * 365:.1f} days at this calendar).")
    L += [f"Annualisation: {how}.", "", "| Metric | Value | Note |", "|---|---|---|",
          f"| Total return (window) | {_pct(res['total_return'])} | compounded |"]
    L.append(f"| CAGR | {_pct(res['cagr'])} | {res.get('cagr_note', res['cagr_basis'])} |")
    L.append(f"| Volatility (annualised) | {_pct(res['volatility_annual'])} | |")
    ci = res["sharpe_ci95_annual"]
    note = f"95% CI [{ci[0]:.2f}, {ci[1]:.2f}] analytic (skew, kurtosis)"
    if "sharpe_ci95_annual_bootstrap" in res:
        b = res["sharpe_ci95_annual_bootstrap"]
        note += f"; [{b[0]:.2f}, {b[1]:.2f}] block bootstrap"
    L.append(f"| Sharpe (annualised) | {_num(res['sharpe_annual'])} | {note} |")
    if res.get("sharpe_if_252") is not None:
        L.append(f"| (Sharpe at a default of 252) | ({_num(res['sharpe_if_252'])}) | what a library left at "
                 "252 prints for these returns: wrong for this calendar |")
    lo_note = ""
    if res.get("sharpe_ci95_annual_lo"):
        c = res["sharpe_ci95_annual_lo"]
        lo_note = f"95% CI [{c[0]:.2f}, {c[1]:.2f}] Newey-West"
        if res.get("sharpe_ci95_annual_lo_bootstrap"):
            b = res["sharpe_ci95_annual_lo_bootstrap"]
            lo_note += f"; [{b[0]:.2f}, {b[1]:.2f}] block bootstrap"
        lo_note += "; "
    L.append(f"| Sharpe, Lo-adjusted | {_num(res['sharpe_annual_lo'])} | {lo_note}eta(q) = {_num(res['lo_eta'], 1)} "
             f"vs sqrt(q) = {math.sqrt(res['periods_per_year']):.1f}; Ljung-Box p = {res['ljung_box_p']:.3g} |")
    L.append(f"| Sortino (annualised) | {_num(res['sortino_annual'])} | downside deviation over all periods |")
    w = ("peak_time", "trough_time", "recovery_time") if "peak_time" in res else \
        ("peak_index", "trough_index", "recovery_index")
    rec = res[w[2]] if res[w[2]] is not None else "not recovered"
    L.append(f"| Max drawdown | {_pct(res['max_drawdown'])} | peak {res[w[0]]}, trough {res[w[1]]}, "
             f"recovery {rec} |")
    L.append(f"| Longest time under water | {res['longest_underwater_periods']:,} periods "
             f"({res['longest_underwater_days']:.1f} days) | {'still under water' if res['longest_underwater_ongoing'] else 'recovered'} |")
    L.append(f"| Calmar | {_num(res['calmar'])} | needs a CAGR |")
    L.append(f"| Skew | {_num(res['skew'], 3)} | |")
    L.append(f"| Kurtosis (raw, normal = 3) | {_num(res['kurtosis_raw'], 3)} | excess = {_num(res['kurtosis_excess'], 3)} |")
    L.append(f"| Hit rate | {_pct(res['hit_rate'], 1)} | share of periods with a positive return |")
    ac = res["autocorrelation_significant"] and "psr_vs_0_hac" in res
    nw = lambda k, d=4: f"; Newey-West {_num(res[k], d)}" if ac else ""  # noqa: E731
    L.append(f"| PSR (true Sharpe > 0) | {_num(res['psr_vs_0'], 4)} | Bailey and Lopez de Prado (2012){nw('psr_vs_0_hac')} |")
    if res["benchmark_sr_annual"]:
        L.append(f"| PSR (true Sharpe > {res['benchmark_sr_annual']:g}) | {_num(res['psr_vs_benchmark'], 4)} | "
                 f"{nw('psr_vs_benchmark_hac').lstrip('; ')} |")
    days = lambda x: "not reachable: Sharpe at or below the benchmark" if x is None else f"{x:,.0f} days"  # noqa: E731
    mt = res["min_trl_days"]
    L.append(f"| MinTRL (95%, vs {res['benchmark_sr_annual']:g}) | {days(mt)} | track record needed"
             f"{'; Newey-West ' + days(res['min_trl_days_hac']) if ac else ''} |")
    if "by_session" in res:
        b = res["by_session"]
        L.append(f"| Vol weekday / weekend | {_pct(b['weekday_vol_annual'])} / {_pct(b['weekend_vol_annual'])} | "
                 f"weekend / weekday = {b['weekend_to_weekday_vol']:.2f} |")
    if res.get("library_check"):
        d = res["library_check"]["max_abs_diff"]
        L += ["", "Cross-check with the same periods: " + ", ".join(f"{k} max |diff| {v:.1e}" for k, v in d.items())]
        qc = res["library_check"]["values"].get("quantstats", {}).get("cagr")
        if qc is not None and res["cagr"] is not None and abs(qc - res["cagr"]) > 1e-9:
            L[-1] += (f". CAGR differs on purpose: quantstats' cagr() counts rows (years = returns / "
                      f"periods) and gives {qc:.2%}; over the dates it is {res['cagr']:.2%}")
    if res["warnings"]:
        L += ["", "Warnings:"] + [f"- {w}" for w in res["warnings"]]
    return "\n".join(L)


# --------------------------------------------------------------------------- CLI
def returns_from_frame(df: pd.DataFrame, args) -> tuple[np.ndarray, pd.Series | None, str]:
    tcol = args.time_col if args.time_col in df.columns else None
    times = df[tcol] if tcol else None
    if args.ret_col or (not args.equity_col and not args.price_col and "ret" in df.columns):
        col = args.ret_col or "ret"
        if col not in df.columns:
            raise SystemExit(f"no column '{col}'; columns are {list(df.columns)}")
        r = df[col].to_numpy(dtype=float)
        if args.log_returns:
            r = np.expm1(r)
        what = f"returns from '{col}'" + (" (log, converted to simple)" if args.log_returns else "")
    else:
        col = args.equity_col or args.price_col or ("equity" if "equity" in df.columns else "close")
        if col not in df.columns:
            raise SystemExit(f"no 'ret', 'equity' or 'close' column (have {list(df.columns)}); "
                             "pass --ret-col, --equity-col or --price-col")
        v = df[col].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if not ok.all():  # drop missing levels BEFORE differencing, so the move across the gap counts
            print(f"note: dropped {int((~ok).sum())} missing '{col}' values; the return across each "
                  "gap is kept", file=sys.stderr)
            v = v[ok]
            times = times[ok].reset_index(drop=True) if times is not None else None
        if (v <= 0).any():
            raise SystemExit(f"'{col}' has values <= 0; an equity curve or price must be positive "
                             "(dollar PnL is not a return: divide by the capital at risk)")
        r = v[1:] / v[:-1] - 1.0
        times = times.iloc[1:].reset_index(drop=True) if times is not None else None
        what = f"simple returns of '{col}'" + (" (buy and hold)" if args.price_col or col == "close" else "")
    bad = ~np.isfinite(r)
    if bad.any():
        print(f"note: dropped {int(bad.sum())} missing returns (not filled with 0)", file=sys.stderr)
        r = r[~bad]
        times = times[~bad].reset_index(drop=True) if times is not None else None
    return r, times, what


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(p, default_dataset="ohlcv")
    p.add_argument("--ret-col", help="simple per-period returns (decimals) [default: ret]")
    p.add_argument("--equity-col", help="an equity curve instead of returns")
    p.add_argument("--price-col", help="a price: report buy and hold")
    p.add_argument("--log-returns", action="store_true", help="--ret-col holds log returns")
    p.add_argument("--interval", help="bar interval (5m, 1h, 1d...); inferred from the time column if omitted")
    p.add_argument("--calendar", choices=["24/7", "equity"], default="24/7",
                   help="24/7 = 365 days a year (crypto, perps); equity = 252 days")
    p.add_argument("--periods-per-year", type=float, help="override the periods per year")
    p.add_argument("--rf", type=float, default=0.0, help="ANNUAL risk-free rate, decimal (0.04)")
    p.add_argument("--mar", type=float, help="ANNUAL minimum acceptable return for Sortino [default: rf]")
    p.add_argument("--benchmark-sr", type=float, default=0.0, help="ANNUAL Sharpe to beat for PSR/MinTRL")
    p.add_argument("--min-years", type=float, default=1.0, help="shortest window for a CAGR [1]")
    p.add_argument("--acf-lags", type=int, help="lags for the autocorrelation adjustment [Newey-West rule]")
    p.add_argument("--bootstrap", type=int, default=1000, help="block-bootstrap reps for the Sharpe CI (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-weekend", action="store_true", help="also report weekday and weekend vol")
    p.add_argument("--no-library-check", action="store_true", help="skip the quantstats/empyrical cross-check")
    p.add_argument("--tearsheet", help="write a quantstats HTML tearsheet here (with the right periods)")
    p.add_argument("--json", help="write the full result as JSON here")
    args = p.parse_args(argv)
    if args.source == "aperiodic" and not (args.ret_col or args.equity_col or args.price_col):
        args.price_col = "close" if (args.dataset or "ohlcv") == "ohlcv" else None
        if not args.price_col:
            raise SystemExit("with --dataset other than ohlcv, name the price with --price-col")
    try:
        df, provenance = qsio.load_from_args(args)
    except (ValueError, FileNotFoundError) as e:  # unsorted or duplicated time, wrong file type
        raise SystemExit(str(e)) from None
    r, times, what = returns_from_frame(df, args)
    ppy, sec, how = resolve_periods(times, args.interval, args.calendar, args.periods_per_year)
    res = compute(r, ppy, times=times, interval_seconds=sec, rf=args.rf, mar=args.mar,
                  benchmark_sr=args.benchmark_sr, acf_lags=args.acf_lags, min_years=args.min_years,
                  bootstrap=args.bootstrap, seed=args.seed, split_weekend=args.split_weekend)
    res.update(source=provenance, input=what, annualisation=how, calendar=args.calendar)
    if not args.no_library_check:
        res["library_check"] = library_check(r, ppy, rf=args.rf, times=times)
    if args.tearsheet:
        tearsheet(r, ppy, args.tearsheet, times=times, rf=args.rf)
        res["tearsheet"] = args.tearsheet
        if res["cagr"] is None:
            res["warnings"].append("the tearsheet prints a CAGR anyway; for this window it is an "
                                   "extrapolation and should not be quoted")
    print(markdown(res, f"{provenance}, {what}", how))
    if args.tearsheet:
        print(f"\nTearsheet: {args.tearsheet} (quantstats, periods_per_year={ppy:g})")
    if args.json:
        def _clean(v):
            if isinstance(v, float):
                return None if (math.isnan(v) or math.isinf(v)) else v
            if isinstance(v, dict):
                return {k: _clean(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_clean(val) for val in v]
            return v
        with open(args.json, "w") as f:
            json.dump(_clean(res), f, indent=2, default=float)
    return res


if __name__ == "__main__":
    main()
