#!/usr/bin/env python3
"""Does a signal predict returns, over what horizon, and how fast does it decay?

For each signal column, separately:
- CONTEMPORANEOUS: correlation with the return of the same bar the signal was measured over.
  This is explanation, not prediction: a feature computed over bar t cannot be traded on bar t.
- PREDICTIVE, per horizon h: IC (Pearson) and rank IC (Spearman) with the forward return from the
  moment the signal is known (the bar's close, plus --latency bars) over h bars. Overlapping
  horizons get HAC standard errors: Hansen-Hodrick (uniform kernel, h-1 lags) by default,
  Newey-West (Bartlett) with --kernel bartlett. The naive OLS t-stat is printed beside it so the
  inflation is visible; a non-overlapping subsample (every h-th bar) is the cross-check.
- DECAY: the IC of the signal against the ONE-bar return k bars ahead, k = 1..K, fitted with
  A * exp(-lambda (k-1)); half-life = ln 2 / lambda bars.
- QUANTILES: forward return by signal bucket, buckets from a trailing window only (no full-sample
  quantiles), top minus bottom with its HAC t-stat.
- TURNOVER: signal autocorrelation, how often sign(signal) flips, and the break-even cost per side
  of a sign(signal) rule held one bar.
- STABILITY: IC at the first horizon in each half of the sample.

Bars are left-labelled (time = open; values known at time + interval). Annualisation is not
needed here; nothing in this script places or suggests a trade.

Example:
    python ic_decay.py --input bars.parquet --signal ofi --interval 5m --horizons 1,3,6,12,48
    python ic_decay.py --source aperiodic --dataset flow --signal volume_delta   # free BTC 5m sample
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import qsio


# ----------------------------------------------------------------------------- statistics
def long_run_var(g: np.ndarray, lags: int, kernel: str = "uniform") -> float:
    """Sum of autocovariances of g (not demeaned: g = x*u has mean zero by construction)."""
    n = len(g)
    s = float(g @ g)
    for j in range(1, lags + 1):
        w = 1.0 if kernel == "uniform" else 1.0 - j / (lags + 1)
        s += 2.0 * w * float(g[j:] @ g[:-j])
    return s / n


def slope_t(x, y, lags: int = 0, kernel: str = "uniform") -> dict:
    """OLS of y on x with an intercept: slope, HAC t, naive t, and the correlation.

    HAC variance of the slope with demeaned x: n * LRV(x u) / (sum x^2)^2. If the uniform kernel
    gives a non-positive variance (it can), falls back to Bartlett with the same lags.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n < 10 or x.std() == 0 or y.std() == 0:
        return dict(n=n, ic=float("nan"), t_hac=float("nan"), t_naive=float("nan"), kernel=kernel)
    xd, yd = x - x.mean(), y - y.mean()
    sxx = float(xd @ xd)
    b = float(xd @ yd) / sxx
    u = yd - b * xd
    g = xd * u
    used = kernel
    lrv = long_run_var(g, lags, kernel)
    if lrv <= 0 and kernel == "uniform":
        lrv, used = long_run_var(g, lags, "bartlett"), "bartlett (uniform was not positive)"
    se_hac = math.sqrt(n * lrv) / sxx if lrv > 0 else float("nan")
    se_naive = math.sqrt(float(u @ u) / (n - 2) / sxx)
    ic = float(np.corrcoef(x, y)[0, 1])
    if se_naive == 0:  # y is an exact linear function of x: no residual, no t-stat
        return dict(n=n, ic=ic, slope=b, se_hac=se_hac, t_hac=float("nan"), t_naive=float("nan"),
                    se_ratio=float("nan"), kernel=used)
    return dict(n=n, ic=ic, slope=b, se_hac=se_hac, t_hac=b / se_hac, t_naive=b / se_naive,
                se_ratio=se_hac / se_naive, kernel=used)


def ic_with_ci(x, y, lags=0, kernel="uniform", z=1.959963984540054) -> dict:
    """IC with a 95% interval: the slope's HAC standard error scaled by std(x)/std(y)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r = slope_t(x, y, lags, kernel)
    sx, sy = (float(x.std()), float(y.std())) if len(x) else (0.0, 0.0)
    se_hac = r.get("se_hac", float("nan"))
    se = se_hac * (sx / sy) if (sy > 0 and not math.isnan(se_hac)) else float("nan")
    r.update(ci_low=r["ic"] - z * se, ci_high=r["ic"] + z * se)
    return r


def _rank(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a)


# ----------------------------------------------------------------------------- returns
def forward_returns(price: pd.Series | None, ret1: pd.Series | None, h: int, latency: int = 0) -> pd.Series:
    """Forward return known after the signal: from the close of bar t+latency over h bars.

    price: close of each bar. ret1: the return OVER each bar (close[t-1] -> close[t]).
    """
    if price is not None:
        p = price.astype(float)
        return p.shift(-(latency + h)) / p.shift(-latency) - 1.0
    lr = np.log1p(ret1.astype(float))
    cum = lr.rolling(h).sum().shift(-(latency + h))
    return np.expm1(cum)


def one_bar_returns(price: pd.Series | None, ret1: pd.Series | None) -> pd.Series:
    if price is None:
        return ret1.astype(float)
    p = price.astype(float)
    return p / p.shift(1) - 1.0  # not pct_change(): it used to pad a missing price over the gap


# ----------------------------------------------------------------------------- evaluation
def evaluate(df: pd.DataFrame, signal: str, *, price_col: str | None = "close",
             ret_col: str | None = None, horizons=(1, 3, 6, 12, 24, 48), latency: int = 0,
             decay_lags: int = 24, quantiles: int = 5, bucket_window: int = 2000,
             kernel: str = "uniform") -> dict:
    ret1 = df[ret_col] if ret_col else None
    # an explicit --ret-col wins over a `close` column that happens to be in the file too
    price = df[price_col] if ret1 is None and price_col and price_col in df else None
    if price is None and ret1 is None:
        raise ValueError(f"need a price column ('{price_col}') or --ret-col")
    s = df[signal].astype(float)
    r1 = one_bar_returns(price, ret1)
    out = dict(signal=signal, latency_bars=latency, kernel=kernel, n_bars=int(len(df)))

    # contemporaneous: same bar
    m = s.notna() & r1.notna()
    c = slope_t(s[m], r1[m], 0, kernel)
    cr = slope_t(_rank(s[m].to_numpy()), _rank(r1[m].to_numpy()), 0, kernel)
    out["contemporaneous"] = dict(ic=c["ic"], rank_ic=cr["ic"], t=c["t_hac"], n=c["n"])

    # predictive, per horizon
    rows = []
    for h in horizons:
        f = forward_returns(price, ret1, h, latency)
        m = s.notna() & f.notna()
        x, y = s[m].to_numpy(), f[m].to_numpy()
        a = ic_with_ci(x, y, h - 1, kernel)
        rk = slope_t(_rank(x), _rank(y), h - 1, kernel)
        # every h-th BAR in time (not every h-th valid row: with NaNs in between those overlap)
        pos = np.flatnonzero(m.to_numpy())
        idx = np.flatnonzero((pos - pos[0]) % h == 0) if len(pos) else pos
        no = slope_t(x[idx], y[idx], 0, kernel)
        rows.append(dict(h=h, n=a["n"], ic=a["ic"], ci_low=a["ci_low"], ci_high=a["ci_high"],
                         rank_ic=rk["ic"], t_hac=a["t_hac"], t_rank_hac=rk["t_hac"],
                         t_naive=a["t_naive"], naive_over_hac=a["t_naive"] / a["t_hac"]
                         if a["t_hac"] else float("nan"),
                         t_nonoverlap=no["t_hac"], n_nonoverlap=no["n"], kernel=a["kernel"]))
    out["predictive"] = rows

    # decay: IC against the one-bar return k bars ahead
    dec = []
    for k in range(1, decay_lags + 1):
        f = r1.shift(-(latency + k))
        m = s.notna() & f.notna()
        a = slope_t(s[m], f[m], 0, kernel)
        dec.append(dict(k=k, ic=a["ic"], t=a["t_hac"]))
    out["decay"] = dec
    out["half_life"] = fit_half_life([d["k"] for d in dec], [d["ic"] for d in dec],
                                     [d["t"] for d in dec])

    # quantiles from a trailing window (past-only buckets)
    h0 = horizons[0]
    f0 = forward_returns(price, ret1, h0, latency)
    pct = s.rolling(bucket_window, min_periods=max(bucket_window // 4, 20)).rank(pct=True)
    b = np.ceil(pct * quantiles).clip(1, quantiles)
    q = []
    for k in range(1, quantiles + 1):
        sel = (b == k) & f0.notna()
        q.append(dict(bucket=k, n=int(sel.sum()), mean_fwd_bps=float(f0[sel].mean() * 1e4)))
    tb = ((b == quantiles) | (b == 1)) & f0.notna()
    tb_t = float("nan")
    if int(tb.sum()) >= 10:
        x_tb = (b[tb] == quantiles).astype(float).to_numpy()
        y_tb = f0[tb].to_numpy(float)
        if x_tb.std() > 0 and y_tb.std() > 0:
            xd, yd = x_tb - x_tb.mean(), y_tb - y_tb.mean()
            sxx = float(xd @ xd)
            beta = float(xd @ yd) / sxx
            u = yd - beta * xd
            # Keep original bar spacing for HAC lags: non-selected bars contribute 0 to the score.
            g_full = np.zeros(len(df), float)
            g_full[tb.to_numpy()] = xd * u
            lrv = long_run_var(g_full, h0 - 1, kernel)
            if lrv <= 0 and kernel == "uniform":
                lrv = long_run_var(g_full, h0 - 1, "bartlett")
            se_tb = math.sqrt(len(df) * lrv) / sxx if lrv > 0 else float("nan")
            tb_t = beta / se_tb if se_tb > 0 else float("nan")
    out["quantiles"] = dict(horizon=h0, window=bucket_window, buckets=q,
                            top_minus_bottom_bps=q[-1]["mean_fwd_bps"] - q[0]["mean_fwd_bps"],
                            t_hac=tb_t)

    # turnover and the break-even cost of sign(signal) held one bar (missing bars stay flat without fake flips)
    sign_raw = np.sign(s)
    sign_valid = sign_raw.dropna()
    fwd1 = r1.shift(-(latency + 1))
    m = sign_raw.notna() & fwd1.notna()
    gross = float((sign_raw[m] * fwd1[m]).mean()) if m.any() else float("nan")
    turn_valid = sign_valid.diff().abs().fillna(sign_valid.abs())
    turn = float(turn_valid.reindex(df.index)[m].mean()) if m.any() else 0.0
    flip_rate = float((sign_valid.diff().abs() > 0).iloc[1:].mean()) if len(sign_valid) > 1 else float("nan")
    out["turnover"] = dict(signal_autocorr_1=float(s.autocorr(1)),
                           sign_flip_rate=flip_rate,
                           sign_rule_gross_bps_per_bar=gross * 1e4,
                           sign_rule_breakeven_bps_per_side=gross / turn * 1e4 if turn > 0 else float("nan"))

    # stability: first horizon in each half
    f = forward_returns(price, ret1, h0, latency)
    m = (s.notna() & f.notna()).to_numpy()
    xs, ys = s.to_numpy()[m], f.to_numpy()[m]
    half = len(xs) // 2
    out["halves"] = [slope_t(xs[:half], ys[:half], h0 - 1, kernel)["ic"],
                     slope_t(xs[half:], ys[half:], h0 - 1, kernel)["ic"]]
    out["horizons_tried"] = len(horizons)
    out["bonferroni_t"] = bonferroni_t(len(horizons))
    return out


def fit_half_life(k, ic, t) -> dict:
    """Fit IC(k) = A exp(-lambda (k-1)); half-life = ln 2 / lambda (in bars)."""
    k, ic, t = (np.asarray(v, float) for v in (k, ic, t))
    if len(k) < 3 or not np.isfinite(t[0]) or abs(t[0]) < 2:
        return dict(half_life_bars=float("nan"), A=float("nan"), lam=float("nan"),
                    note="IC at one bar ahead is not distinguishable from zero (|t| < 2): no decay to fit")
    ok = np.isfinite(ic)
    k, ic = k[ok], ic[ok]
    if len(k) < 3:
        return dict(half_life_bars=float("nan"), A=float("nan"), lam=float("nan"),
                    note="fewer than 3 lags with an IC: no decay to fit")
    f = lambda kk, A, lam: A * np.exp(-lam * (kk - 1))
    p0_a = float(np.clip(ic[0], -1.0 + 1e-9, 1.0 - 1e-9))
    try:
        (A, lam), _ = optimize.curve_fit(f, k, ic, p0=(p0_a, 0.3),
                                         bounds=([-1.0, 1e-6], [1.0, 20.0]))
    except RuntimeError:
        return dict(half_life_bars=float("nan"), A=float("nan"), lam=float("nan"), note="fit failed")
    hl = float(math.log(2) / lam)
    note = (f"half-life is beyond the {int(k.max())} lags fitted (extrapolated); raise --decay-lags"
            if hl > k.max() else "")
    return dict(half_life_bars=hl, A=float(A), lam=float(lam), note=note)


def _row_corr(a: pd.DataFrame, b: pd.DataFrame, rank: bool) -> pd.Series:
    """Correlation across the columns of each row (one date, many assets), on the cells where both
    are present; NaN for a row with fewer than 3 such cells or no spread. rank=True is Spearman
    (average ranks for ties, as scipy.stats.spearmanr)."""
    m = a.notna() & b.notna()
    a, b = a.where(m), b.where(m)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return r.where(m.sum(axis=1) >= 3).replace([np.inf, -np.inf], np.nan)


def evaluate_panel(df: pd.DataFrame, signal: str, asset_col: str, time_col: str = "time", *,
                   price_col: str | None = "close", ret_col: str | None = None, horizons=(1, 3, 6, 12),
                   latency: int = 0, kernel: str = "uniform", grid: pd.DatetimeIndex | None = None) -> dict:
    """Cross-sectional IC per date (rank and Pearson), then the mean with a HAC t-stat (h-1 lags).

    The panel is laid out as dates x assets first, so "h bars ahead" is h rows of the date axis for
    every asset: a missing (asset, date) row is a NaN, never a return that silently spans two bars.
    The date axis is `grid` if given (a regular 24/7 grid), else every date in the file."""
    t = pd.to_datetime(df[time_col], utc=True)
    wide = lambda col: df.assign(**{time_col: t}).pivot(index=time_col, columns=asset_col, values=col)  # noqa: E731
    S = wide(signal).astype(float)
    dates = grid if grid is not None else S.index.sort_values()
    S = S.reindex(dates)
    if ret_col:
        R1 = wide(ret_col).astype(float).reindex(dates)
        lr = np.log1p(R1)
        fwd = lambda h: np.expm1(lr.rolling(h).sum().shift(-(latency + h)))  # noqa: E731
    else:
        P = wide(price_col).astype(float).reindex(dates)
        R1 = P / P.shift(1) - 1.0
        fwd = lambda h: P.shift(-(latency + h)) / P.shift(-latency) - 1.0  # noqa: E731
    out = dict(signal=signal, panel=True, assets=int(S.shape[1]), dates_in_axis=int(len(dates)),
               latency_bars=latency, kernel=kernel)
    c = _row_corr(S, R1, rank=True).dropna()
    out["contemporaneous"] = dict(rank_ic=float(c.mean()), t=_mean_t(c.to_numpy(), 0, kernel), dates=len(c))
    rows = []
    for h in horizons:
        F = fwd(h)
        ics = _row_corr(S, F, rank=True).dropna()
        pic = _row_corr(S, F, rank=False).dropna()
        sd_ics = float(ics.std()) if len(ics) > 1 else 0.0
        rows.append(dict(h=h, rank_ic=float(ics.mean()), t_hac=_mean_t(ics.to_numpy(), h - 1, kernel),
                         t_naive=_mean_t(ics.to_numpy(), 0, kernel),
                         ic_ir=float(ics.mean() / sd_ics) if sd_ics > 0 else float("nan"),
                         ic=float(pic.mean()), t_ic_hac=_mean_t(pic.to_numpy(), h - 1, kernel),
                         dates=len(ics)))
    out["predictive"] = rows
    out["horizons_tried"] = len(horizons)
    out["bonferroni_t"] = bonferroni_t(len(horizons))
    return out


def _mean_t(v: np.ndarray, lags: int, kernel: str) -> float:
    v = np.asarray(v, float)
    if len(v) < 10:  # as slope_t: too few dates for a t-stat
        return float("nan")
    d = v - v.mean()
    lrv = long_run_var(d, lags, kernel)
    if lrv <= 0:
        lrv = long_run_var(d, lags, "bartlett")
    return float(v.mean() / math.sqrt(lrv / len(v))) if lrv > 0 else float("nan")


# ----------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def markdown(res: dict, interval: str, prov: str) -> str:
    cal = {"24/7": f"24/7 (a missing bar is a gap: {res.get('missing_bars', 0)} left empty)",
           "equity": "equity (the file's dates are the bars; nights and weekends are not gaps)"}
    out = [f"# Signal evaluation: `{res['signal']}`", "", f"Data: {prov}. Bars left-labelled; "
           f"forward returns start at the bar's close + {res.get('latency_bars', 0)} bar(s)."
           + (f" Calendar: {cal[res['calendar']]}." if res.get("calendar") in cal else ""), ""]
    c = res["contemporaneous"]
    if res.get("panel"):
        out += [f"Cross-sectional IC per date over {res['assets']} assets, then its mean over dates; "
                f"t-stats on the series of daily ICs ({res['kernel']} kernel, h-1 lags).", "",
                f"**Contemporaneous (same bar, NOT a prediction):** rank IC {_f(c['rank_ic'])}, "
                f"t {_f(c['t'], 1)}", "",
                "| h (bars) | rank IC | t (HAC) | t (naive) | IC IR | Pearson IC | t (HAC) | dates |",
                "|---|---|---|---|---|---|---|---|"]
        for r in res["predictive"]:
            out.append(f"| {r['h']} | {_f(r['rank_ic'], 4)} | {_f(r['t_hac'], 2)} | {_f(r['t_naive'], 2)} | "
                       f"{_f(r['ic_ir'], 3)} | {_f(r['ic'], 4)} | {_f(r['t_ic_hac'], 2)} | {r['dates']} |")
        return "\n".join(out + ["", _tried(res)])
    out += [f"**Contemporaneous (same bar, NOT a prediction):** IC {_f(c['ic'])}, rank IC "
            f"{_f(c['rank_ic'])}, t {_f(c['t'], 1)}, n {c['n']}", "",
            f"**Predictive** (HAC: {res['kernel']} kernel, h-1 lags)", "",
            "| h (bars) | IC [95% CI] | rank IC | t (HAC) | t (naive OLS, do not use) | naive / HAC | "
            "t (non-overlapping) |", "|---|---|---|---|---|---|---|"]
    for r in res["predictive"]:
        out.append(f"| {r['h']} | {_f(r['ic'], 4)} [{_f(r['ci_low'], 4)}, {_f(r['ci_high'], 4)}] | "
                   f"{_f(r['rank_ic'], 4)} | {_f(r['t_hac'], 2)} | {_f(r['t_naive'], 2)} | "
                   f"{_f(r['naive_over_hac'], 2)} | {_f(r['t_nonoverlap'], 2)} (n {r['n_nonoverlap']}) |")
    hl = res["half_life"]
    d1 = res["decay"][0]
    out += ["", f"**Decay:** IC vs the one-bar return k bars ahead: k=1 {_f(d1['ic'], 4)} (t {_f(d1['t'], 1)})"
            + "".join(f", k={d['k']} {_f(d['ic'], 4)}" for d in res["decay"][1:6]) + ". "
            + (f"Half-life {_f(hl['half_life_bars'], 2)} bars ({_f(hl['half_life_bars'] * qsio.INTERVAL_SECONDS[interval] / 60, 1)} min)."
               + (f" Note: {hl['note']}." if hl["note"] else "")
               if math.isfinite(hl["half_life_bars"]) else hl["note"] + "."), ""]
    q = res["quantiles"]
    out += [f"**Quantiles** (h = {q['horizon']}, buckets from the trailing {q['window']} bars): "
            + ", ".join(f"Q{b['bucket']} {b['mean_fwd_bps']:+.2f} bp" for b in q["buckets"])
            + f"; top minus bottom {q['top_minus_bottom_bps']:+.2f} bp (t {_f(q['t_hac'], 2)})", ""]
    t = res["turnover"]
    out += [f"**Turnover:** signal autocorrelation {_f(t['signal_autocorr_1'])}, sign flips on "
            f"{t['sign_flip_rate']:.1%} of bars; sign(signal) held one bar earns "
            f"{t['sign_rule_gross_bps_per_bar']:+.3f} bp a bar gross, break-even "
            f"{_f(t['sign_rule_breakeven_bps_per_side'], 3)} bp per side.", "",
            f"**Stability:** IC at h = {res['predictive'][0]['h']}: first half {_f(res['halves'][0], 4)}, "
            f"second half {_f(res['halves'][1], 4)}.", "",
            _tried(res)]
    return "\n".join(out)


def bonferroni_t(k: int, alpha: float = 0.05) -> float:
    """|t| a two-sided test needs to keep a 5% family-wise error over k horizons (Bonferroni).
    Conservative: the horizons share bars, so their t-stats are positively correlated."""
    return float(stats.norm.ppf(1 - alpha / (2 * k)))


def _tried(res: dict) -> str:
    k = res["horizons_tried"]
    return (f"Horizons tried: {k}. Report all of them. Picking the best after looking is a selection: "
            f"over {k} horizons a 5% test needs |t| > {res['bonferroni_t']:.2f} (Bonferroni), and a "
            "signal or lag chosen too goes to overfitting-control.")


def _load_panel(path: str, time_col: str, asset_col: str) -> pd.DataFrame:
    """A panel repeats each time once per asset: sorted and unique per (asset, time), not overall."""
    try:
        df = qsio.load_table(path, time_col=time_col, keys=(asset_col,))
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    for col in (time_col, asset_col):
        if col not in df.columns:
            raise SystemExit(f"no column '{col}'; columns: {list(df.columns)[:20]}")
    return df


def _calendar(t: pd.Series, interval: str, calendar: str) -> str:
    """'24/7': bars sit on a regular grid and a missing bar is a gap. 'equity': the file's own dates
    are the trading calendar, so a night, weekend or holiday is not a gap and "h bars ahead" is h
    rows. 'auto' picks equity when the file spans two weeks or more without one Saturday or Sunday
    (UTC) bar. Calendar months (1mo) are not a fixed step, so they always count rows."""
    if interval == "1mo":
        return "equity"
    if calendar != "auto":
        return calendar
    tu = t.drop_duplicates()
    no_weekend = not (tu.dt.day_of_week >= 5).any()
    return "equity" if no_weekend and tu.max() - tu.min() >= pd.Timedelta(days=14) else "24/7"


def _regular_grid(t: pd.Series, time_col: str, interval: str) -> pd.DatetimeIndex:
    """The full 24/7 bar grid. Forward returns are counted in rows, so a missing bar would make
    "h bars ahead" span h+1 bars of time: on this grid a missing bar is a NaN row instead."""
    step = pd.Timedelta(seconds=qsio.INTERVAL_SECONDS[interval])
    off = (t - t.min()) % step
    if (off != pd.Timedelta(0)).any():
        raise SystemExit(f"'{time_col}' is not on a {interval} grid ({int((off != pd.Timedelta(0)).sum())} "
                         "stamps off it): check --interval, or resample the bars first")
    return pd.date_range(t.min(), t.max(), freq=step)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(p, default_dataset="flow")
    p.add_argument("--signal", required=True, action="append",
                   help="signal column (repeat for several); measured over the bar labelled `time`")
    p.add_argument("--interval", help="bar interval, e.g. 5m (inferred for --source aperiodic)")
    p.add_argument("--price-col", default="close", help="close price column (default close)")
    p.add_argument("--ret-col", help="instead of a price: the return OVER each bar (close t-1 to t)")
    p.add_argument("--horizons", default="1,3,6,12,24,48", help="forward horizons in bars")
    p.add_argument("--latency", type=int, default=0, help="bars between the signal and entry (default 0)")
    p.add_argument("--decay-lags", type=int, default=24, help="lags for the decay curve (default 24)")
    p.add_argument("--quantiles", type=int, default=5)
    p.add_argument("--bucket-window", type=int, default=2000, help="trailing bars for bucket edges")
    p.add_argument("--kernel", choices=["uniform", "bartlett"], default="uniform",
                   help="HAC kernel: uniform (Hansen-Hodrick, default) or bartlett (Newey-West)")
    p.add_argument("--calendar", choices=["auto", "24/7", "equity"], default="auto",
                   help="24/7: a missing bar is a gap (NaN). equity: the file's dates are the trading "
                        "calendar (nights and weekends are not gaps). auto (default): equity when the file "
                        "has no weekend bar over two weeks or more")
    p.add_argument("--asset-col", help="panel: asset column; gives cross-sectional IC per date")
    p.add_argument("--json", help="write results as JSON here")
    args = p.parse_args(argv)
    if args.asset_col and args.source == "file" and args.input:
        df, prov = _load_panel(args.input, args.time_col, args.asset_col), f"your file {args.input}"
    else:
        try:
            df, prov = qsio.load_from_args(args)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from None
    if args.source == "aperiodic":
        args.interval = args.interval or qsio.FREE_SAMPLES[args.sample]["interval"]
        if args.price_col not in df.columns:
            px = qsio.fetch_aperiodic("ohlcv", sample=args.sample)[["time", "close"]]
            df = df.merge(px, on="time", how="left")
            prov += " + ohlcv close"
    if not args.interval:
        raise SystemExit("pass --interval (e.g. 5m)")
    if args.interval not in qsio.INTERVAL_SECONDS:
        raise SystemExit(f"unknown --interval '{args.interval}'; one of {sorted(qsio.INTERVAL_SECONDS)}")
    try:
        hz = [int(h) for h in args.horizons.split(",")]
    except ValueError:
        raise SystemExit(f"--horizons must be whole numbers of bars, e.g. 1,3,12; got '{args.horizons}'")
    if not hz or min(hz) < 1 or args.latency < 0 or args.decay_lags < 1:
        raise SystemExit("--horizons and --decay-lags must be >= 1 bar and --latency >= 0")
    need = list(args.signal) + ([args.ret_col] if args.ret_col else [])
    if args.asset_col:
        need += [args.asset_col, args.time_col]
    for col in need:
        if col not in df.columns:
            raise SystemExit(f"no column '{col}'; columns: {list(df.columns)[:20]}")
    if not args.ret_col and args.price_col not in df.columns:
        raise SystemExit(f"no price column '{args.price_col}': pass --price-col NAME, or --ret-col NAME "
                         f"for the return over each bar; columns: {list(df.columns)[:20]}")
    grid, cal, missing = None, "rows", 0
    if args.time_col in df.columns:
        t = pd.to_datetime(df[args.time_col], utc=True)
        cal = _calendar(t, args.interval, args.calendar)
        if cal == "24/7":
            grid = _regular_grid(t, args.time_col, args.interval)
            missing = len(grid) - t.nunique()
            if missing:
                hint = (" If the market closes (nights, weekends, holidays), pass --calendar equity."
                        if missing > 0.05 * len(grid) else "")
                print(f"note: {missing} missing {args.interval} bars between {grid[0]} and {grid[-1]}; "
                      "left empty (NaN) so forward returns stay h bars of time (returns across a gap are "
                      f"dropped).{hint}", file=sys.stderr)
            if not args.asset_col and missing:
                df = df.set_index(t).reindex(grid).rename_axis(args.time_col) \
                    .drop(columns=args.time_col).reset_index()
        elif args.calendar == "auto":
            print(f"note: calendar equity ({'calendar months' if args.interval == '1mo' else 'no weekend bars'}): "
                  "the file's dates are the bars, so h bars ahead is h rows and a night or weekend is not a "
                  "gap. Pass --calendar 24/7 to treat every missing bar as a gap", file=sys.stderr)
    results = []
    for sig in args.signal:
        if args.asset_col:
            res = evaluate_panel(df, sig, args.asset_col, args.time_col, price_col=args.price_col,
                                 ret_col=args.ret_col, horizons=hz, latency=args.latency,
                                 kernel=args.kernel, grid=grid)
        else:
            res = evaluate(df, sig, price_col=args.price_col, ret_col=args.ret_col, horizons=hz,
                           latency=args.latency, decay_lags=args.decay_lags, quantiles=args.quantiles,
                           bucket_window=args.bucket_window, kernel=args.kernel)
        res.update(calendar=cal, missing_bars=int(missing))
        results.append(res)
        print(markdown(res, args.interval, prov))
        print()
    if args.json:
        def _clean(v):
            if isinstance(v, float):
                return None if (math.isnan(v) or math.isinf(v)) else v
            if isinstance(v, dict):
                return {k: _clean(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_clean(val) for val in v]
            return v
        Path(args.json).write_text(json.dumps(_clean(results), indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
