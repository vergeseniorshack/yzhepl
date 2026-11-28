#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Volatility targeting with past-only estimates.

  sigma_t   = sqrt(EWMA of r^2 over bars up to t-1)          (zero-mean, RiskMetrics style)
  w_t       = min(target_per_bar / sigma_t, max_leverage)     target_per_bar = target / sqrt(periods a year)
  d_t       = e_t-1 (1 + r_t-1) / (1 + e_t-1 r_t-1)           the exposure after bar t-1 moved it
  e_t       = w_t, or d_t when |w_t - d_t| < band x d_t        set at the close of bar t-1
  r_scaled  = e_t * r_t - cost * |e_t - d_t|

Bar t's return never enters its own weight. Turnover counts the trade back to target after the
price moved the exposure, not only the change in target: at 5m bars that drift is most of it.
--window N swaps the EWMA for a rolling standard deviation of the N returns up to t-1, for when
the user names that estimator. Periods a year come from the bar size on a 365-day calendar
(qsio.periods_per_year); --calendar equity for session-traded assets. The first position is
charged as a trade from flat.

Examples
  python3 vol_target.py --input bars.parquet --interval 1h --target 0.20
  python3 vol_target.py --input returns.csv --ret-col ret --interval 1d --target 0.15 --halflife 30d
  python3 vol_target.py --source aperiodic --sample btc-5m --target 0.20      # free sample, no key

Research only: prints a report, writes JSON with --json. Places no orders.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

import qsio


def parse_duration(text: str) -> pd.Timedelta:
    """'7d', '36h', '90min', '2w' -> Timedelta. pandas 3 deprecates the lower-case 'd' and 'w'
    units, so they are upper-cased before parsing."""
    norm = re.sub(r"(?<=[\d\s.])([dw])$", lambda m: m.group(1).upper(), str(text).strip())
    try:
        td = pd.Timedelta(norm)
    except ValueError:
        raise SystemExit(f"cannot read the duration '{text}': use e.g. 7d, 36h or 90min") from None
    if not td > pd.Timedelta(0):
        raise SystemExit(f"the duration '{text}' must be positive")
    return td


def halflife_bars(halflife: str, interval: str) -> float:
    return parse_duration(halflife) / qsio.interval_timedelta(interval)


def ewma_sigma(r: pd.Series, hl_bars: float, same_bar: bool = False) -> pd.Series:
    """Per-bar volatility from r^2 with an exponential half-life. same_bar=True includes r_t in
    sigma_t (look-ahead; only for showing what that mistake does)."""
    var = (r ** 2).ewm(halflife=hl_bars, adjust=True, min_periods=1).mean()
    return np.sqrt(var if same_bar else var.shift(1))


def rolling_sigma(r: pd.Series, window: int, same_bar: bool = False) -> pd.Series:
    """Per-bar volatility as the rolling standard deviation (ddof 1) of the last `window` returns,
    ending at t-1 (same_bar=True ends it at t: look-ahead, for comparison only)."""
    sd = r.rolling(window).std(ddof=1)
    return sd if same_bar else sd.shift(1)


def target_weights(r: pd.Series, target: float, ppy: float, hl_bars: float, cap: float,
                   warmup: int | None = None, same_bar: bool = False,
                   window: int | None = None) -> pd.Series:
    """Target weight for each bar from returns up to t-1 (NaN during the warm-up)."""
    sig = rolling_sigma(r, window, same_bar) if window else ewma_sigma(r, hl_bars, same_bar)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (target / np.sqrt(ppy)) / sig
    w = w.where(sig > 0, 0.0).where(sig.notna())  # halted/zero-vol window -> flat, never max leverage
    w = w.clip(upper=cap)
    warm = (window or int(np.ceil(hl_bars))) if warmup is None else warmup
    w.iloc[:warm] = np.nan
    return w


def hold(w: pd.Series, r: pd.Series, band: float = 0.0, cap: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exposure held over each bar, and the trade at the close before it. Between trades the
    exposure drifts with the price; a trade restores the target, and with a band only when the
    drifted exposure is more than `band` (relative) away from it (or above `cap`). Flat during the warm-up."""
    tgt = np.nan_to_num(w.to_numpy(dtype="float64"), nan=0.0)
    rv = r.to_numpy(dtype="float64")
    held, trade = np.empty(len(tgt)), np.empty(len(tgt))
    e = 0.0
    for i in range(len(tgt)):
        if i:
            g = 1 + e * rv[i - 1]
            d = e * (1 + rv[i - 1]) / g if g > 0 else 0.0      # g <= 0: the equity is gone
        else:
            d = 0.0
        over_cap = cap is not None and abs(d) > cap + 1e-12
        keep = band > 0 and not over_cap and d != 0 and tgt[i] != 0 and abs(tgt[i] - d) < band * abs(d)
        e = d if keep else tgt[i]
        held[i], trade[i] = e, abs(e - d)
    return held, trade


def run(r: pd.Series, target: float, ppy: float, hl_bars: float, cap: float, band: float,
        cost_bps: float, warmup: int | None = None, same_bar: bool = False,
        window: int | None = None) -> dict:
    w = target_weights(r, target, ppy, hl_bars, cap, warmup, same_bar, window)
    e, tr = hold(w, r, band, cap=cap)    # flat during the warm-up, so the first position is a trade
    held, turn = pd.Series(e, index=r.index), pd.Series(tr, index=r.index)
    scaled = (held * r - turn * cost_bps / 1e4)[w.notna()]
    rr = r.loc[scaled.index]
    ww = held.loc[scaled.index]
    ann_vol = float(scaled.std(ddof=1) * np.sqrt(ppy))
    mu = float(scaled.mean() * ppy)
    return {
        "bars": int(len(scaled)),
        "realised_vol": ann_vol, "target": target, "ratio": ann_vol / target,
        "underlying_vol": float(rr.std(ddof=1) * np.sqrt(ppy)),
        "ann_return": mu, "sharpe": mu / ann_vol if ann_vol else float("nan"),
        "mean_leverage": float(ww.mean()), "max_leverage": float(ww.max()),
        "share_at_cap": float((ww >= cap - 1e-12).mean()),
        "turnover_per_year": float(turn.loc[scaled.index].sum() / len(scaled) * ppy),
        "cost_drag_per_year": float(turn.loc[scaled.index].sum() * cost_bps / 1e4 / len(scaled) * ppy),
        "worst_bar_scaled": float(scaled.min()),
        "worst_bar_underlying_at_cap": float(rr.min() * cap),
        "weights": w,
        "held": held,
        "scaled": scaled,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap, default_dataset="ohlcv")
    ap.add_argument("--interval", choices=sorted(qsio.INTERVAL_SECONDS), default=None,
                    help="bar size (default: the sample's)")
    ap.add_argument("--calendar", choices=["24/7", "equity"], default="24/7")
    ap.add_argument("--price-col", default="close")
    ap.add_argument("--ret-col", default=None, help="use this column of simple returns instead of prices")
    ap.add_argument("--target", type=float, required=True, help="annualised volatility target, decimal (0.20)")
    ap.add_argument("--halflife", default="7d", help="EWMA half-life as a duration (default 7d)")
    ap.add_argument("--window", type=int, default=None,
                    help="use a rolling standard deviation of this many bars instead of the EWMA "
                         "(only when the user specifies one; still ends at t-1)")
    ap.add_argument("--max-leverage", type=float, default=2.0, help="cap on the weight (default 2)")
    ap.add_argument("--band", type=float, default=0.0,
                    help="trade only when the drifted exposure is more than this relative distance "
                         "from target (0.1 = 10%%)")
    ap.add_argument("--cost-bps", type=float, default=0.0, help="cost per unit of turnover, bps")
    ap.add_argument("--show-lookahead", action="store_true",
                    help="also print what a same-bar estimator (look-ahead) would have reported")
    ap.add_argument("--out", default=None, help="write targeted return series (time, ret, weight) as CSV here")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    df, prov = qsio.load_from_args(args, dataset="ohlcv")
    interval = args.interval or (qsio.FREE_SAMPLES[args.sample]["interval"] if args.source == "aperiodic" else None)
    if interval is None:
        raise SystemExit("pass --interval (e.g. 1h): needed to annualise")
    if args.window is not None and args.window < 2:
        raise SystemExit("--window must be at least 2 bars")
    if args.time_col not in df.columns:
        raise SystemExit(f"no time column '{args.time_col}'; pass --time-col. Columns are {list(df.columns)}")
    step = df[args.time_col].diff().median()
    if pd.notna(step) and interval not in ("1w", "1mo") and \
            abs(step / qsio.interval_timedelta(interval) - 1) > 0.01:
        raise SystemExit(f"--interval {interval}, but the bars are {step} apart: annualising with the "
                         "wrong bar size scales the target by sqrt of the ratio; pass the bar size")
    if args.ret_col:
        if args.ret_col not in df.columns:
            raise SystemExit(f"no '{args.ret_col}' column; columns are {list(df.columns)}")
        r = df.set_index(args.time_col)[args.ret_col].astype("float64")
    else:
        if args.price_col not in df.columns:
            raise SystemExit(f"no '{args.price_col}' column; pass --price-col or --ret-col")
        r = df.set_index(args.time_col)[args.price_col].astype("float64").pct_change(fill_method=None).iloc[1:]
    if r.isna().any():
        raise SystemExit(f"{int(r.isna().sum())} missing returns: fill gaps deliberately (or drop) first")
    ppy = qsio.periods_per_year(interval, args.calendar)
    hl = halflife_bars(args.halflife, interval)
    if not (args.target > 0 and args.max_leverage > 0):
        raise SystemExit("--target and --max-leverage must be positive")
    res = run(r, args.target, ppy, hl, args.max_leverage, args.band, args.cost_bps, window=args.window)
    if res["bars"] < 2:
        raise SystemExit(f"{len(r)} returns leave {res['bars']} after the warm-up: add history or "
                         "shorten --halflife / --window")
    est = (f"rolling standard deviation of the last {args.window} returns" if args.window else
           f"EWMA of squared returns, half-life {args.halflife} ({hl:,.0f} bars)")
    warm = f"{args.window} bars" if args.window else "one half-life"
    lines = [f"# Volatility targeting ({interval} bars, target {args.target:.1%})", "",
             f"Data: {prov}. {len(r)} returns; {res['bars']} after a warm-up of {warm}.",
             f"Estimator: {est}, from bars up to t-1 only. Annualised with {ppy:,.0f} periods a "
             f"year ({args.calendar}).", "",
             "| | value |", "|---|---|",
             f"| realised vol of the targeted series | {res['realised_vol']:.2%} ({res['ratio']:.2f}x target) |",
             f"| realised vol of the underlying | {res['underlying_vol']:.2%} |",
             f"| Sharpe (annualised, rf 0) | {res['sharpe']:.2f} |" if np.isfinite(res["sharpe"]) else "| Sharpe (annualised, rf 0) | n/a |",
             f"| mean / max leverage | {res['mean_leverage']:.2f} / {res['max_leverage']:.2f} (cap {args.max_leverage:g}) |",
             f"| share of bars at the cap | {res['share_at_cap']:.1%} |",
             f"| turnover a year | {res['turnover_per_year']:.1f}x |",
             f"| cost drag a year | {res['cost_drag_per_year']:.2%} at {args.cost_bps:g} bps |",
             f"| worst bar, targeted | {res['worst_bar_scaled']:.2%} |",
             f"| worst underlying bar x cap | {res['worst_bar_underlying_at_cap']:.2%} |"]
    if res["worst_bar_underlying_at_cap"] < -0.5:
        lines.append("\nWARNING: held at the cap, the worst bar in the sample would have lost more than half "
                     "of the equity. A perp at that leverage is liquidated before that: check the "
                     "liquidation price and lower the cap.")
    if args.show_lookahead:
        la = run(r, args.target, ppy, hl, args.max_leverage, args.band, args.cost_bps, same_bar=True,
                 window=args.window)
        lines += ["", f"Look-ahead (sigma_t includes r_t; never use): realised vol {la['realised_vol']:.2%}, "
                  f"Sharpe {la['sharpe']:.2f}, worst bar {la['worst_bar_scaled']:.2%}; past-only: Sharpe "
                  f"{res['sharpe']:.2f}, worst bar {res['worst_bar_scaled']:.2%}."]
        res["lookahead"] = {k: v for k, v in la.items() if k not in ("weights", "held", "scaled")}
    if args.out:
        pd.DataFrame({"ret": res["scaled"], "weight": res["held"].loc[res["scaled"].index]}).rename_axis(
            "time").reset_index().to_csv(args.out, index=False)
        lines.append(f"\nWrote targeted returns to {args.out}.")
    lines.append("\nHand the targeted return series to performance-metrics for Sharpe and drawdowns.")
    print("\n".join(lines))
    if args.json:
        out = {k: v for k, v in res.items() if k not in ("weights", "held", "scaled")}
        est_meta = {"window": args.window} if args.window else {"halflife": args.halflife}
        out.update({"data": prov, "interval": interval, "periods_per_year": ppy, **est_meta})
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
