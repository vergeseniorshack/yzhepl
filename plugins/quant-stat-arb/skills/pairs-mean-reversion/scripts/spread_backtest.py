#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
"""Pair-spread backtest without look-ahead: a trailing hedge ratio, a trailing z-score, fills on the
bar AFTER the signal, fees on both legs, and optional funding on perp legs.

    python3 spread_backtest.py --input prices.parquet --a ETH --b BTC --window 500 \
        --entry 2 --exit 0.5 --fee-bps 5 --oos-start 2026-09-01

At each bar t, OLS of log a on log b over the trailing --window bars ending at t (data known at
t's close) gives alpha_t, beta_t and the residual sd; z_t = (log a_t - alpha_t - beta_t log b_t) / sd_t.
Enter when |z| > entry, exit when z crosses back inside +-exit. A decision at t's close is filled at
the close of bar t + --delay (default 1), so the position first earns bar t + delay + 1. Weights are
gross 1: a = pos / (1 + |beta|), b = -pos x beta / (1 + |beta|), frozen at entry. Fees are charged on
the traded notional of BOTH legs. Funding: --fund-a/--fund-b name columns with the settled rate paid
at the end of that bar (0 elsewhere); a long pays a positive rate.

--hedge full-sample fits alpha, beta and sd on ALL bars: that is look-ahead, offered only to show
how much it flatters a backtest. Offline except --source aperiodic; never places orders.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsio  # noqa: E402


def trailing_fit(la: pd.Series, lb: pd.Series, window: int, expanding: bool = False):
    """alpha_t, beta_t, sd_t from bars up to and including t (rolling or expanding OLS)."""
    roll = (lambda s: s.expanding(window)) if expanding else (lambda s: s.rolling(window))
    ma, mb = roll(la).mean(), roll(lb).mean()
    vb = roll(lb).var(ddof=0)
    cab = roll(la).cov(lb, ddof=0)
    va = roll(la).var(ddof=0)
    vd = roll(la - lb).var(ddof=0)
    beta = cab / vb
    alpha = ma - beta * mb
    # Exact identity: Var(la - beta*lb) = Var(la - lb) - (beta - 1)^2 * Var(lb), avoiding
    # catastrophic cancellation when beta ~ 1 and R^2 ~ 1.
    res_var = np.where(np.abs(beta - 1.0) < np.abs(beta),
                       vd - (beta - 1.0) ** 2 * vb,
                       va - beta ** 2 * vb)
    sd = pd.Series(np.sqrt(np.maximum(res_var, 0.0)), index=la.index)
    return alpha, beta, sd


def full_sample_fit(la: pd.Series, lb: pd.Series):
    """LOOK-AHEAD: one fit on every bar. For comparison only."""
    beta = float(np.cov(la, lb, ddof=0)[0, 1] / np.var(lb))
    alpha = float(la.mean() - beta * lb.mean())
    sd = float(np.std(la - alpha - beta * lb))
    idx = la.index
    return (pd.Series(alpha, idx), pd.Series(beta, idx), pd.Series(sd, idx))


def positions(z: np.ndarray, entry: float, exit_: float) -> np.ndarray:
    """Spread position decided at each bar's close: +1 long spread (long a, short b), -1 short."""
    pos = np.zeros(len(z))
    p = 0.0
    for t, zt in enumerate(z):
        if np.isnan(zt):
            p = 0.0
        elif p == 0:
            p = -1.0 if zt > entry else 1.0 if zt < -entry else 0.0
        elif p > 0 and zt >= -exit_:
            p = 0.0
        elif p < 0 and zt <= exit_:
            p = 0.0
        pos[t] = p
    return pos


def backtest(a: pd.Series, b: pd.Series, window: int = 500, entry: float = 2.0, exit_: float = 0.5,
             fee_bps: float = 0.0, delay: int = 1, hedge: str = "trailing", expanding: bool = False,
             fund_a: pd.Series | None = None, fund_b: pd.Series | None = None) -> pd.DataFrame:
    """Bar-by-bar P&L of the spread strategy. Returns a frame with z, decided weights, held
    weights, gross and net returns. delay >= 1: a decision at t's close fills at t + delay."""
    if delay < 1:
        raise ValueError("delay must be >= 1: delay 0 fills at the close that produced the signal")
    la, lb = np.log(a.astype(float)), np.log(b.astype(float))
    alpha, beta, sd = (full_sample_fit(la, lb) if hedge == "full-sample"
                       else trailing_fit(la, lb, window, expanding))
    z = ((la - alpha - beta * lb) / sd.replace(0, np.nan)).values
    pos = positions(z, entry, exit_)
    beta_v = beta.values
    wa = np.zeros(len(z))
    wb = np.zeros(len(z))
    for t in range(len(z)):          # freeze the weights at entry; flat when pos == 0
        if pos[t] == 0:
            continue
        if t > 0 and pos[t] == pos[t - 1]:
            wa[t], wb[t] = wa[t - 1], wb[t - 1]
        else:
            g = 1 + abs(beta_v[t])
            wa[t], wb[t] = pos[t] / g, -pos[t] * beta_v[t] / g
    out = pd.DataFrame({"z": z, "pos": pos, "w_a": wa, "w_b": wb}, index=a.index)
    # held after the fill at close t+delay; earns the following bar's return
    out["h_a"] = out["w_a"].shift(delay).fillna(0.0)
    out["h_b"] = out["w_b"].shift(delay).fillna(0.0)
    ra, rb = a.astype(float).pct_change().fillna(0.0), b.astype(float).pct_change().fillna(0.0)
    out["gross"] = out["h_a"].shift(1).fillna(0) * ra + out["h_b"].shift(1).fillna(0) * rb
    traded = out["h_a"].diff().abs().fillna(out["h_a"].abs()) + out["h_b"].diff().abs().fillna(out["h_b"].abs())
    out["cost"] = fee_bps / 1e4 * traded
    out["funding"] = 0.0
    if fund_a is not None:
        out["funding"] -= out["h_a"].shift(1).fillna(0) * fund_a.fillna(0).values
    if fund_b is not None:
        out["funding"] -= out["h_b"].shift(1).fillna(0) * fund_b.fillna(0).values
    out["net"] = out["gross"] - out["cost"] + out["funding"]
    return out


def stats(r: pd.Series, ppy: float) -> dict:
    eq = (1 + r).cumprod()
    sd = r.std()
    return {"bars": int(len(r)), "total_return": float(eq.iloc[-1] - 1) if len(r) else 0.0,
            "sharpe_annual": float(r.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0,
            "max_drawdown": float((eq / eq.cummax() - 1).min()) if len(r) else 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap)
    ap.add_argument("--a", required=True, help="leg A price column (bought when the spread is low)")
    ap.add_argument("--b", required=True, help="leg B price column")
    ap.add_argument("--window", type=int, default=500, help="trailing bars for hedge ratio and z-score")
    ap.add_argument("--expanding", action="store_true", help="expanding window (min --window bars)")
    ap.add_argument("--entry", type=float, default=2.0)
    ap.add_argument("--exit", type=float, default=0.5)
    ap.add_argument("--fee-bps", type=float, default=5.0, help="per leg, per unit of traded notional")
    ap.add_argument("--delay", type=int, default=1, help="bars from decision to fill (>= 1)")
    ap.add_argument("--fund-a", default=None, help="column: settled funding rate of leg A at that bar")
    ap.add_argument("--fund-b", default=None, help="column: settled funding rate of leg B at that bar")
    ap.add_argument("--hedge", choices=["trailing", "full-sample"], default="trailing")
    ap.add_argument("--interval", choices=sorted(qsio.INTERVAL_SECONDS), default=None,
                    help="bar interval for annualising (default: inferred from the time column)")
    ap.add_argument("--calendar", choices=["24/7", "equity"], default="24/7",
                    help="annualisation calendar: 24/7 (crypto, perps; default) or equity sessions")
    ap.add_argument("--oos-start", default=None, help="report bars from this time separately (UTC)")
    ap.add_argument("--out", default=None, help="write the bar-by-bar frame (CSV)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    df, prov = qsio.load_from_args(args)
    tc = args.time_col
    for c in [args.a, args.b] + [c for c in (args.fund_a, args.fund_b) if c]:
        if c not in df.columns:
            raise SystemExit(f"column '{c}' not found; columns are {list(df.columns)}")
    if df[[args.a, args.b]].isna().any().any():
        raise SystemExit("missing prices: align both legs on common bars first (no forward-fill)")
    if (df[[args.a, args.b]] <= 0).any().any():
        raise SystemExit("non-positive prices: the spread is on log prices; check the columns")
    if args.hedge == "trailing" and not 3 <= args.window < len(df):
        raise SystemExit(f"--window {args.window} with {len(df)} bars: it must be at least 3 and leave "
                         "bars to trade after the warm-up")
    if tc not in df.columns and (args.interval is None or args.oos_start):
        raise SystemExit(f"no time column '{tc}': pass --time-col, or --interval (and no --oos-start)")
    idx = pd.DatetimeIndex(df[tc]) if tc in df.columns else df.index
    a, b = pd.Series(df[args.a].values, idx), pd.Series(df[args.b].values, idx)
    fa = pd.Series(df[args.fund_a].values, idx) if args.fund_a else None
    fb = pd.Series(df[args.fund_b].values, idx) if args.fund_b else None
    res = backtest(a, b, args.window, args.entry, args.exit, args.fee_bps, args.delay, args.hedge,
                   args.expanding, fa, fb)
    if args.interval:
        ppy = qsio.periods_per_year(args.interval, args.calendar)
    else:
        ppy = qsio.periods_per_year(pd.Series(idx).diff().median().total_seconds(), args.calendar)
    warm = res.iloc[args.window:] if args.hedge == "trailing" else res
    parts = {"all": warm}
    if args.oos_start:
        try:
            cut = pd.Timestamp(args.oos_start)
        except ValueError:
            raise SystemExit(f"--oos-start {args.oos_start!r} is not a time; use e.g. 2026-09-01") from None
        cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
        parts = {"in-sample": warm[warm.index < cut], "out-of-sample": warm[warm.index >= cut]}
    entries = int(((res["pos"] != 0) & (res["pos"].shift(1).fillna(0) != res["pos"])).sum())
    print(f"## Spread backtest: {args.a} vs {args.b}\n\n- Data: {prov}; {len(res)} bars; "
          f"{ppy:,.0f} bars a year ({args.calendar}).")
    if args.hedge == "full-sample":
        print("- **LOOK-AHEAD: hedge ratio and z-score fitted on every bar. For comparison only.**")
    else:
        print(f"- Hedge ratio and z-score from the trailing {args.window} bars"
              f"{' (expanding)' if args.expanding else ''}; first {args.window} bars are warm-up.")
    print(f"- Entry |z| > {args.entry}, exit inside +-{args.exit}; fill {args.delay} bar(s) after the "
          f"decision; fees {args.fee_bps:g} bp per leg on traded notional; {entries} entries.\n")
    print("| part | bars | net return | Sharpe (annual) | max DD | gross | fees | funding |")
    print("|---|---|---|---|---|---|---|---|")
    out = {"provenance": prov, "hedge": args.hedge, "entries": entries, "periods_per_year": ppy}
    for name, p in parts.items():
        s = stats(p["net"], ppy)
        print(f"| {name} | {s['bars']} | {s['total_return']:.2%} | {s['sharpe_annual']:.2f} | "
              f"{s['max_drawdown']:.2%} | {p['gross'].sum():.2%} | {-p['cost'].sum():.2%} | "
              f"{p['funding'].sum():.2%} |")
        out[name] = s | {"gross_sum": float(p["gross"].sum()), "fees_sum": float(p["cost"].sum()),
                         "funding_sum": float(p["funding"].sum())}
    print("\nEntry, exit and window chosen on this same data are a selection: pass the result to "
          "backtest-audit, and the number of variants tried to overfitting-control.")
    if args.out:
        res.to_csv(args.out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
