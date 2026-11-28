#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Half-life of mean reversion with the small-sample bias corrected, an interval, and units.

An AR(1) fitted by OLS is biased towards faster reversion: at phi 0.95 and 250 bars the median
half-life comes out about a fifth too short. This script fits the AR(1) (= exactly discretized OU),
corrects phi with Kendall's (1954) approximation, and gives a parametric-bootstrap interval.

    python3 half_life.py --input spread.parquet --col spread --bar-interval 1h
    python3 half_life.py --input prices.parquet --a ETH --b BTC --beta 0.82   # spread = log a - beta log b
    python3 half_life.py --source aperiodic --sample btc-5m --dataset derivative_price \
        --a last_price --b index_price --beta 1                                # positive control

Estimate on the formation window only (--formation-end). A half-life means something only for a
spread that passed a cointegration test (coint_test.py). Offline except --source aperiodic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsio  # noqa: E402


def ar1(z: np.ndarray) -> dict:
    """OLS of z_t on (1, z_{t-1}). Returns phi, intercept, residual sd, n (regression length)."""
    y, x = z[1:], z[:-1]
    xc, yc = x - x.mean(), y - y.mean()
    phi = float(xc @ yc / (xc @ xc))
    resid = yc - phi * xc
    return {"c": float(y.mean() - phi * x.mean()), "phi": phi,
            "sd": float(np.sqrt(resid @ resid / (len(y) - 2))), "n": int(len(y))}


def half_life(phi: float) -> float:
    """Bars for a deviation to halve; inf when there is no mean reversion (phi >= 1 or <= 0)."""
    return -math.log(2) / math.log(phi) if 0 < phi < 1 else math.inf


def kendall(phi_hat: float, n: int) -> float:
    """Kendall (1954): E[phi_hat] ~ phi - (1 + 3 phi) / n with an estimated mean.
    Plug-in correction: phi_c = phi_hat + (1 + 3 phi_hat) / n."""
    return phi_hat + (1 + 3 * phi_hat) / n


def bootstrap_interval(phi_c: float, sd: float, n: int, reps: int = 1000, seed: int = 0,
                       level: float = 0.9) -> tuple[float, float]:
    """Parametric bootstrap: simulate AR(1) at the corrected phi, re-estimate and re-correct,
    and take percentiles of the corrected half-life."""
    rng = np.random.default_rng(seed)
    phi_sim = min(phi_c, 0.9999)
    hls = np.empty(reps)
    for i in range(reps):
        e = rng.normal(0, sd, n + 1)
        z = np.empty(n + 1)
        z[0] = e[0] / math.sqrt(max(1 - phi_sim ** 2, 1e-8))
        # z_t = phi z_{t-1} + e_t, as a C loop: a Python loop took minutes on a year of 1m bars
        z[1:] = lfilter([1.0], [1.0, -phi_sim], e[1:], zi=[phi_sim * z[0]])[0]
        hls[i] = half_life(kendall(ar1(z)["phi"], n))
    # Replications with no mean reversion have an infinite half-life; percentiles must keep them
    # (interpolating between two infinities gives NaN), so stand them in with a huge finite value.
    big = 1e300
    lo, hi = np.percentile(np.minimum(hls, big), [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return (math.inf if lo >= big else float(lo)), (math.inf if hi >= big else float(hi))


def fmt_time(bars: float, bar: pd.Timedelta | None) -> str:
    if not math.isfinite(bars):
        return "infinite (no mean reversion)"
    if bar is None:
        return f"{bars:.1f} bars"
    t = bars * bar.total_seconds()
    unit, div = (("minutes", 60) if t < 7200 else ("hours", 3600) if t < 3 * 86400 else ("days", 86400))
    return f"{bars:.1f} bars = {t / div:.1f} {unit}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap)
    ap.add_argument("--col", help="a spread column to fit directly")
    ap.add_argument("--a", help="leg A price column (spread = log a - beta log b)")
    ap.add_argument("--b", help="leg B price column")
    ap.add_argument("--beta", type=float, default=None,
                    help="hedge ratio on log prices (default: OLS on the formation window)")
    ap.add_argument("--no-log", action="store_true", help="spread on price levels, not logs")
    ap.add_argument("--bar-interval", default=None, help="bar length (e.g. 5m, 1h, 1d); default inferred")
    ap.add_argument("--formation-end", default=None, help="fit on bars before this time only (UTC)")
    ap.add_argument("--reps", type=int, default=1000, help="bootstrap replications (0 to skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    df, prov = qsio.load_from_args(args)
    tc = args.time_col
    need = [c for c in ([args.col] if args.col else [args.a, args.b]) if c]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"columns {missing} not found; columns are {list(df.columns)}")
    if args.formation_end:
        if tc not in df.columns:
            raise SystemExit(f"--formation-end needs the time column '{tc}' (or pass --time-col)")
        try:
            end = pd.Timestamp(args.formation_end)
        except ValueError:
            raise SystemExit(f"--formation-end {args.formation_end!r} is not a time; use e.g. 2026-09-01") from None
        df = df[df[tc] < (end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC"))]
    if len(df) < 20:
        raise SystemExit(f"{len(df)} bars (after --formation-end): too few for an AR(1) half-life; "
                         "add history")
    bar = None
    if args.bar_interval:
        bar = qsio.interval_timedelta(args.bar_interval)
    elif tc in df.columns:
        bar = pd.Timedelta(df[tc].diff().median())
    if args.col:
        z = df[args.col].astype(float).values
        what = f"column {args.col}"
    elif args.a and args.b:
        a, b = df[args.a].astype(float).values, df[args.b].astype(float).values
        if not args.no_log:
            if (a <= 0).any() or (b <= 0).any():
                raise SystemExit("non-positive prices: cannot take logs (use --no-log for spreads/rates)")
            a, b = np.log(a), np.log(b)
        beta = args.beta
        if beta is None:
            beta = float(np.polyfit(b, a, 1)[0])
        z = a - beta * b
        lg = "" if args.no_log else "log "
        what = f"{lg}{args.a} - {beta:.4f} x {lg}{args.b}"
    else:
        raise SystemExit("pass --col SPREAD, or --a and --b (and optionally --beta)")
    if np.isnan(z).any():
        raise SystemExit("the spread has missing values: align the legs on common bars first")
    if np.ptp(z) == 0:
        raise SystemExit("the spread is constant: there is no reversion to measure; check the data")
    f = ar1(z)
    n = f["n"]
    phi_c = kendall(f["phi"], n)
    hl_naive, hl_c = half_life(f["phi"]), half_life(phi_c)
    res = {"provenance": prov, "spread": what, "n": n, "phi_ols": f["phi"], "phi_corrected": phi_c,
           "half_life_bars_ols": hl_naive, "half_life_bars_corrected": hl_c,
           "bar_seconds": bar.total_seconds() if bar is not None else None}
    if 0 < phi_c < 1:
        kappa = -math.log(phi_c)
        res["ou_kappa_per_bar"] = kappa
        res["ou_mean"] = f["c"] / (1 - f["phi"])
        res["ou_sigma_per_sqrt_bar"] = f["sd"] * math.sqrt(2 * kappa / (1 - phi_c ** 2))
    if args.reps and 0 < phi_c < 1:
        res["interval_90_bars"] = bootstrap_interval(phi_c, f["sd"], n, args.reps, args.seed)

    print(f"## Half-life of {what}\n\n- Data: {prov}; {n} transitions.")
    print(f"- AR(1) by OLS: phi = {f['phi']:.4f} -> half-life {fmt_time(hl_naive, bar)} (biased short).")
    print(f"- Kendall-corrected: phi = {phi_c:.4f} -> **half-life {fmt_time(hl_c, bar)}**.")
    if "interval_90_bars" in res:
        lo, hi = res["interval_90_bars"]
        print(f"- 90% parametric-bootstrap interval: {fmt_time(lo, bar)} to {fmt_time(hi, bar)}.")
    if not 0 < phi_c < 1:
        print("- No mean reversion after correction: do not report a half-life.")
    elif hl_c < 1:
        print("- Under one bar: the spread reverts within a bar, so these bars cannot measure the "
              "half-life; the time above extrapolates the AR(1) inside the bar. Use finer bars.")
    if n < 20 * max(hl_c, 1) and math.isfinite(hl_c):
        print(f"- The sample spans about {n / max(hl_c, 1e-9):.0f} half-lives; under 20 the estimate is noisy.")
    print("- Valid only if the spread is cointegrated (coint_test.py) and the fit used no bars you "
          "later trade on.")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
