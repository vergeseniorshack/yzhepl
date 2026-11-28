#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Rebuild the funding rates that were actually SETTLED from a bar series of running estimates.

A perp venue publishes a running estimate of the next funding rate; only the value at the
settlement instant is paid. With left-labelled bars (time = bar open), that value is in the bar
that ENDS at the settlement (labelled settle - bar), not the bar labelled at the settlement,
which already holds the estimate for the next period.

    python3 settled_funding.py --input funding_5m.parquet --venue binance
    python3 settled_funding.py --input funding_5m.parquet --venue-history BTCUSDT-fundingRate-2025-05.zip
    python3 settled_funding.py --source aperiodic --sample btc-5m --venue binance --out settled.csv

Input columns: `time` (bar open, UTC), `funding_rate` (decimal, the venue's running estimate);
optional `funding_rate_update_frequency` (updates per second in the bar; 0 = no update) or any
column named with --updates-col. Output: one row per settlement with `settle_ts`, `rate`,
`interval_h`, `rate_per_hour`, `apr_simple`, `status` (ok | no_update | missing).

Settlement times and intervals come from --venue-history (best: the venue's own settled history,
which also validates the rebuild) or a fixed schedule (--interval-h, default from --venue).
Offline; never places orders.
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

DEFAULT_INTERVAL_H = {"binance": 8, "okx": 8, "hyperliquid": 1}
HOURS_PER_YEAR = 8760.0
TIME_NAMES = ["settle_ts", "fundingTime", "funding_time", "calc_time", "time", "ts", "ts_event"]
# realizedRate (OKX: the rate actually charged) before fundingRate (OKX: the forecast; Binance and
# Hyperliquid: the settled rate, and they have no realizedRate column).
RATE_NAMES = ["rate", "realizedRate", "fundingRate", "funding_rate", "last_funding_rate"]
INTERVAL_NAMES = ["interval_h", "funding_interval_hours", "fundingIntervalHours"]
UPDATE_NAMES = ["funding_rate_update_frequency", "n_updates", "updates"]


def parse_time(s: pd.Series) -> pd.Series:
    """Datetimes, ISO strings, or epoch numbers (unit inferred from magnitude) to UTC.
    Epoch numbers sent as strings (OKX's API sends "1703059200000") count as numbers."""
    try:
        return qsio.to_utc(s, "time")
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None


def first_col(df: pd.DataFrame, names: list[str]) -> str | None:
    return next((c for c in names if c in df.columns), None)


def read_table(path: str) -> pd.DataFrame:
    """CSV, CSV inside a .zip (Binance's archive), Parquet, or an API's JSON answer saved to a
    file (Hyperliquid's fundingHistory list, or OKX's {"data": [...]} envelope)."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} does not exist")
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in (".csv", ".zip", ".gz", ".txt"):
        return pd.read_csv(p)
    if suffix == ".json":
        obj = json.loads(p.read_text())
        if isinstance(obj, dict) and isinstance(obj.get("data"), list):
            obj = obj["data"]
        if not isinstance(obj, list):
            raise SystemExit(f"{p}: expected a JSON list of settlements (or {{\"data\": [...]}})")
        return pd.DataFrame(obj)
    raise SystemExit(f"{p}: expected .csv, .zip (one CSV inside), .parquet or .json")


def infer_interval_h(settle_ts: pd.Series, default_h: float) -> pd.Series:
    """Interval of each settlement = hours since the previous one, rounded to the hour, and at
    most default_h (the venue's longest interval): a longer gap is a missing settlement, not a
    longer interval, so it stays visible as a gap. The first row takes the next gap (or
    default_h if there is only one row)."""
    gaps = settle_ts.diff().dt.total_seconds().div(3600).round()
    if len(gaps) > 1:
        gaps.iloc[0] = gaps.iloc[1]
    return gaps.fillna(default_h).clip(upper=default_h)


def load_venue_history(path: str, default_h: float) -> tuple[pd.DataFrame, str]:
    """Venue settled history in canonical (settle_ts, rate, interval_h), Binance archive
    (calc_time, funding_interval_hours, last_funding_rate) or API (fundingTime, fundingRate)
    form. Returns settle_ts (rounded to the minute), rate (if present), interval_h."""
    raw = read_table(path)
    tcol = first_col(raw, TIME_NAMES)
    if tcol is None:
        raise SystemExit(f"{path}: no settlement time column (one of {TIME_NAMES})")
    out = pd.DataFrame({"settle_ts": parse_time(raw[tcol]).dt.round("1min")})
    if out["settle_ts"].duplicated().any():
        dups = int(out["settle_ts"].duplicated().sum())
        raise SystemExit(f"{path}: {dups} duplicated settlement timestamp(s); de-duplicate first")
    rcol = first_col(raw, RATE_NAMES)
    if rcol is not None:
        out["venue_rate"] = pd.to_numeric(raw[rcol], errors="coerce").astype(float)
    icol = first_col(raw, INTERVAL_NAMES)
    if icol is not None:
        out["interval_h"] = pd.to_numeric(raw[icol]).astype(float)
        how = f"interval per settlement from column '{icol}'"
    else:
        out = out.sort_values("settle_ts").reset_index(drop=True)
        out["interval_h"] = infer_interval_h(out["settle_ts"], default_h)
        how = "interval per settlement inferred from the gap to the previous settlement"
    if "rateType" in raw.columns:
        out["rate_type"] = raw["rateType"].astype(str)
    return out.sort_values("settle_ts").reset_index(drop=True), how


def fixed_schedule(start: pd.Timestamp, end: pd.Timestamp, interval_h: float,
                   inclusive: str = "left") -> pd.DataFrame:
    """Settlements every interval_h hours aligned to 00:00 UTC, in [start, end) (inclusive="both":
    [start, end], for an end that is the close of the last bar)."""
    if not (interval_h > 0):
        raise ValueError(f"interval_h must be positive, got {interval_h:g}")
    step = pd.Timedelta(hours=interval_h)
    first = start.floor("D")
    while first < start:
        first += step
    times = pd.date_range(first, end, freq=step, inclusive=inclusive)
    return pd.DataFrame({"settle_ts": times, "interval_h": float(interval_h)})


def rebuild(bars: pd.DataFrame, schedule: pd.DataFrame, bar: pd.Timedelta,
            time_col: str = "time", rate_col: str = "funding_rate",
            updates_col: str | None = None) -> pd.DataFrame:
    """For each settlement T take the estimate in the bar that ENDS at T (labelled T - bar).
    status: ok; missing (that bar is not in the data); no_update (an updates column exists and
    shows no update in any bar of the settlement's interval: the value is carried, not observed)."""
    b = bars[[time_col, rate_col] + ([updates_col] if updates_col else [])].copy()
    b["end"] = b[time_col] + bar
    s = schedule.copy()
    m = s.merge(b.rename(columns={"end": "settle_ts", rate_col: "rate"})
                [["settle_ts", "rate"] + ([updates_col] if updates_col else [])],
                on="settle_ts", how="left")
    lab = b.rename(columns={time_col: "settle_ts", rate_col: "rate_labelled"})[["settle_ts", "rate_labelled"]]
    m = m.merge(lab, on="settle_ts", how="left")
    m["status"] = np.where(m["rate"].isna(), "missing", "ok")
    if updates_col:
        # bars with an update among those ending in (T - interval, T]; -1 when no bar ends there.
        # Cumulative counts and two binary searches: linear in bars + settlements (a loop with a
        # mask per settlement took 3 s on a year of 5m bars at hourly settlements).
        ends = b["end"].to_numpy(dtype="datetime64[ns]")
        order = np.argsort(ends, kind="stable")
        ends = ends[order]
        cum = np.concatenate([[0], np.cumsum((b[updates_col].fillna(0).to_numpy() > 0)[order])])
        t_hi = m["settle_ts"].to_numpy(dtype="datetime64[ns]")
        t_lo = t_hi - (m["interval_h"].to_numpy(dtype="float64") * 3600e9).astype("timedelta64[ns]")
        hi = np.searchsorted(ends, t_hi, side="right")
        lo = np.searchsorted(ends, t_lo, side="right")
        m["bars_with_update"] = np.where(hi > lo, cum[hi] - cum[lo], -1).astype(int)
        m.loc[(m["status"] == "ok") & (m["bars_with_update"] == 0), "status"] = "no_update"
        m = m.drop(columns=[updates_col])
    m["rate_per_hour"] = m["rate"] / m["interval_h"]
    m["apr_simple"] = m["rate_per_hour"] * HOURS_PER_YEAR
    return m


def summarize(m: pd.DataFrame, bars: pd.DataFrame, rate_col: str, updates_col: str | None) -> dict:
    ok = m[m["status"] != "missing"]
    hours = float(ok["interval_h"].sum())
    total = float(ok["rate"].sum())
    mode_h = float(ok["interval_h"].mode().iloc[0]) if len(ok) else float("nan")
    est = bars[rate_col].astype(float)
    res = {
        "settlements": int(len(m)), "rebuilt": int(len(ok)),
        "missing": int((m["status"] == "missing").sum()),
        "no_update": int((m["status"] == "no_update").sum()),
        "intervals_h": {str(k): int(v) for k, v in ok["interval_h"].value_counts().sort_index().items()},
        "mean_rate_per_settlement": float(ok["rate"].mean()) if len(ok) else None,
        "sum_rate": total, "hours_covered": hours,
        "apr_simple": total * HOURS_PER_YEAR / hours if hours else None,
        "naive_mean_of_all_estimates_apr": float(est.mean() * HOURS_PER_YEAR / mode_h),
        "settled_zeros": int((ok["rate"] == 0).sum()),
        "estimate_bars_zero_share": float((est == 0).mean()),
    }
    if updates_col:
        res["estimate_bars_no_update_share"] = float((bars[updates_col].fillna(0) == 0).mean())
    return res


def validate(m: pd.DataFrame, tol: float) -> dict | None:
    if "venue_rate" not in m.columns or m["venue_rate"].isna().all():
        return None
    v = m[m["rate"].notna() & m["venue_rate"].notna()]
    if v.empty:
        return {"compared": 0, "within_tol": 0, "tol": tol, "share_within_tol": None,
                "max_abs_err": None, "median_abs_err": None, "labelled_bar_share_within_tol": None,
                "rebuilt_zeros": 0, "zeros_confirmed_by_venue": 0, "venue_mean_rate": None}
    err = (v["rate"] - v["venue_rate"]).abs()
    lab = v[v["rate_labelled"].notna()]
    err_lab = (lab["rate_labelled"] - lab["venue_rate"]).abs()
    zeros = v[v["rate"] == 0]
    return {
        "compared": int(len(v)), "within_tol": int((err < tol).sum()), "tol": tol,
        "share_within_tol": float((err < tol).mean()), "max_abs_err": float(err.max()),
        "median_abs_err": float(err.median()),
        "labelled_bar_share_within_tol": float((err_lab < tol).mean()) if len(lab) else None,
        "rebuilt_zeros": int(len(zeros)), "zeros_confirmed_by_venue": int((zeros["venue_rate"] == 0).sum()),
        "venue_mean_rate": float(v["venue_rate"].mean()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap, default_dataset="funding")
    ap.add_argument("--rate-col", default="funding_rate", help="running-estimate column (decimal)")
    ap.add_argument("--updates-col", default=None,
                    help="column counting estimate updates per bar (default: auto-detect "
                         "funding_rate_update_frequency); 0 means the estimate did not update")
    ap.add_argument("--bar-interval", default=None, help="bar length, e.g. 5m or 1h (default: inferred)")
    ap.add_argument("--venue", choices=sorted(DEFAULT_INTERVAL_H), default="binance",
                    help="sets the default schedule: binance/okx 8h, hyperliquid 1h")
    ap.add_argument("--interval-h", type=float, default=None,
                    help="fixed settlement interval in hours, aligned to 00:00 UTC (overrides --venue)")
    ap.add_argument("--venue-history", default=None,
                    help="the venue's settled history (CSV, Binance archive .zip, or Parquet): sets "
                         "settlement times and intervals, and validates the rebuild")
    ap.add_argument("--start", default=None, help="first settlement to include (UTC, inclusive)")
    ap.add_argument("--end", default=None, help="settlements before this time (UTC, exclusive)")
    ap.add_argument("--tol", type=float, default=1e-6, help="validation tolerance (default 1e-6)")
    ap.add_argument("--out", default=None, help="write the settlement table (CSV or Parquet)")
    ap.add_argument("--json", default=None, help="write the summary as JSON")
    args = ap.parse_args(argv)

    bars, prov = qsio.load_from_args(args, dataset="funding")
    tc = args.time_col
    for col in (tc, args.rate_col):
        if col not in bars.columns:
            raise SystemExit(f"column '{col}' not found; columns are {list(bars.columns)}. "
                             "Pass --time-col / --rate-col.")
    bars[args.rate_col] = bars[args.rate_col].astype(float)
    updates_col = args.updates_col or first_col(bars, UPDATE_NAMES)
    if len(bars) < 2 and not args.bar_interval:
        raise SystemExit("one bar: pass --bar-interval (e.g. 5m) so the bar's close is known")
    spacing = pd.Timedelta(bars[tc].diff().median()) if len(bars) > 1 else None
    if args.bar_interval:
        try:
            bar = pd.Timedelta(qsio.interval_timedelta(args.bar_interval))
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if spacing is not None and spacing != bar:
            # a wrong bar length moves every settlement onto another bar: refuse, do not guess
            raise SystemExit(f"--bar-interval {args.bar_interval} but the bars are {spacing} apart "
                             "(median): fix the flag, or resample the bars first")
    else:
        bar = spacing
    data_start, data_end = bars[tc].iloc[0], bars[tc].iloc[-1] + bar
    start = pd.to_datetime(args.start, utc=True) if args.start else data_start
    end = pd.to_datetime(args.end, utc=True) if args.end else data_end
    # --end is exclusive; without it the window runs to the CLOSE of the last bar, and the
    # settlement at that instant is in the data (it is the last bar's value), so keep it.
    end_incl = "left" if args.end else "both"

    default_h = args.interval_h if args.interval_h is not None else DEFAULT_INTERVAL_H[args.venue]
    if not (default_h > 0):
        raise SystemExit(f"--interval-h must be positive, got {default_h:g}")
    if args.venue_history:
        sched, how = load_venue_history(args.venue_history, default_h)
        before_end = sched["settle_ts"] < end if args.end else sched["settle_ts"] <= end
        sched = sched[(sched["settle_ts"] >= start) & before_end].reset_index(drop=True)
        sched_note = f"settlement times from {args.venue_history} ({how})"
    else:
        sched = fixed_schedule(start, end, default_h, inclusive=end_incl)
        sched_note = (f"fixed {default_h:g}h schedule from 00:00 UTC ({args.venue} default). Venues "
                      "change intervals (Binance 4h/1h, OKX escalation): confirm with the venue's "
                      "history (--venue-history)")
    m = rebuild(bars, sched, bar, tc, args.rate_col, updates_col)
    summ = summarize(m, bars, args.rate_col, updates_col)
    val = validate(m, args.tol)

    print("## Settled funding rebuilt from running estimates\n")
    print(f"- Data: {prov}; bars of {bar}; the estimate paid at T is in the bar labelled T - {bar}.")
    print(f"- Schedule: {sched_note}.")
    print(f"- Settlements in window: {summ['settlements']}; rebuilt {summ['rebuilt']}; "
          f"missing {summ['missing']}; intervals (h: count) {summ['intervals_h']}.")
    if summ["missing"]:
        miss = m.loc[m["status"] == "missing", "settle_ts"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        print(f"- Missing (the bar ending there is not in the data): {', '.join(miss[:5])}"
              f"{' ...' if len(miss) > 5 else ''}")
    if summ["rebuilt"]:
        print(f"- Mean settled rate per settlement: {summ['mean_rate_per_settlement']:.4%}; "
              f"sum {summ['sum_rate']:.4%} over {summ['hours_covered']:g} h; "
              f"annualised (simple, x 8760 / hours): {summ['apr_simple']:.2%}.")
        print(f"- Not what was paid: the mean of every estimate bar annualises to "
              f"{summ['naive_mean_of_all_estimates_apr']:.2%}.")
    print(f"- Estimate bars exactly zero: {summ['estimate_bars_zero_share']:.0%}"
          + (f"; bars with no update: {summ['estimate_bars_no_update_share']:.0%}; settlements "
             f"whose whole interval had no update (value carried, unconfirmed): {summ['no_update']}"
             if updates_col else "; no update-count column, so zeros cannot be told from gaps"))
    if val:
        print("\n### Validation against the venue's settled history\n")
        print(f"- Within {val['tol']:g}: {val['within_tol']} of {val['compared']} "
              f"({val['share_within_tol']:.0%}); max abs error {val['max_abs_err']:.2e}.")
        if val["labelled_bar_share_within_tol"] is not None:
            print(f"- Wrong alignment (bar LABELLED at the settlement): "
                  f"{val['labelled_bar_share_within_tol']:.0%} within {val['tol']:g}.")
        if val["rebuilt_zeros"]:
            print(f"- Rebuilt zeros confirmed as zero by the venue: "
                  f"{val['zeros_confirmed_by_venue']} of {val['rebuilt_zeros']}.")
    elif summ["no_update"] or summ["settled_zeros"]:
        print("\n- Zeros and no-update settlements are unconfirmed: check them against the venue's "
              "settled history (--venue-history) before calling them zero carry.")
    if args.out:
        first = ["settle_ts", "rate", "interval_h", "rate_per_hour", "apr_simple", "status"]
        out = m[first + [c for c in m.columns if c not in first + ["rate_labelled"]]]
        (out.to_parquet if args.out.endswith(".parquet") else out.to_csv)(args.out, index=False)
        print(f"\nWrote {len(out)} settlements to {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summ, "validation": val,
                                               "provenance": prov}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
