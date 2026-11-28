#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Funding carry from SETTLED rates: a ledger for one side, cross-venue quotes on one basis, and
cash-and-carry P&L split into its parts.

    # carry of a position from a settlement history (canonical, Binance API/archive, Hyperliquid, OKX)
    python3 carry.py ledger --input settled.csv --side short --notional 100000
    # the same, rebuilding settlements from Aperiodic's free running-estimate sample first
    python3 carry.py ledger --source aperiodic --sample btc-5m --side short --notional 100000
    # put quotes from different venues on one basis (rate @ its interval in hours)
    python3 carry.py quote --quote hyperliquid=0.0013%@1 --quote binance=0.01%@8
    # long spot / short perp, held from entry to exit
    python3 carry.py basis-trade --qty 1 --spot-entry 100000 --perp-entry 100050 \
        --spot-exit 101000 --perp-exit 101010 --funding-input settled.csv --fee-bps 5 \
        --spot-financing-apr 0.05

Sign: a positive rate means longs pay shorts on Binance, OKX and Hyperliquid. Payment for one
settlement = -side x rate x notional (side +1 long, -1 short); notional = quantity x the price the
venue uses (Binance and OKX: mark; Hyperliquid: oracle). Annualised carry = sum of the side's rates
x 8760 / hours covered, so 1h, 4h and 8h settlements are each counted at their own length.
Offline except --source aperiodic; never places orders.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsio  # noqa: E402
import settled_funding as sf  # noqa: E402

HOURS_PER_YEAR = sf.HOURS_PER_YEAR
PRICE_NAMES = ["notional_price", "markPrice", "mark_price", "oracle_price", "oraclePx", "mark"]
# Venues settle at most hourly; rows closer than this are bars, not settlements (with slack for
# timestamps rounded to the minute).
MIN_GAP_H = 0.95


def suspect_missing(settle_ts: pd.Series) -> list[pd.Timestamp]:
    """Settlements whose gap to the previous one is a whole multiple (2x or more) of the equal
    gaps on both sides, e.g. 4h, 8h, 4h: the signature of one missing settlement on a 4h
    contract, which an inferred interval would read as one 8h settlement."""
    g = settle_ts.diff().dt.total_seconds().div(3600).round().to_numpy()
    out = []
    for i in range(2, len(g) - 1):
        p, x, n = g[i - 1], g[i], g[i + 1]
        if p > 0 and p == n and x >= 2 * p and x % p == 0:
            out.append(settle_ts.iloc[i])
    return out


def load_settlements(path: str, venue: str, start: str | None = None,
                     end: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Read a settled-funding table in any common venue shape; return canonical columns
    settle_ts, rate, interval_h (+ notional_price, rate_type when present) and notes."""
    raw = sf.read_table(path)
    notes: list[str] = []
    tcol, rcol = sf.first_col(raw, sf.TIME_NAMES), sf.first_col(raw, sf.RATE_NAMES)
    if tcol is None or rcol is None:
        raise SystemExit(f"{path}: need a settlement time column (one of {sf.TIME_NAMES}) and a "
                         f"rate column (one of {sf.RATE_NAMES}); found {list(raw.columns)}")
    ucol = sf.first_col(raw, sf.UPDATE_NAMES)
    if ucol:
        raise SystemExit(f"{path} has '{ucol}': these are running-estimate bars, not settlements. "
                         "Rebuild the settled rates first: settled_funding.py --input "
                         f"{path} --out settled.csv, then pass settled.csv here.")
    ncol = sf.first_col(raw, ["next_funding_ts", "next_funding_timestamp", "nextFundingTime"])
    if ncol:
        raise SystemExit(f"{path} has '{ncol}': these are running-estimate updates (one row per "
                         "change of the current period's rate), not settlements. Use the venue's "
                         "settled history, or take the last update before each settlement.")
    if (tcol, rcol) == ("time", "funding_rate"):
        # the canonical running-estimate bar schema (Aperiodic's `funding`): an hourly bar file
        # without its update column would otherwise pass as hourly settlements (NVDA July 2026:
        # -27.3% a year instead of -3.1%)
        raise SystemExit(f"{path} has the running-estimate bar schema (time = bar open, "
                         "funding_rate = the venue's estimate), not settlements. Rebuild the "
                         f"settled rates first: settled_funding.py --input {path} --out settled.csv. "
                         "If these rows really are settled rates, rename the columns to settle_ts "
                         "and rate.")
    if rcol in ("fundingRate", "realizedRate") and "realizedRate" in raw.columns:
        notes.append(f"rate from column '{rcol}' (OKX: realizedRate is what was charged, "
                     "fundingRate the forecast)")
    df = pd.DataFrame({"settle_ts": sf.parse_time(raw[tcol]).dt.round("1min"),
                       "rate": pd.to_numeric(raw[rcol], errors="coerce").astype(float)})
    pcol = sf.first_col(raw, PRICE_NAMES)
    if pcol:
        df["notional_price"] = pd.to_numeric(raw[pcol], errors="coerce").astype(float)
    if "rateType" in raw.columns:
        df["rate_type"] = raw["rateType"].astype(str)
    icol = sf.first_col(raw, sf.INTERVAL_NAMES)
    df = df.assign(_i=pd.to_numeric(raw[icol]).astype(float) if icol else np.nan)
    df = df.sort_values("settle_ts").reset_index(drop=True)
    if df["settle_ts"].duplicated().any():
        raise SystemExit(f"{path}: duplicated settlement times; de-duplicate deliberately first")
    min_gap_h = df["settle_ts"].diff().dt.total_seconds().div(3600).min()
    if min_gap_h < MIN_GAP_H:
        raise SystemExit(f"{path}: rows {min_gap_h * 60:.0f} minutes apart, but venues settle at most "
                         "hourly: this looks like a bar series of running estimates. Rebuild the "
                         "settlements with settled_funding.py first.")
    if icol:
        df["interval_h"] = df.pop("_i")
        notes.append(f"interval per settlement from column '{icol}'")
    else:
        df.pop("_i")
        default_h = sf.DEFAULT_INTERVAL_H[venue]
        df["interval_h"] = sf.infer_interval_h(df["settle_ts"], default_h)
        counts = df["interval_h"].value_counts().sort_index().to_dict()
        notes.append("no interval column: interval of each settlement inferred from the gap to the "
                     f"previous one (h: count) {{{', '.join(f'{k:g}: {v}' for k, v in counts.items())}}}"
                     f", capped at {default_h:g}h ({venue}'s longest): a longer gap is a missing "
                     "settlement")
        sus = suspect_missing(df["settle_ts"])
        if len(sus):
            notes.append(f"{len(sus)} gaps are a whole multiple of the equal gaps on both sides "
                         f"(first ending {sus[0]:%Y-%m-%d %H:%M}): possibly missing settlements "
                         "that an inferred interval hides (a 4h contract missing one reads as 8h). "
                         "Check them against the venue's history")
    if df["rate"].isna().any():
        notes.append(f"{int(df['rate'].isna().sum())} rows have no rate and are dropped")
        df = df.dropna(subset=["rate"])
    if start:
        df = df[df["settle_ts"] >= pd.to_datetime(start, utc=True)]
    if end:
        df = df[df["settle_ts"] < pd.to_datetime(end, utc=True)]
    return df.reset_index(drop=True), notes


def ledger(df: pd.DataFrame, side: str, notional: float | None = None,
           qty: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Per-settlement payments for one side and the annualised carry. side: long | short.
    Positive payment = received. Uses qty x notional_price when both are given, else a constant
    notional."""
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    s = 1.0 if side == "long" else -1.0
    out = df.copy()
    if qty is not None and "notional_price" in out.columns:
        out["notional"] = qty * out["notional_price"]
    elif notional is not None:
        out["notional"] = float(notional)
    else:
        out["notional"] = np.nan
    out["side_rate"] = -s * out["rate"]            # what this side earns per unit notional
    out["payment"] = out["side_rate"] * out["notional"]
    t = out["settle_ts"]
    hours = float(out["interval_h"].sum()) if len(out) else 0.0
    gap_h = t.diff().dt.total_seconds().div(3600)
    late = int((gap_h > out["interval_h"] + 0.5).sum())
    total = float(out["side_rate"].sum())
    mean_rate = float(out["rate"].mean()) if len(out) else float("nan")
    res = {
        "side": side, "settlements": int(len(out)),
        "first": str(t.iloc[0]) if len(out) else None, "last": str(t.iloc[-1]) if len(out) else None,
        "intervals_h": {f"{k:g}": int(v) for k, v in out["interval_h"].value_counts().sort_index().items()},
        "hours_covered": hours, "gaps_longer_than_interval": late,
        "side_return_on_notional": total,
        "payment_total": float(out["payment"].sum()) if out["notional"].notna().all() else None,
        "apr_simple": total * HOURS_PER_YEAR / hours if hours else None,
        "apr_compounded": float(np.prod(1 + out["side_rate"]) ** (HOURS_PER_YEAR / hours) - 1) if hours else None,
        # time-weighted: each settlement counts for the hours it covers (sum / hours), not 1/n
        "mean_rate_per_hour": float(out["rate"].sum() / hours) if hours else None,
        "share_positive_rates": float((out["rate"] > 0).mean()) if len(out) else None,
        "naive_x3x365_apr": -s * mean_rate * 3 * 365 if len(out) else None,
    }
    if "rate_type" in out.columns:
        rt = out["rate_type"].astype(str).str.strip().str.lower()
        special = ~rt.isin(["regular", "nan", "none", ""])
        res["special_rate_rows"] = int(special.sum())
        res["side_return_ex_special"] = float(out.loc[~special, "side_rate"].sum())
    return out, res


def parse_rate(text: str) -> float:
    text = text.strip()
    return float(text[:-1]) / 100 if text.endswith("%") else float(text)


def quote(quotes: list[str]) -> list[dict]:
    """NAME=RATE@HOURS, e.g. hyperliquid=0.0013%@1 -> per hour, per 8h and simple APR."""
    rows = []
    for q in quotes:
        m = re.fullmatch(r"\s*([^=]+)=([^@]+)@([0-9.]+)\s*", q)
        if not m:
            raise SystemExit(f"--quote '{q}': write NAME=RATE@HOURS, e.g. binance=0.01%@8")
        try:
            r, h = parse_rate(m.group(2)), float(m.group(3))
        except ValueError:
            raise SystemExit(f"--quote '{q}': RATE must be a number or a percentage, e.g. 0.01%")
        if h <= 0:
            raise SystemExit(f"--quote '{q}': the interval in hours must be positive")
        rows.append({"name": m.group(1), "rate": r, "interval_h": h, "per_hour": r / h,
                     "per_8h": r / h * 8, "apr_simple": r / h * HOURS_PER_YEAR})
    return rows


def basis_trade(qty: float, spot_entry: float, spot_exit: float, perp_entry: float,
                perp_exit: float, funding_received: float, fee_bps: float = 0.0,
                spot_financing_apr: float = 0.0, days: float = 0.0) -> dict:
    """Long qty spot, short qty perp. P&L = funding received + (basis at entry - basis at exit) x qty
    - fees (four fills) - spot financing. basis = perp - spot."""
    basis_in, basis_out = perp_entry - spot_entry, perp_exit - spot_exit
    basis_pnl = (basis_in - basis_out) * qty
    fees = fee_bps / 1e4 * qty * (spot_entry + perp_entry + spot_exit + perp_exit)
    financing = spot_financing_apr * spot_entry * qty * days / 365.0
    total = funding_received + basis_pnl - fees - financing
    legs = qty * (spot_exit - spot_entry) - qty * (perp_exit - perp_entry) + funding_received - fees - financing
    ret = total / (qty * spot_entry)
    return {"funding": funding_received, "basis_change": basis_pnl, "fees": -fees,
            "spot_financing": -financing, "total": total, "check_leg_by_leg": legs,
            "basis_entry": basis_in, "basis_exit": basis_out, "days": days,
            # on the spot leg's cost only: the perp margin is extra capital this does not count
            "return_on_spot_notional": ret,
            "apr_simple_on_spot_notional": ret * 365.0 / days if days > 0 else None}


def _fmt_money(x: float | None) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:,.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lg = sub.add_parser("ledger", help="carry of one side from settled rates")
    qsio.add_source_args(lg, default_dataset="funding")
    lg.add_argument("--venue", choices=sorted(sf.DEFAULT_INTERVAL_H), default="binance")
    lg.add_argument("--side", choices=["long", "short"], required=True)
    lg.add_argument("--notional", type=float, default=None, help="constant position notional (quote ccy)")
    lg.add_argument("--qty", type=float, default=None,
                    help="position size in base units; used with a mark/oracle price column")
    lg.add_argument("--start", default=None, help="first settlement (UTC, inclusive)")
    lg.add_argument("--end", default=None, help="settlements before this time (UTC, exclusive)")
    lg.add_argument("--out", default=None, help="write the per-settlement ledger (CSV)")
    lg.add_argument("--json", default=None)

    qt = sub.add_parser("quote", help="put funding quotes from different venues on one basis")
    qt.add_argument("--quote", action="append", required=True, help="NAME=RATE@HOURS, repeatable")
    qt.add_argument("--json", default=None)

    bt = sub.add_parser("basis-trade", help="long spot / short perp P&L, split into its parts")
    bt.add_argument("--qty", type=float, required=True, help="base units on each leg")
    for k in ("spot-entry", "spot-exit", "perp-entry", "perp-exit"):
        bt.add_argument(f"--{k}", type=float, required=True)
    g = bt.add_mutually_exclusive_group(required=True)
    g.add_argument("--funding-received", type=float, help="funding the short perp received (quote ccy)")
    g.add_argument("--funding-input", help="settled history over the holding period (short side, "
                                           "notional = qty x mark/oracle column, else qty x perp entry)")
    bt.add_argument("--venue", choices=sorted(sf.DEFAULT_INTERVAL_H), default="binance")
    bt.add_argument("--start", default=None,
                    help="with --funding-input: first settlement held (UTC, inclusive)")
    bt.add_argument("--end", default=None,
                    help="with --funding-input: settlements before this time (UTC, exclusive)")
    bt.add_argument("--fee-bps", type=float, default=0.0, help="per fill, applied to all four fills")
    bt.add_argument("--spot-financing-apr", type=float, default=0.0,
                    help="cost of funding the spot leg (decimal a year)")
    bt.add_argument("--days", type=float, default=None, help="holding days (default: from the funding file)")
    bt.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "quote":
        rows = quote(args.quote)
        print("## Funding quotes on one basis\n")
        print("| venue | quoted | interval | per hour | per 8h | APR (simple) |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['name']} | {r['rate']:.5%} | {r['interval_h']:g}h | {r['per_hour']:.6%} | "
                  f"{r['per_8h']:.5%} | {r['apr_simple']:.2%} |")
        print("\nCompare per hour or per year, never the quoted numbers. Before fees, and before the "
              "notional basis (Hyperliquid pays on the oracle price, Binance and OKX on mark).")
        if args.json:
            Path(args.json).write_text(json.dumps(rows, indent=2))
        return 0

    if args.cmd == "basis-trade":
        if args.qty <= 0 or min(args.spot_entry, args.perp_entry, args.spot_exit, args.perp_exit) <= 0:
            raise SystemExit("--qty and the four prices must be positive")
        if args.fee_bps < 0 or (args.days is not None and args.days <= 0):
            raise SystemExit("--fee-bps must be non-negative and --days must be positive")
        if args.funding_input:
            df, notes = load_settlements(args.funding_input, args.venue, args.start, args.end)
            if df.empty:
                raise SystemExit("no settlements in the holding period; check --start/--end")
            if not (args.start or args.end):
                notes.append(f"funding from every settlement in {args.funding_input} "
                             f"({df['settle_ts'].iloc[0]:%Y-%m-%d %H:%M} to "
                             f"{df['settle_ts'].iloc[-1]:%Y-%m-%d %H:%M} UTC): pass --start/--end "
                             "if the trade was held for less")
            if "notional_price" not in df.columns:
                df["notional_price"] = args.perp_entry
                notes.append("no mark/oracle column: funding notional = qty x perp entry price")
            _, res = ledger(df, "short", qty=args.qty)
            funding = res["payment_total"]
            if funding is None:
                raise SystemExit("the mark/oracle price is missing on some settlements; fill it "
                                 "or drop the column to value funding at the perp entry price")
            days = args.days if args.days is not None else res["hours_covered"] / 24
        else:
            funding, notes = args.funding_received, []
            days = args.days or 0.0
            if args.spot_financing_apr and not days:
                raise SystemExit("--spot-financing-apr needs the holding period: pass --days "
                                 "(or --funding-input, which sets it)")
        r = basis_trade(args.qty, args.spot_entry, args.spot_exit, args.perp_entry, args.perp_exit,
                        funding, args.fee_bps, args.spot_financing_apr, days)
        print("## Cash-and-carry (long spot, short perp)\n")
        for n in notes:
            print(f"- {n}")
        print(f"- Basis (perp - spot): {r['basis_entry']:,.2f} at entry, {r['basis_exit']:,.2f} at exit; "
              f"holding {days:g} days.\n")
        print("| part | P&L |\n|---|---|")
        for k in ("funding", "basis_change", "fees", "spot_financing", "total"):
            print(f"| {k.replace('_', ' ')} | {_fmt_money(r[k])} |")
        if r["apr_simple_on_spot_notional"] is not None:
            print(f"\nOn the spot leg's cost ({_fmt_money(args.qty * args.spot_entry)}): "
                  f"{r['return_on_spot_notional']:.4%}, {r['apr_simple_on_spot_notional']:.2%} a year "
                  "simple. The perp margin is extra capital, not in this base.")
        print(f"\nLeg-by-leg check: {_fmt_money(r['check_leg_by_leg'])}. Not counted: borrow or "
              "transfer costs, margin on the short perp and its liquidation risk in a squeeze.")
        if args.json:
            Path(args.json).write_text(json.dumps(r, indent=2))
        return 0

    # ledger
    if args.source == "aperiodic":
        bars, prov = qsio.load_from_args(args, dataset="funding")
        s_info = qsio.FREE_SAMPLES[args.sample]
        bar = pd.Timedelta(qsio.interval_timedelta(s_info["interval"]))
        upd = sf.first_col(bars, sf.UPDATE_NAMES)
        sched = sf.fixed_schedule(bars["time"].iloc[0], bars["time"].iloc[-1] + bar,
                                  sf.DEFAULT_INTERVAL_H[args.venue], inclusive="both")
        m = sf.rebuild(bars, sched, bar, "time", "funding_rate", updates_col=upd)
        df = m[m["status"] != "missing"][["settle_ts", "rate", "interval_h"]].reset_index(drop=True)
        notes = ["settlements rebuilt from the running estimate (the bar ending at each "
                 f"settlement, fixed {sf.DEFAULT_INTERVAL_H[args.venue]}h schedule); for a schedule "
                 "or interval that changes, run settled_funding.py with --venue-history first"]
        n_noupd = int((m["status"] == "no_update").sum())
        if n_noupd:
            notes.append(f"{n_noupd} settlement(s) had no estimate update in their interval (status=no_update): "
                         "confirm against the venue's settled history with settled_funding.py --venue-history")
        if args.start:
            df = df[df["settle_ts"] >= pd.to_datetime(args.start, utc=True)]
        if args.end:
            df = df[df["settle_ts"] < pd.to_datetime(args.end, utc=True)]
    else:
        if not args.input:
            raise SystemExit("pass --input settled.csv (or --source aperiodic for the free sample)")
        df, notes = load_settlements(args.input, args.venue, args.start, args.end)
        prov = f"your file {args.input}"
    if df.empty:
        raise SystemExit("no settlements in the window; check --start/--end and the time column")
    if args.qty is not None and "notional_price" not in df.columns:
        if args.notional is None:
            raise SystemExit(f"--qty needs a mark/oracle price column (one of {PRICE_NAMES}) to "
                             "value each payment; the file has none. Pass --notional instead.")
        notes.append("no mark/oracle column: --qty ignored, constant --notional used")
    led, res = ledger(df, args.side, args.notional, args.qty)
    print(f"## Funding carry, {args.side} side\n")
    print(f"- Data: {prov}. Sign: positive rate = longs pay shorts.")
    for n in notes:
        print(f"- {n}")
    print(f"- {res['settlements']} settlements, {res['first'][:16]} to {res['last'][:16]} UTC; "
          f"{res['hours_covered']:g} hours covered; intervals (h: count) {res['intervals_h']}.")
    if res["gaps_longer_than_interval"]:
        print(f"- {res['gaps_longer_than_interval']} gaps longer than the settlement interval: "
              "missing settlements? The carry below counts only what is in the file.")
    verb = "received" if res["side_return_on_notional"] >= 0 else "paid"
    print(f"- The {args.side} {verb} {abs(res['side_return_on_notional']):.4%} of notional"
          + (f" = {_fmt_money(abs(res['payment_total']))} {verb}" if res["payment_total"] is not None else "")
          + ".")
    print(f"- Annualised carry for the {args.side}: {res['apr_simple']:.2%} simple "
          f"(sum x 8760 / {res['hours_covered']:g} h), {res['apr_compounded']:.2%} compounded.")
    print(f"- Mean rate per hour {res['mean_rate_per_hour']:.5%}; rates positive in "
          f"{res['share_positive_rates']:.0%} of settlements.")
    if set(res["intervals_h"]) != {"8"}:
        print(f"- Not the answer: mean rate x 3 x 365 gives {res['naive_x3x365_apr']:.2%}, which "
              "assumes 8-hour settlements.")
    if res.get("special_rate_rows"):
        ex_v = "received" if res["side_return_ex_special"] >= 0 else "paid"
        print(f"- {res['special_rate_rows']} rows are not 'Regular' (Binance 'Special' = dividend "
              "adjustment on stock perps): report them separately from carry. Without them the "
              f"{args.side} {ex_v} {abs(res['side_return_ex_special']):.4%} of notional.")
    if args.out:
        led.to_csv(args.out, index=False)
        print(f"\nWrote the ledger to {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
