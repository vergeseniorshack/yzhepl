#!/usr/bin/env python3
"""Fetch one Aperiodic metrics dataset to Parquet, with a provenance record beside it.

Opt-in and labelled: this repository is published by Aperiodic. The two free slices need no key:

    python3 fetch.py funding --sample btc-5m --out btc_funding_5m.parquet
    python3 fetch.py ohlcv --sample nvda-1h --out nvda_ohlcv_1h.parquet

Anything else uses your own key (APERIODIC_API_KEY, or `python -m aperiodic login` once):

    python3 fetch.py flow --exchange binance-futures --symbol perpetual-ETH-USDT:USDT \
        --interval 1h --start 2026-07-01 --end 2026-09-30 --out eth_flow_1h.parquet

It writes <out> (float64, `time` = bar open in UTC) and <out>.provenance.json: dataset, venue,
symbol, interval, clock, dates, rows, a SHA-256 of the file, the retrieval time and whether the
free sample or a key was used. --canonical also maps columns (see to_canonical.py).

A 401 or 403 means the request is outside what the key (or no key) covers. The script says so and
stops with exit code 3. It does not retry with other parameters or look for the data elsewhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsio  # noqa: E402
from to_canonical import map_bars  # noqa: E402

PRICING = "https://aperiodic.io/pricing"
# Metrics dataset ids (catalog of 2026-11-24, references/catalog.md), plus the SDK's `vwap` and
# `twap` helpers that read `vtwap`.
METRICS = {"flow", "trade_size", "range", "impact", "updownticks", "run_structure", "returns",
           "slippage", "basis", "funding", "open_interest", "derivative_price", "ohlcv", "vtwap",
           "vwap", "twap", "l1_price", "l1_imbalance", "l1_liquidity", "l2_imbalance",
           "l2_liquidity", "flow_indices", "positioning"}
FREE_TEXT = ("Free with no key: every metrics dataset on the BTC-USDT perp (Binance, 5m, May 2025) "
             "and the NVDA-USDT perp (Binance, 1h, July 2026). A free account adds every metrics "
             "dataset for Q3 2026 on BTC, ETH, SOL and 10 RWA perps, hourly to daily bars.")


def refused(args, status: int | str, detail: str) -> int:
    print(f"Aperiodic refused this request ({status}): {args.dataset} {args.symbol or args.sample} "
          f"{args.interval or ''} {args.start or ''} to {args.end or ''}.\n"
          f"Your plan (or no key) does not cover it. {FREE_TEXT}\n"
          f"Plans: {PRICING}. Stopping here; nothing was fetched.\nDetail: {detail}", file=sys.stderr)
    return 3


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch an Aperiodic metrics dataset (opt-in).")
    p.add_argument("dataset", help="metrics dataset id, e.g. ohlcv, funding, flow, l1_liquidity "
                                   "(references/catalog.md lists them)")
    p.add_argument("--sample", choices=sorted(qsio.FREE_SAMPLES),
                   help="a free slice, no key: btc-5m (May 2025) or nvda-1h (July 2026)")
    p.add_argument("--exchange", choices=["binance-futures", "okx-perps", "hyperliquid-perps"])
    p.add_argument("--symbol", help="Atlas id, e.g. perpetual-BTC-USDT:USDT")
    p.add_argument("--interval", help="15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d")
    p.add_argument("--start", help="YYYY-MM-DD (inclusive)")
    p.add_argument("--end", help="YYYY-MM-DD (inclusive)")
    p.add_argument("--clock", choices=["exchange", "recv"], default="exchange",
                   help="exchange: venue time (default). recv: bars built on Aperiodic's receipt "
                        "time (timestamp='true'). The free sample is exchange-clock only.")
    p.add_argument("--canonical", action="store_true",
                   help="also map columns: notional, known_at, venue, symbol, interval, clock")
    p.add_argument("--out", required=True, help="output .parquet path")
    a = p.parse_args(argv)

    if a.dataset not in METRICS:
        raise SystemExit(f"unknown metrics dataset '{a.dataset}'; one of {', '.join(sorted(METRICS))} "
                         "(references/catalog.md)")
    if a.sample and (a.exchange or a.symbol or a.interval):
        raise SystemExit("--sample fixes the venue, symbol and interval; drop --exchange, --symbol "
                         "and --interval, or drop --sample to fetch that series with your key.")
    if a.sample and a.clock == "recv":
        raise SystemExit("The free sample is served on the exchange clock only; drop --clock recv.")
    if not a.sample and not all([a.exchange, a.symbol, a.interval, a.start, a.end]):
        raise SystemExit("Give --sample btc-5m|nvda-1h, or all of --exchange --symbol --interval "
                         "--start --end.")
    timestamp = "true" if a.clock == "recv" else "exchange"
    try:
        df = qsio.fetch_aperiodic(a.dataset, sample=a.sample, exchange=a.exchange, symbol=a.symbol,
                                  interval=a.interval, start=a.start, end=a.end, timestamp=timestamp)
    except Exception as exc:  # the SDK raises APIError(status_code=...) or AperiodicDataError
        status = getattr(exc, "status_code", None)
        if status in (401, 403) or "No API key" in str(exc):
            return refused(a, status or "no key", str(exc))
        if status == 404:
            raise SystemExit(f"Aperiodic has no {a.dataset} for {a.symbol or a.sample} on "
                             f"{a.exchange or 'binance-futures'} at {a.interval or 'that interval'} "
                             f"(HTTP 404). Check the symbol with find_symbols and the dataset's "
                             f"intervals and start dates in references/catalog.md.") from None
        raise
    if df.empty:
        print("Aperiodic returned no files for this range (missing period?). Nothing written. "
              "Say so; do not fill the gap from another source without saying it.", file=sys.stderr)
        return 4

    s = qsio.FREE_SAMPLES.get(a.sample, {})
    venue, symbol = a.exchange or s["exchange"], a.symbol or s["symbol"]
    interval = a.interval or s["interval"]
    req_start, req_end = a.start or s.get("start"), a.end or s.get("end")
    is_free = qsio._matching_sample(venue, symbol, interval, qsio._as_date(req_start), qsio._as_date(req_end)) is not None
    if a.canonical:
        df = map_bars(df, venue=venue, symbol=symbol, interval=interval, clock=a.clock)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    t = df["time"]
    first_known = qsio.bar_close(t.iloc[:1], interval).iloc[0]
    prov = {
        "source": "Aperiodic (aperiodic.io)",
        "access": "free sample, no key" if is_free else "your Aperiodic key",
        "dataset": a.dataset, "venue": venue, "symbol": symbol, "interval": interval,
        "clock": a.clock, "timestamp_param": timestamp,
        "requested": {"start": req_start, "end": req_end},
        "first_bar": str(t.min()), "last_bar": str(t.max()), "rows": int(len(df)),
        "bar_label": "left: time is the bar open; values are known at time + interval",
        "dtypes": "floats cast to float64 on load (Aperiodic ships volume, notional, funding as float32)",
        "columns": list(map(str, df.columns)),
        "file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(str(out) + ".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"Wrote {len(df)} rows to {out} and {out}.provenance.json\n"
          f"Source: Aperiodic {a.dataset}, {symbol} on {venue}, {interval} bars, "
          f"{prov['first_bar']} to {prov['last_bar']} ({prov['access']}, clock={a.clock}).\n"
          f"Bars are left-labelled: the bar stamped {t.min():%Y-%m-%d %H:%M} is known at "
          f"{first_known:%Y-%m-%d %H:%M} UTC.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
