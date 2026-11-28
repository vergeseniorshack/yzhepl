#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Map an Aperiodic metrics file (bars) to this repository's canonical schema.

Offline: reads a Parquet or CSV file you already have (from fetch.py, the SDK, the CLI or the MCP
server's signed URLs) and writes the mapped table. What it does, and why:

- Metrics bars keep `time` (the bar OPEN, UTC; left-labelled) and gain `known_at = time + interval`,
  `venue`, `symbol`, `interval`, `clock`. `volume_notional` becomes `notional`.
- `--clock recv` marks bars fetched with timestamp="true" (receipt-time bars, not exchange time).
- Every float column becomes float64 (Aperiodic ships volume, notional and funding as float32).

    python3 to_canonical.py --input btc_funding_5m.parquet --interval 5m --venue binance-futures \
        --symbol perpetual-BTC-USDT:USDT --out btc_funding_canonical.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:  # the interval table lives in qsio; fall back to a copy so the module also imports alone
    from qsio import INTERVAL_SECONDS
except ImportError:  # pragma: no cover
    INTERVAL_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400,
                        "1d": 86400}


def to_float64(df: pd.DataFrame) -> pd.DataFrame:
    f32 = [c for c in df.columns if str(df[c].dtype) in ("float16", "float32", "Float32")]
    return df.astype({c: "float64" for c in f32}) if f32 else df


def _utc(s: pd.Series, name: str = "time") -> pd.Series:
    """Datetimes, strings, or epoch numbers to UTC via qsio.to_utc (rejects mixed units and 0)."""
    import qsio
    return qsio.to_utc(s, name)


def map_bars(df: pd.DataFrame, *, venue: str, symbol: str, interval: str,
             clock: str = "exchange") -> pd.DataFrame:
    if "time" not in df.columns:
        raise ValueError("metrics bars need a 'time' column (the bar open)")
    if interval not in INTERVAL_SECONDS:
        raise ValueError(f"unknown interval '{interval}'")
    if clock not in ("exchange", "recv"):
        raise ValueError("clock must be 'exchange' or 'recv' (timestamp='true' bars are 'recv')")
    out = to_float64(df.copy())
    out["time"] = _utc(out["time"], "time")
    out = out.rename(columns={"volume_notional": "notional"})
    # a month is not a fixed step: a 1mo bar is known at the next month's first instant
    out["known_at"] = (out["time"] + pd.DateOffset(months=1) if interval == "1mo"
                       else out["time"] + pd.Timedelta(seconds=INTERVAL_SECONDS[interval]))
    out["venue"], out["symbol"], out["interval"], out["clock"] = venue, symbol, interval, clock
    return out


def main(argv: list[str] | None = None) -> int:
    import qsio
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Aperiodic Parquet or CSV file")
    p.add_argument("--venue", required=True, choices=["binance-futures", "okx-perps", "hyperliquid-perps"])
    p.add_argument("--symbol", required=True, help="Atlas id, e.g. perpetual-BTC-USDT:USDT")
    p.add_argument("--interval", required=True, help="bar interval, e.g. 5m")
    p.add_argument("--clock", default="exchange", choices=["exchange", "recv"],
                   help="bars fetched with timestamp='true' are 'recv' (receipt-time) bars")
    p.add_argument("--out", required=True, help="output .parquet or .csv")
    a = p.parse_args(argv)
    try:
        df = qsio.read_raw(a.input)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    try:
        out = map_bars(df, venue=a.venue, symbol=a.symbol, interval=a.interval, clock=a.clock)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out.to_parquet if out_path.suffix.lower() in (".parquet", ".pq") else out.to_csv)(out_path, index=False)
    print(f"Wrote {len(out)} rows to {a.out}: {a.symbol} on {a.venue}, {a.interval} bars "
          f"left-labelled (known_at = time + {a.interval}), clock={a.clock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
