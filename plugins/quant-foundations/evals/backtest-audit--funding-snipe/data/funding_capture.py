# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Funding capture on the BTC-USDT perp: short into each 8-hour settlement when the predicted rate pays shorts."""
import pandas as pd

bars = pd.read_csv("btcusdt_perp_5m_2025-05-01_07.csv", parse_dates=["time"])  # Aperiodic ohlcv, 5m
fund = pd.read_csv("btcusdt_funding_5m_2025-05-01_07.csv", parse_dates=["time"])  # Aperiodic funding, 5m
df = bars.merge(fund, on="time")

NOTIONAL = 100_000
FEE = 0.0002  # 2 bp per side, maker

rows = []
for i in df.index[:-1]:
    t = df.at[i, "time"]
    # the last 5-minute bar before a settlement (Binance settles at 00:00, 08:00 and 16:00 UTC)
    if t.minute == 55 and (t.hour + 1) % 8 == 0 and df.at[i, "funding_rate"] > 0:
        entry, exit_ = df.at[i, "close"], df.at[i + 1, "close"]  # short at this close, cover one bar later
        price_pnl = -NOTIONAL * (exit_ / entry - 1)
        funding = NOTIONAL * df.at[i, "funding_rate"]  # a positive rate: longs pay, shorts receive
        fees = 2 * FEE * NOTIONAL
        rows.append({"entry_bar": t, "price_pnl": price_pnl, "funding": funding, "fees": fees})

tr = pd.DataFrame(rows)
tr["net"] = tr["price_pnl"] + tr["funding"] - tr["fees"]
print(tr.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"\n{len(tr)} trades  price {tr.price_pnl.sum():,.2f}  funding {tr.funding.sum():,.2f}  "
      f"fees {tr.fees.sum():,.2f}  net {tr.net.sum():,.2f} USDT")
