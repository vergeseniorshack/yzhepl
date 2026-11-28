"""4h mean reversion on BTC-USDT perp 5m bars: short above the 4h mean, long below."""
import numpy as np
import pandas as pd

bars = pd.read_csv("btcusdt_perp_5m_2025-05-01_07.csv", parse_dates=["time"])
fund = pd.read_csv("btcusdt_funding_settlements_2025-05-01_07.csv", parse_dates=["settle_time_utc"])

NOTIONAL = 100_000
FEE = 0.0005  # 5 bp taker

signal = -np.sign(bars["close"] - bars["close"].rolling(48).mean()).fillna(0)
pos = signal.shift(1).fillna(0)                      # trade on the next bar
ret = bars["close"].pct_change().fillna(0)

gross = pos * ret * NOTIONAL
fees = FEE * gross.abs()

# funding is paid at each settlement on the position held
rate_at = fund.set_index("settle_time_utc")["funding_rate"]
bar_end = bars["time"] + pd.Timedelta(minutes=5)
rate = bar_end.map(rate_at).fillna(0)
funding = -pos.abs() * rate * NOTIONAL

pnl = gross - fees + funding
sharpe = pnl.mean() / pnl.std() * np.sqrt(252 * 288)
print(f"gross {gross.sum():,.0f}  fees {fees.sum():,.0f}  funding {funding.sum():,.0f}  net {pnl.sum():,.0f}")
print(f"Sharpe {sharpe:.2f}  trades {int((pos.diff().abs() > 0).sum())}")
