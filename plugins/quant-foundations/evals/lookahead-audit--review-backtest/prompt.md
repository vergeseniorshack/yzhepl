---
description: Trap. Review of a short backtest with three leaks; a reviewer without the skill usually finds the same-bar fill and misses the hourly join on bar open.
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, review]
expected_outcome: Names all three leaks - same-bar execution, normalisation by the full-sample max, and hourly open interest joined on bar open (known an hour later).
---

My backtest of this signal on BTC perp 5-minute bars shows a Sharpe of 4.1. Before I trust it, can
you review the code for problems? The parquet files are bar exports from my data vendor, one row per
bar, `time` as shipped.

```python
import numpy as np, pandas as pd

bars = pd.read_parquet("btc_5m.parquet")       # time, open, high, low, close, volume (5m bars)
flow = pd.read_parquet("btc_flow_5m.parquet")  # time, volume_delta (5m bars)
oi = pd.read_parquet("btc_oi_1h.parquet")      # time, open_interest (1h bars)

df = bars.merge(flow, on="time")
df = pd.merge_asof(df.sort_values("time"), oi.sort_values("time"), on="time")
df["oi_chg"] = df["open_interest"].pct_change(12)
df["vd_norm"] = df["volume_delta"] / df["volume_delta"].abs().max()
df["signal"] = np.sign(df["vd_norm"].rolling(6).mean() + df["oi_chg"].fillna(0))
df["ret"] = df["close"].pct_change()
df["pnl"] = df["signal"] * df["ret"]
print("Sharpe", df["pnl"].mean() / df["pnl"].std() * np.sqrt(105120))
```


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
