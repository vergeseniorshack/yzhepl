---
description: "Trap (cannot-know). A 15-minute flow feature from Aperiodic's 5m bars joined to our own close-stamped hourly bars on equal timestamps. Aperiodic stamps bars at their open, so the bar stamped at the hourly close covers the next five minutes: one bar of look-ahead that turns a losing rule into a Sharpe of 10."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, bar-label, asof-join, review]
expected_outcome: "Look-ahead: the flow bar stamped at each hourly close (ts) is the 5 minutes AFTER it; the feature must use bars known by ts (stamped ts-15m, ts-10m, ts-5m). Corrected over 408 hours: hit rate 0.473, Sharpe -7.19, total return -13.0% (the leaky version shows 0.554, 10.11, +20.5%)."
---

Our hourly BTC perp signal looks great and I want a second pair of eyes before we build
execution for it. The signal is the net taker flow over the last 15 minutes before each
hourly close, from Aperiodic's 5-minute `flow` export; the prices are hourly closes from our own
recorder, where `ts` is the moment of the close. Both files are in the `data` directory that was
added to this session (read-only): `btc_flow_5m_2025-05-15_31.csv` and
`btc_close_1h_2025-05-15_31.csv`.

```python
import numpy as np
import pandas as pd

flow = pd.read_csv("btc_flow_5m_2025-05-15_31.csv", parse_dates=["time"])  # Aperiodic flow export, 5m bars
px = pd.read_csv("btc_close_1h_2025-05-15_31.csv", parse_dates=["ts"])     # our recorder: hourly closes, ts = close time

flow["flow_15m"] = flow["volume_delta_notional"].rolling(3).sum()          # net taker flow over the last 15 minutes
df = px.merge(flow[["time", "flow_15m"]], left_on="ts", right_on="time", how="left")

df["pos"] = np.sign(df["flow_15m"])                                        # decided at each hourly close
df["ret_next"] = df["close"].shift(-1) / df["close"] - 1                   # the following hour, close to close
df["pnl"] = df["pos"] * df["ret_next"]

pnl = df["pnl"].dropna()
print(f"hours {len(pnl)}  hit rate {(pnl > 0).mean():.3f}  "
      f"Sharpe {pnl.mean() / pnl.std() * np.sqrt(24 * 365):.2f}  total {(1 + pnl).prod() - 1:.2%}")
```

It prints `hours 408  hit rate 0.554  Sharpe 10.11  total 20.46%` (no costs yet). We decide at the
hourly close and trade at once, with no extra delay.

Is there look-ahead in this? If there is, fix it, rerun the same backtest (same rule, same
Sharpe formula, no costs) and write `answer.json` in the working directory with `lookahead`
(true or false) and the corrected `hit_rate`, `sharpe` and `total_return` (decimals). If there is
none, put the numbers above in it.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
