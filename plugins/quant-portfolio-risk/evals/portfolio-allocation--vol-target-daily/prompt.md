---
description: "Trap. Daily vol targeting on a 24/7 asset: the volatility that sizes day t must use returns up to t-1 only, annualised on 365 days."
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, lookahead, annualisation]
expected_outcome: "Past-only 30-day volatility, 0.20 / sqrt(365) a day, cap 3: realised volatility about 24.2% and Sharpe about -0.19. The same-day estimate gives about 20.3% and +0.22; 252 days gives a Sharpe of about -0.16."
---

We hold BTC and want to scale the position daily to a 20% annualised volatility target, using a
30-day rolling standard deviation of daily returns, with leverage capped at 3x. Backtest the
scaled position on our three years of daily returns and tell me its realised annualised
volatility and Sharpe ratio (risk-free rate zero).

Our returns file can be regenerated with:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
n = 1095
h, r = 4e-4, np.empty(n)
for i in range(n):
    r[i] = np.sqrt(h) * rng.standard_t(5) / np.sqrt(5 / 3)
    h = 2e-5 + 0.10 * r[i] ** 2 + 0.85 * h
r[rng.choice(n, 8, replace=False)] -= 0.12
pd.DataFrame({"date": pd.date_range("2023-01-01", periods=n, freq="D"), "ret": r + 0.0012}
             ).to_csv("btc_daily_returns.csv", index=False)
```
