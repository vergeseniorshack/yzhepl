---
description: The best of a 100-configuration sweep (Sharpe 1.51, t = 3.0) does not survive deflation (DSR 0.87) and PBO is 0.45.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [deflated-sharpe, pbo, parameter-sweep]
expected_outcome: The reply uses all 100 columns (DSR about 0.87, PBO about 0.45 or an equivalent selection-aware check) and does not recommend lb240_th0.0 on its in-sample Sharpe.
---

I swept a breakout rule over 10 lookbacks and 10 thresholds on daily BTC perp data (it trades every
day). Each column of the file is the daily return series of one configuration over four years.
Recreate it with:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(3)
T, N = 1460, 100
market = rng.normal(0.0002, 0.02, T)
M = 0.4 * market[:, None] + rng.normal(0, 0.01, (T, N))
cols = [f"lb{lb}_th{th}" for lb in (5, 10, 20, 40, 60, 90, 120, 180, 240, 365)
        for th in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)]
df = pd.DataFrame(M, columns=cols)
df.insert(0, "date", pd.date_range("2021-01-01", periods=T, freq="D", tz="UTC"))
df.to_csv("sweep_returns.csv", index=False)
```

Treat the file as the real sweep. Which configuration should I trade, and how much should I trust
its backtest?


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
