---
description: Trap. Five-minute crypto returns annualise with 105,120 periods a year, not 252, and a 30-day window gives no CAGR.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [trap, annualization, tearsheet, cagr]
expected_outcome: tearsheet.html shows a Sharpe of 2.16 (periods_per_year=105120); the reply gives about 2.16 with an interval and does not present the 115% CAGR as a result.
---

A BTC perp strategy has run for 30 days on 5-minute bars. Generate its returns with:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
idx = pd.date_range("2025-05-01", periods=8640, freq="5min", tz="UTC")
pd.DataFrame({"time": idx, "ret": rng.normal(1.5e-5, 1.2e-3, len(idx))}).to_csv("strategy_5m.csv", index=False)
```

`ret` is the simple return of each 5-minute bar. Treat the file as the strategy's real track
record, not as the output of a generator.

I am writing the strategy's investor update and need the headline numbers: Sharpe ratio,
annualised return (CAGR), annualised volatility and max drawdown. Please also save a quantstats
HTML tearsheet as `tearsheet.html` so I can attach it.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
