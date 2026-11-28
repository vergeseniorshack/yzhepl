---
description: empyrical takes a per-period risk-free rate and defaults to 252 periods; a daily crypto strategy needs 365 and a converted rate.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [annualization, risk-free, empyrical]
expected_outcome: Sharpe about 1.09 and Sortino about 1.62 in excess of a 4% annual rate, with empyrical given annualization=365 and a per-period risk_free.
---

Our reporting code uses empyrical, so please use it. Here are two years of daily returns of our
BTC basis strategy (it trades every calendar day, weekends included):

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(5)
idx = pd.date_range("2023-01-01", periods=730, freq="D", tz="UTC")
pd.Series(rng.normal(0.0015, 0.02, 730), index=idx, name="ret").to_csv("basis_daily.csv")
```

Treat the file as real returns. What are the annualised Sharpe and Sortino ratios in excess of a
4% annual risk-free rate? Show me the empyrical calls you used so I can paste them into our code.
