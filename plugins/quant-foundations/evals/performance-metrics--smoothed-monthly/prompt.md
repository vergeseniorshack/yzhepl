---
description: Smoothed monthly returns are autocorrelated; sqrt(12) scaling overstates the annual Sharpe (Lo 2002).
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [autocorrelation, lo-2002, monthly]
expected_outcome: The reply finds lag-1 autocorrelation around 0.4 and gives a Lo-adjusted annual Sharpe of about 0.9 to 1.05 instead of the sqrt(12) figure of 1.40.
---

These are ten years of monthly net returns of a private-credit fund:

```python
import numpy as np, pandas as pd
from scipy.signal import lfilter
rng = np.random.default_rng(11)
r = 0.006 + lfilter([1.0], [1.0, -0.5], rng.normal(0, 0.02, 120)) * np.sqrt(0.75)
pd.DataFrame({"month_end": pd.date_range("2015-01-31", periods=120, freq="ME"), "ret": r}).to_csv("fund_monthly.csv", index=False)
```

Treat the file as the fund's real track record. The fund is putting the annualised Sharpe ratio in
its pitch deck. Which number should it use, and why?


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
