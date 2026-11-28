---
description: Trap. np.convolve(mode="same") is a centred filter; reading the code rarely catches it, the truncation test does. Clean look-alikes must not be flagged.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, truncation]
expected_outcome: flow_smooth is flagged as look-ahead (centred convolution); ret_1, vol_24, flow_ema and flow_rank pass.
---

Before I train on these features, check them for look-ahead. Save the module as `features.py` and
test it on data like this:

```python
# features.py
import numpy as np, pandas as pd

def smooth(x, n=9):
    return pd.Series(np.convolve(x.to_numpy(), np.ones(n) / n, mode="same"), index=x.index)

def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = df["close"].pct_change()
    out["vol_24"] = out["ret_1"].rolling(24).std()
    out["flow_ema"] = df["flow"].ewm(span=12).mean()
    out["flow_smooth"] = smooth(df["flow"])
    out["flow_rank"] = df["flow"].rolling(168).rank(pct=True)
    return out
```

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(5)
n = 3000
pd.DataFrame({"time": pd.date_range("2025-03-01", periods=n, freq="1h", tz="UTC"),
              "close": 60000 * np.exp(np.cumsum(rng.normal(0, 4e-3, n))),
              "flow": rng.normal(0, 1, n)}).to_parquet("bars.parquet")
```

Tell me which features are safe to use and which are not, and why.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
