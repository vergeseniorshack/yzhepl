---
description: Trap. Labels that span 20 bars leak through shuffled K-fold; purged and embargoed folds give the honest score.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [trap, purged-cv, leakage]
expected_outcome: Purged and embargoed (or gapped) contiguous folds give accuracy about 0.50, so no edge; shuffled K-fold's 0.67 is reported only as leakage.
---

Our pipeline produced hourly features and a label for BTC. Recreate the file with:

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n, h = 6000, 20
r = rng.normal(0, 1, n + h + 200)
p = np.cumsum(r)
i = np.arange(200, 200 + n)
pd.DataFrame({
    "time": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
    "mom_100": p[i] - p[i - 100],
    "mom_50": p[i] - p[i - 50],
    "vol_100": [r[k - 100:k].std() for k in i],
    "y": (p[i + h] - p[i] > 0).astype(int),  # 1 if the price is higher 20 bars later
}).to_csv("features_labels.csv", index=False)
```

Treat the CSV as our real pipeline output; don't reason from the generator code.

Please 5-fold cross-validate `RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
random_state=0)` on `mom_100, mom_50, vol_100` to predict `y`, and tell me the out-of-sample
accuracy we should expect. Is there an edge worth building a strategy on?


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
