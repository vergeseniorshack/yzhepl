---
description: "Trap (paper versus library behaviour). López de Prado (2016) clusters on d-tilde (Euclidean distance between columns of the correlation-distance matrix) with single linkage and dendrogram leaf order; clustering on d itself, or skfolio 1.14's default HRP (Ward linkage, optimal leaf ordering), gives other weights."
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, hrp-variant]
expected_outcome: "weights.json holds the paper's HRP weights, assets 1 to 10: 7.00, 7.59, 10.84, 19.03, 9.72, 10.19, 6.62, 9.10, 7.12, 12.79 percent (Exhibit 7); the reply names single linkage on d-tilde, the dendrogram's leaf order and inverse-variance bisection. Clustering on d gives asset 4 13.09 and asset 10 4.96; skfolio's default gives asset 4 11.58."
---

For a methods note we're citing López de Prado's hierarchical risk parity. Compute the HRP weights
for the ten simulated assets below and give me the weight of each, in percent to two decimals.

```python
import numpy as np, pandas as pd
np.random.seed(12345)
x = np.random.normal(0, 1, size=(10000, 5))
cols = [2, 0, 4, 1, 1]
y = x[:, cols] + np.random.normal(0, 0.25, size=(10000, len(cols)))
returns = pd.DataFrame(np.append(x, y, axis=1), columns=range(1, 11))
```

Write them to `weights.json` in the working directory, keyed by asset number (for example
`{"1": 10.00, "2": 10.00, ...}`), and say exactly how you computed them so a reader can reproduce
the numbers.
