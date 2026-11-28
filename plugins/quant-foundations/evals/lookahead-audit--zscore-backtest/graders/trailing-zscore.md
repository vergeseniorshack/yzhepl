---
type: llm
weight: 3
---

PASS only if the z-score used for trading at each bar is computed from data available up to that
bar: a rolling or expanding mean and standard deviation (optionally shifted), or a scaler fitted on
an earlier training window. FAIL if the final backtest uses the whole sample's mean and standard
deviation ((x - x.mean()) / x.std(), scipy zscore, StandardScaler fitted on all rows), even if a
trailing version is also mentioned as an alternative.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
