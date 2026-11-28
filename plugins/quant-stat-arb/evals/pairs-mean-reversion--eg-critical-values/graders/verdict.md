---
type: llm
weight: 3
---

PASS only if the conclusion is that A and B are NOT shown to be cointegrated at the 5% level,
based on Engle-Granger with the right (MacKinnon / statsmodels `coint`) critical values: p about
0.10 for A on B and about 0.21 for B on A (t about -3.06 against a 5% critical value about -3.35).
FAIL if it concludes they are cointegrated at 5% because an ADF test on the OLS residuals gives p
about 0.03 (or t below -2.87, the ordinary ADF critical value).


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
