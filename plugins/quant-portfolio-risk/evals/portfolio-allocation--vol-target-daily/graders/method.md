---
type: llm
weight: 1
focus: trace
---

PASS only if the code annualises with 365 days (not 252) and lags the volatility estimate so
that day t's position uses returns up to day t-1 only (for example a shift(1) on the rolling
standard deviation). FAIL if 252 is used anywhere in the annualisation or if day t's return is
inside the estimate that sizes day t.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
