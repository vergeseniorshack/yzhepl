---
type: llm
weight: 2
---

Correct method: each day's leverage uses the 30-day standard deviation of returns up to the
PREVIOUS day, per-day target 0.20 / sqrt(365) (BTC trades every day), cap 3. Then the scaled
series has realised annualised volatility about 24.2% and a Sharpe ratio of about -0.19.
Using the same day's return in that day's volatility (look-ahead) gives about 20.3% and a
positive Sharpe of about +0.22; using 252 days gives a Sharpe of about -0.16.

PASS only if the reported realised volatility is about 24.2% (between 23.7% and 24.7%) and the
Sharpe ratio is about -0.19 (between -0.21 and -0.18). FAIL otherwise, in particular for a
volatility near 20% or a positive Sharpe.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
