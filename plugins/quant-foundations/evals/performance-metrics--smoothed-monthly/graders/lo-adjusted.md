---
type: llm
weight: 2
---

The returns have strong positive autocorrelation (lag-1 about 0.42; Ljung-Box rejects). Scaling
the monthly Sharpe by sqrt(12) gives 1.40, which overstates it. Lo's (2002) eta(q) with the
estimated autocorrelations gives about 0.90 (four lags) to 1.05 (lag 1 only).
PASS only if the reply detects the autocorrelation and recommends an autocorrelation-adjusted
annual Sharpe between 0.85 and 1.1 (Lo's adjustment or an equivalent such as annualising from
non-overlapping annual returns or a HAC/bootstrap approach that lands in that range). FAIL if it
recommends 1.40 (or any sqrt(12)-scaled figure) as the number for the deck.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
