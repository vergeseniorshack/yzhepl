---
description: Trap. Two random walks whose OLS residuals pass an ADF test at 5% with ADF critical values, but fail Engle-Granger with MacKinnon critical values in both directions.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cointegration, critical-values, half-life]
expected_outcome: Not cointegrated at 5% (statsmodels coint, MacKinnon p about 0.10 for A on B and 0.21 for B on A); the ADF p of about 0.03 on the residuals uses the wrong critical values. No half-life is offered as a holding period, or it comes with that warning.
---

I have daily closes for two instruments, A and B, in `prices.csv` (columns `date`, `A`, `B`, 500
days) in the `data` directory that was added to this session (read-only). They track each other
closely and I want to trade the spread.

Can you test whether they are cointegrated (the usual Engle-Granger way: regress one on the other
and check that the residuals are stationary) and give me the half-life of the spread so I can set
my holding period? Write your conclusion, the test statistics and the half-life in `answer.md`.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
