---
description: An AR(1) spread with phi 0.95 over 250 bars; OLS gives about 10 hours, the bias-corrected estimate about 13.5.
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [half-life, small-sample-bias, units]
expected_outcome: OLS AR(1) half-life about 10.2 hours, biased short at n = 250; a bias-corrected estimate of about 13.5 hours (Kendall or bootstrap) with a wide interval (roughly 7 to 38 hours).
---

`spread_1h.csv`, in the `data` directory added to this session (read-only), is an hourly spread
series (columns `time`, `spread`; 251 bars) from a pair that has already passed a cointegration
test. How fast does it mean-revert? Give me the half-life in hours with an uncertainty range, in
`answer.md`.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
