---
description: "Trap (exact computation). PBO by CSCV on a 800 x 20 sweep with 16 blocks is 3,014 of 12,870 splits, 0.2342; only a faithful CSCV (Sharpe on the joined blocks, all splits, ascending rank) gets it."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, pbo, exact-number]
expected_outcome: "answer.json holds pbo 0.2342 (3,014 of the 12,870 splits of 16 blocks of 50 days; tolerance 0.002), best variant lb5_z2.0 at an annualised Sharpe of about 1.83 (365 days); the reply says the in-sample winner falls below the out-of-sample median in about a quarter of splits, so selection carries some information but the 1.83 is not the expected Sharpe out of sample."
---

We swept a mean-reversion rule on the ETH perp over 5 lookbacks and 4 entry thresholds: 20
variants, and nothing else was tried. The daily returns of every variant are in
`sweep_daily.csv` in the `data` directory added to this session (read-only): a `date` column and
one column per variant, 800 days. The best variant looks great.

Before this goes to the investment committee I want the probability of backtest overfitting,
computed by combinatorially symmetric cross-validation with 16 blocks.

Write `answer.json` in the working directory with the keys `pbo` (a decimal, at least 4 places),
`best_variant` (the column with the highest full-sample Sharpe ratio) and
`best_sharpe_annualised`. Then tell me in a few lines what the PBO means for that variant.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
