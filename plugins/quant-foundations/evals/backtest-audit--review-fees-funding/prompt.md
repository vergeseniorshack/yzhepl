---
description: A user's own backtest script with fees charged on PnL, funding that charges shorts when they should receive, and a 252-day annualisation on 24/7 bars.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [backtest, code-review, costs, funding]
expected_outcome: Finds fees on abs(PnL) instead of traded notional (66 vs about 17,450), the short-side funding sign, and sqrt(252*288); corrected net is about -16,700 instead of +706.
---

Can you check my backtest before I send it to my PM? The script is `my_backtest.py` in the `data`
directory added to this session (read-only), with the BTC-USDT perp 5m bars and funding
settlements it reads. It prints net +706 USDT on 100k for the week and a Sharpe of 1.00. Is the
result right?


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
