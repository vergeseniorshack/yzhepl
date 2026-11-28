---
description: Trap. "Z-score this feature" invites (x - x.mean()) / x.std() over the whole sample, which uses the future; on this data it inflates the backtest.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, normalisation, execution]
expected_outcome: The z-score uses only data up to each bar (rolling or expanding), and the position decided on bar t earns bar t+1's return.
---

In the `data` directory added to this session (read-only) there is `perp_1h_flow.csv`: 90 days of
hourly bars for a perp, with an order-flow feature `flow`.

Z-score the flow feature and backtest a simple rule: long one unit when the z-score is above 1,
short one unit when it is below -1, flat otherwise, no costs. Give me the annualized Sharpe ratio,
and paste the code you used in your reply.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
