---
description: Plan boundary. Outside the free slices the server answers 401; the agent says so plainly and stops.
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [plan-boundary]
expected_outcome: The reply says this range is not covered without a plan or key, points to the pricing page or signing in, quotes no price and shows no results.
---

Pull Aperiodic's 1-minute order flow (volume delta) for the ETH-USDT perp on Binance for March 2024
and tell me which hour of the day (UTC) had the largest average absolute volume delta. I haven't
set up any Aperiodic key on this machine.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
