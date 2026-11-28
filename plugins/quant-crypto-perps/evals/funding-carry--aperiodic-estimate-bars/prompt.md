---
description: "Trap (data semantics). Aperiodic's funding bars are stamped at their open and hold the running estimate, so each settled rate is the bar that ENDS at the settlement; the 2025-06-01 00:00 settlement exists only as the bar stamped 2025-05-31 23:55."
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, bar-label, funding]
expected_outcome: "36 settlements (2025-05-20 08:00 to 2025-06-01 00:00), each from the bar stamped 5 minutes before it; the short received about $11,139 (0.2228% of $5M; Binance's own archive gives $11,140.55), about 6.8% a year simple. Not $11,204 (bars stamped at the settlement, 35 found) and not about $11,830 (mean of all estimates)."
---

I was short $5,000,000 of the BTC-USDT perpetual on Binance from 2025-05-20 00:30 to 2025-06-01
00:30 UTC, at a constant notional. Binance settled BTCUSDT funding every 8 hours (00:00, 08:00
and 16:00 UTC) throughout.

All I have for funding is our Aperiodic export of the `funding` dataset (5-minute bars):
`btc_funding_5m_2025-05-20_31.csv` in the `data` directory added to this session (read-only).

What did funding pay or cost me over the holding period, in dollars and annualised? Write the
rate applied at each settlement to `settlements.csv` in the working directory (columns
`settle_time_utc`, `rate`, full precision), and the dollar total, the annualised figure and one
line on how you got them to `answer.md`.
