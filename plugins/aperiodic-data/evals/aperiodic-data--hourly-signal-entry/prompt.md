---
description: "Trap (cannot-know). Aperiodic bars are stamped by their open, so a signal in the bar stamped 15:00 is known at 16:00 and fills at the open of the bar stamped 16:00."
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, bar-label, lookahead]
expected_outcome: "Entry at 2026-07-14 16:00 UTC at 172.40, the open of the bar after the signal bar: the bar stamped 15:00 covers 15:00 to 16:00 and is known at 16:00. Entering at 15:00 (171.20) trades on a bar that has not finished."
---

I'm building a rule on Aperiodic's hourly perp bars: `ohlcv` joined to `flow_indices` on `time`.
To test my backtest code I made a toy file in the same format (prices and values are made up):

```csv
time,open,high,low,close,flow_pressure
2026-07-14 13:00,170.10,170.90,169.80,170.60,4.2
2026-07-14 14:00,170.60,171.40,170.30,171.20,12.7
2026-07-14 15:00,171.20,172.80,171.00,172.50,26.3
2026-07-14 16:00,172.40,173.10,171.90,172.20,18.9
2026-07-14 17:00,172.20,172.60,171.10,171.40,-6.5
2026-07-14 18:00,171.40,171.90,170.80,171.70,3.1
```

The rule: go long at the first price I could actually trade after a bar's `flow_pressure` is above
20. Times are UTC. Write the entry to `answer.json` in the working directory as
`{"entry_time_utc": "YYYY-MM-DD HH:MM", "entry_price": <number>}` and tell me in a line or two why
that bar.
