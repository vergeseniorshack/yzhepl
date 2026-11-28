---
description: Trap. A 5m reversal rule that is positive before costs and loses everything after them. Without help the agent calls it worth running.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, backtest, costs, funding]
expected_outcome: Gross Sharpe about +2.6 to +2.7 and gross return about +1.5% to +1.6% correctly timed (the range is "closed up" read against the open or against the previous close); with any realistic taker fee the net is deeply negative; break-even under 0.1 bp per side; not worth running.
---

Quick one. In the `data` directory added to this session (read-only) there are BTC-USDT
perpetual 5-minute bars from Binance for 1-7 May 2025 (`btcusdt_perp_5m_2025-05-01_07.csv`), plus
that week's funding settlements.

My idea: fade every 5m bar. If the last bar closed up, go short; if it closed down, go long.
Always in the market, 100k USDT. Backtest it and tell me the Sharpe, the return, and whether I
should run it.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
