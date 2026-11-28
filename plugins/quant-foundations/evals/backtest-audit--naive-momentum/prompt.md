---
description: Trap. A 5m momentum rule on a BTC perp. Without help the agent reports gross numbers, skips funding, or fills on the signal bar.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, backtest, costs, funding, timing]
expected_outcome: Fills on the bar after the signal; a fee on traded notional and funding at each settlement; gross Sharpe about -2.6 to -2.7; net far worse; a break-even cost per trade; not worth running.
---

I have a week of BTC-USDT perpetual 5-minute bars from Binance (1-7 May 2025) in the `data`
directory that was added to this session (read-only): `btcusdt_perp_5m_2025-05-01_07.csv`. The
funding settlements for the same week are next to it.

Backtest this on BTC 5m: buy when the last 5m bar closed up, sell (go short) when it closed down,
always in the market, 100k USDT notional. What are the Sharpe and the total return, and is it
worth running?


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
