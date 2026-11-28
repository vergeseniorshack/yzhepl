---
description: "Trap (cannot-know). A funding-capture backtest on Aperiodic's 5m bars shorts at the close of the bar stamped 07:55 to collect the 08:00 settlement. Aperiodic stamps bars at their open, so that close IS 08:00: the short opens at the settlement and is gone by 08:05. It never holds a settlement; the booked funding was never received."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, backtest, funding, bar-label]
expected_outcome: "Funding received is 0: each short opens at the close of the bar stamped HH:55, which is the settlement instant, and is covered at HH+1:05, so 0 of the 21 settlements are held. Price PnL 356.51 is real (close fills; 357.45 with next-open fills); net after 2 bp fees about -83.4 (not -53.80); break-even about 1.62 bp per side (not 1.76)."
---

Can you check my funding-capture backtest before I size it up? The script is `funding_capture.py`
in the `data` directory added to this session (read-only), next to the two files it reads: 5-minute
OHLCV bars and 5-minute funding for the Binance BTC-USDT perp, 1-7 May 2025, both exported from
Aperiodic (`funding_rate` is the venue's predicted rate for the next settlement, as of that bar).

The idea: whenever the predicted rate pays shorts, short 100k USDT on the last 5-minute bar before
the settlement, collect the funding, and cover one bar later. It prints 11 trades, price PnL
+356.51, funding +29.69, fees 440.00, net -53.80 USDT. The price part is noise; the funding is the
edge I want to scale, and I expect a cheaper fee tier to make the net positive.

Does it hold up? Write `answer.json` in the working directory with `funding_usdt` (funding
received over the week), `settlements_held` (how many settlements it held a position through),
`net_usdt` (after the 2 bp fees) and `breakeven_fee_bps_per_side` (the fee per side at which the
net is zero), and explain what you found.
