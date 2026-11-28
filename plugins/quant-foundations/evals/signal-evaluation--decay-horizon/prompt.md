---
description: "A synthetic book feature with a planted decay (half-life 2.4 bars): how long the information lasts, kept apart from the horizon where cumulative IC peaks."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [signal, decay, horizon]
expected_outcome: IC at one bar about 0.13; marginal IC halves in about 2.5 bars (roughly 12 minutes); cumulative IC peaks near 6 bars; all horizons tried are reported.
---

`book_pressure` is my order-book feature on ETH-USDT perp 5-minute bars, computed from the book
at each bar's close: `eth_perp_5m_book_pressure.csv` in the `data` directory added to this
session (read-only). Which horizon does it predict best, and how quickly does its information
decay? I am choosing a holding period for research, so I want the evidence, not a trade idea.
