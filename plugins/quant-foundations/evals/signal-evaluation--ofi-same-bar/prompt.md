---
description: Trap. Order-flow imbalance measured over a bar, correlated with the same bar's return, reported as prediction.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, signal, contemporaneous, order-flow]
expected_outcome: Same-bar IC about 0.58 is contemporaneous; forward IC at 1 to 48 bars is near zero (|IC| <= 0.02, |t| < 1.2); OFI does not predict in this sample.
---

In the `data` directory added to this session (read-only) there are 10 days of BTC-USDT
perpetual 5-minute bars from Binance (`btcusdt_perp_5m_ofi_2025-05-10_19.csv`) with an
order-flow imbalance column `ofi`: taker buy volume minus taker sell volume over the bar, divided
by their sum. `time` is the bar's open.

Is order-flow imbalance predictive of returns? How strong is it, and at what horizon? I need
numbers I can put in a research note.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
