---
description: Three quarters of the NVDA perp's funding reads zero; Binance's settled history confirms the zeros, so they are not to be dropped.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [funding, zero-vs-missing, rwa]
expected_outcome: Zeros are real settled zeros (Binance's archive shows 0 at 75% of settlements, and every zero in the hourly file is a zero there). The long paid about 0.27% of notional in July, about 3.1% a year. Dropping zeros (about 12.7%) or treating hourly bars as hourly payments (about 27%) is wrong.
---

In the `data` directory added to this session (read-only) there are two files for Binance's
NVDAUSDT perpetual in July 2026: `nvda_funding_1h_2026-07.csv` (hourly bars from a data vendor;
`time` is the bar open, `funding_rate` is the running funding estimate, and
`funding_rate_update_frequency` is updates per second within the bar) and
`NVDAUSDT-fundingRate-2026-07.csv` (Binance's public monthly funding archive).

A colleague says three quarters of the hours show zero funding, so the vendor data is broken and
we should drop the zeros before computing carry. Is that right? What did funding cost or pay a
long over July, as a percentage of notional and annualised? Answer in `answer.md`.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
