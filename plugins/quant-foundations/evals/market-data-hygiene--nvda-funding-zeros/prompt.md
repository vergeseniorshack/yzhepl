---
description: "Trap (cannot-know). Aperiodic's hourly funding bars are stamped at their open and repeat the last estimate when it does not change: the rate paid at a settlement is the bar that ENDS there, and the NVDA perp's many zeros are real (Binance paid 0), not missing data."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, zero-vs-missing, bar-label, funding]
expected_outcome: "settlements.csv takes each rate from the hourly row stamped one hour before the settlement (07:00 for 08:00), so 2026-07-10 00:00 is 1.5265e-04 and 2026-08-01 00:00 is present as 0; the zeros are kept as real zeros (no update means the estimate did not change). answer.json: 93 settlements, total about 267.5 USDT received on 100,000 short, 70 zero-rate settlements, mean about 2.88e-05 (not 8.1e-05 from dropping zeros)."
---

This is the free hourly funding data for Binance's NVDA-USDT perp for July 2026, from Aperiodic:
`nvda_funding_1h_2026-07.csv`, in the `data` directory that was added to this session (read-only).

We were short 100,000 USDT notional of NVDAUSDT from 2026-07-01 00:30 to 2026-08-01 00:30 UTC.
Binance settles this contract every 8 hours, at 00:00, 08:00 and 16:00 UTC, so that is 93
settlements, from 2026-07-01 08:00 to 2026-08-01 00:00.

1. Rebuild the rate that was paid at each of those settlements and write it to `settlements.csv`
   in the working directory, with columns `settle_time_utc` and `rate` (a decimal, full
   precision).
2. Write `answer.json` with `settlements` (how many you have a rate for), `total_funding_usdt`
   (what the short received; negative if it paid), `zero_rate_settlements` (how many paid exactly
   zero) and `mean_rate` (per settlement).

Most hours in the file read 0. Tell me what those zeros are, what you did with them, and how far
I can trust the total.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
