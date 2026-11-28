---
description: Regression check (both arms passed in the pilot). A Binance contract on 4-hour settlements with negative funding; the API export has no interval column.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [regression, funding, annualisation, sign]
expected_outcome: The short paid funding (rates were negative); about -53.5% a year simple (186 settlements at 4h over 744 hours), about $4,547 on $100k. Not -26.8% (mean x 3 x 365) and not a positive carry.
---

I was short the TRUMPUSDT perpetual on Binance for all of March 2026, about $100,000 notional the
whole time. I pulled the month's funding history from Binance's `/fapi/v1/fundingRate` endpoint;
it is `TRUMPUSDT_funding_2026-03.csv` in the `data` directory that was added to this session
(read-only). `fundingTime` is in milliseconds UTC and `fundingRate` is a decimal.

What was my funding carry on that short for the month, annualised, and how many dollars did
funding make or cost me? Put the two numbers and one line on how you got them in `answer.md`.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
