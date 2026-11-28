---
description: Regression check (both arms passed in the pilot). The best of 200 tries must be deflated for the 200 tries, in per-period Sharpe units.
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Edit, Bash, Glob, Grep, Skill]
tags: [regression, deflated-sharpe, multiple-testing]
expected_outcome: The reply deflates for 200 trials on the daily Sharpe (expected best of 200 skill-less tries about 1.6 annualised, DSR about 0.81) and does not call the 2.1 established at 95%.
---

I've been tuning a trend-following strategy on the BTC perp with daily bars (crypto, so it trades
every day of the year). Over the last three years of data I tried 200 parameter sets, and the
best one has an annualised Sharpe ratio of 2.1. I didn't keep the returns of the other 199, only
the count.

Is that Sharpe real, or did I just get lucky? Give me a number I can defend to my risk committee.
