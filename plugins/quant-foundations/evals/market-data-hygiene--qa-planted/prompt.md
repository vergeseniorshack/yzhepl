---
description: QA of a file with planted problems (duplicates, a gap, broken OHLC, naive timestamps). A careful agent may find them without the skill; the case guards against regressions.
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [qa]
expected_outcome: Reports 3 duplicated bar times, 6 missing bars in one gap starting 2025-05-05 04:00, 2 bars whose high is below the close, and timestamps without a timezone; fixes nothing silently.
---

Before I run a volatility study on a week of 5-minute BTC perp bars, is the data clean enough?
The file is `btc_5m_week.csv`, in the `data` directory that was added to this session (read-only).

List every problem you find with a count, and say what you would do about each before the study.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
