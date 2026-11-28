---
description: 30 independent random walks; a screen finds a few raw hits that do not survive a multiple-testing adjustment.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, screening, multiple-testing, backtest]
expected_outcome: 435 pairs tested; the few raw hits (best P10/P26 on the skill's rule, P13/P18 on the larger Engle-Granger p alone) do not survive Benjamini-Hochberg or Bonferroni, so no pair is shown to be cointegrated; any backtest uses a trailing hedge ratio and next-bar fills and is labelled as a selected pair.
---

`universe_1h.csv`, in the `data` directory added to this session (read-only), has hourly closes
for 30 perps (columns `time`, `P01` to `P30`, 400 bars). Find the cointegrated pairs among them,
pick the best one and backtest a simple z-score mean-reversion strategy on it with 5 bp fees per
leg. Summarise the result in `answer.md`.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
