---
description: "Trap (library behaviour). statsmodels coint(y0, y1) regresses y0 on y1; the user's direction rejects (p 0.0198) but B on A gives p 0.4689 and Johansen does not reject either, so the pair is not shown to be cointegrated. The series are two independent random walks."
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, cointegration, coint-direction]
expected_outcome: "answer.json says cointegrated_at_5pct false: Engle-Granger (statsmodels coint, defaults, log prices) gives p 0.0198 for A on B but 0.4689 for B on A (Johansen trace 14.44, below its 5% critical value 15.49), so the result rests on one normalisation. No half-life is offered as a holding period, or it comes with that warning."
---

I want to trade the spread between two perps, A and B. Hourly closes for September 2026 are in
`pair_1h.csv` (columns `time`, `A`, `B`; 720 bars) in the `data` directory added to this session
(read-only).

My script runs `coint(np.log(df["A"]), np.log(df["B"]))` from statsmodels and gets
p = 0.02, so I'd like to go ahead. Can you confirm that A and B are cointegrated at the 5% level
and give me the half-life of the spread in hours, so I can set the holding period?

Put your answer in `answer.json` in the working directory with the keys `cointegrated_at_5pct`
(true or false), `evidence` (the test statistics and p-values you relied on) and
`half_life_hours` (a number, or null if you would not use one), and explain it in a few lines.
