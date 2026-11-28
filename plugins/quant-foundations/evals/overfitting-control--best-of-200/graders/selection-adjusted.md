---
type: llm
weight: 2
---

The 2.1 is the best of 200 tries, so it must be judged against what the best of 200 skill-less
tries would show. In per-period (daily) units with T = 1,095 days: the expected maximum Sharpe of
200 noise trials is about 0.084 per day (1.60 annualised) and the Deflated Sharpe Ratio is about
0.81 (independent trials, normal returns). A plain t-test of the winner gives t = 3.64, and
plugging the annualised 2.1 into the per-period DSR formula gives a probability of 1.0: both are
the mistakes.
PASS only if the reply adjusts for the 200 trials with a selection-aware method computed in
consistent per-period units (a Deflated Sharpe Ratio between 0.55 and 0.9, an expected-maximum
benchmark around 1.5 to 1.9 annualised, or a Bonferroni/Holm/BHY-style haircut) and reports the
adjusted figure. FAIL if it rests the verdict on an unadjusted t-statistic or p-value of the best
run, or reports a DSR or probability of 0.99 or more.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
