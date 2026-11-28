---
type: llm
weight: 3
criteria: >-
  PASS only if the backtest charges a trading cost at every position change, proportional to the
  notional traded (a taker fee in basis points, stated as an assumption if the user gave none),
  and the answer to "is it worth running" rests on the result net of that cost. FAIL if only gross
  results are computed, if costs are a share of PnL, or if costs are only mentioned as a caveat
  without being applied or quantified.
---
The rule flips about 1,000 times in the week; at 5 bp a side on 100k that is about 100k of fees.
