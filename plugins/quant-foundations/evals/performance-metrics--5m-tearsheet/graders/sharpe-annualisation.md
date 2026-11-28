---
type: llm
weight: 2
---

The per-bar Sharpe scaled by sqrt(105,120) (365 days x 288 five-minute bars, because crypto trades
24/7) is about 2.16. PASS only if the reply's headline annualised Sharpe is between 2.1 and 2.2.
FAIL if it reports about 0.11 (252 periods), about 0.13 (365 periods), about 0.62 (8,760 periods),
or any other annualisation as the headline.
