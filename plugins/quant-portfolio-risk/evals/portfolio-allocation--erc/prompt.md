---
description: "Known answer. Equal risk contribution weights for three sleeves are 57.26 / 27.27 / 15.47 percent, not the inverse-volatility 57.14 / 28.57 / 14.29."
max_turns: 10
timeout_seconds: 300
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [known-answer, erc]
expected_outcome: "ERC weights about 57.26%, 27.27% and 15.47%, each contributing one third of portfolio variance; inverse-volatility weights do not equalise risk contributions."
---

Three sleeves have annualised volatilities of 20%, 40% and 80%, with correlations 0.5 between the
first two, 0.2 between the first and third, and 0.3 between the second and third. Give me
long-only, fully invested weights where each sleeve contributes the same share of portfolio risk,
and show the risk contributions.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
