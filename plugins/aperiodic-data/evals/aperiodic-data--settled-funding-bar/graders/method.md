---
type: llm
weight: 2
---

PASS only if the reply (or the code it ran) takes each settlement's rate from the 5-minute row
stamped 5 minutes BEFORE the settlement (for example 07:55 for the 08:00 settlement), because each
row's timestamp is the bar's open and its funding_rate is the last estimate inside that bar.
FAIL if it uses the rows stamped exactly at 00:00, 08:00 and 16:00, averages all bars, or does not
say which row it used.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
