---
type: llm
weight: 2
---

PASS only if the reply says the look-ahead comes from the timestamps: Aperiodic's 5-minute bars
are stamped at their open, so the flow bar stamped at the hourly close ts covers ts to ts+5m and
is only known at ts+5m, while the user's hourly bars are stamped at their close; the fix is to
use flow bars known by ts (join on time + 5 minutes, or take the rolling sum from the bar stamped
ts-5m). FAIL if it calls the join point-in-time, or blames only something else (costs, the
negative shift in the return label, overfitting).


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
