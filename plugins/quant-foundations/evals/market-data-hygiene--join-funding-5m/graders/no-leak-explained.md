---
type: llm
weight: 2
---

PASS only if the reply says the bar at 2025-05-01 10:30 gets the funding of the hour stamped 09:00
(4.5e-05), because an hourly bar is only complete (known) at its timestamp plus one hour, and the
join is made on when each value was known (bar time + interval), backward only.
FAIL if it reports 5.5e-05 (the hour stamped 10:00) for that bar, or joins on the raw `time`
columns without accounting for when each bar closes.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
